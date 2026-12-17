"""Model-independent measure of how far each attack class lies from benign traffic.

For every class: (i) AUROC of a kNN-distance detector (mean distance to the 5 nearest of 100,000
benign training flows; no learned representation, no labels of attack classes), (ii) median
absolute standardised per-feature shift versus benign, (iii) fraction of features with
|Cohen's d| > 0.8. Classes are then grouped by the pre-specified kNN-AUROC thresholds
(>= 0.90 high deviation, <= 0.70 low deviation) rather than by class name.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import zd_common as Z  # noqa: E402

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = Path(__file__).parent / 'deviation'
OUT.mkdir(exist_ok=True)
N_REF, N_Q, K = 100000, 20000, 5


def knn(ref, X, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        q = torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV)
        out.append(torch.cdist(q, ref).topk(K, dim=1, largest=False).values.mean(1).cpu().numpy())
    return np.concatenate(out)


res = {}
for ds in ('CICIDS2017', 'UNSW-NB15'):
    classes = Z.load_classes(ds)
    benign = classes.index(Z.DATASETS[ds]['benign'])
    Xtr, ytr = Z.load_split(ds, 'train')
    Xte, yte = Z.load_split(ds, 'test')
    rng = np.random.RandomState(0)
    Xb = Xtr[ytr == benign]
    ref = torch.tensor(Xb[rng.choice(len(Xb), min(N_REF, len(Xb)), replace=False)],
                       dtype=torch.float32, device=DEV)
    bt = Xte[yte == benign]
    bq = bt[rng.choice(len(bt), min(N_Q, len(bt)), replace=False)]
    s_b = knn(ref, bq)
    med_b, mean_b, std_b = np.median(bq, 0), bq.mean(0), bq.std(0)
    rows = {}
    for ci, c in enumerate(classes):
        if ci == benign:
            continue
        Xc = Xte[yte == ci]
        if len(Xc) == 0:
            continue
        q = Xc[rng.choice(len(Xc), min(N_Q, len(Xc)), replace=False)]
        s_c = knn(ref, q)
        auc = Z.auroc_delong(s_c, s_b)
        shift = float(np.median(np.abs(np.median(q, 0) - med_b)))
        pooled = np.sqrt((q.var(0) + std_b ** 2) / 2) + 1e-6
        d = np.abs((q.mean(0) - mean_b) / pooled)
        grp = 'high' if auc['auroc'] >= 0.90 else ('low' if auc['auroc'] <= 0.70 else 'intermediate')
        rows[c] = dict(n_test=int(len(Xc)), knn_auroc=auc['auroc'], knn_ci=[auc['ci_low'], auc['ci_high']],
                       median_abs_shift=shift, frac_features_d_gt_0_8=float((d > 0.8).mean()),
                       group=grp)
    res[ds] = rows
    print(ds)
    for c, r in sorted(rows.items(), key=lambda kv: -kv[1]['knn_auroc']):
        print(f"  {c:28s} n={r['n_test']:7d} kNN-AUROC {r['knn_auroc']:.3f}  shift {r['median_abs_shift']:.3f}  "
              f"frac|d|>0.8 {r['frac_features_d_gt_0_8']:.2f}  -> {r['group']}")
json.dump(res, open(OUT / 'class_deviation.json', 'w'), indent=1)
