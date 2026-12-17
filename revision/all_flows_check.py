"""UNSW-NB15 check for reviewer 1: positives from the training partition of the withheld classes as well.

UNSW-NB15 uses no oversampling, so the training partition of a withheld class holds real flows. They are never used
for training, validation, model selection or thresholds, so they can serve as additional positives. This script adds
them to the validation and test flows and recomputes the reconstruction AUROC against benign test traffic.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import revision_eval as RE  # noqa: E402
import zd_common as Z  # noqa: E402

REV = Path(__file__).parent
DS = 'UNSW-NB15'
out = {}
classes = Z.load_classes(DS)
benign = classes.index(Z.DATASETS[DS]['benign'])
Xtr, ytr = Z.load_split(DS, 'train')
Xva, yva = Z.load_split(DS, 'val')
Xte, yte = Z.load_split(DS, 'test')
cfg = yaml.safe_load(open(REV / 'configs' / 'unsw.yaml', encoding='utf-8'))
for sd in sorted((REV / 'runs' / DS / 'joint').glob('seed_*')):
    if not (sd / 'eval.json').exists():
        continue
    ck = torch.load(sd / 'checkpoints' / 'best.pt', map_location=RE.DEV, weights_only=False)
    perm = np.array(ck.get('feature_perm', list(range(ck['n_features']))))
    model = RE.build_model(ck, cfg)
    holdout = [classes[i] for i in ck['holdout_indices']]
    _, err_te = RE.forward_all(model, Xte[:, perm])
    _, err_va = RE.forward_all(model, Xva[:, perm])
    _, err_tr = RE.forward_all(model, Xtr[:, perm])
    neg = err_te[yte == benign]
    res = {}
    for c in holdout:
        ci = classes.index(c)
        base = np.concatenate([err_va[yva == ci], err_te[yte == ci]])
        allf = np.concatenate([base, err_tr[ytr == ci]])
        a0 = Z.auroc_delong(base, neg)
        a1 = Z.auroc_delong(allf, neg)
        res[c] = dict(n_val_test=int(len(base)), n_all=int(len(allf)), auroc_val_test=a0['auroc'],
                      auroc_all=a1['auroc'], ci_half_val_test=(a0['ci_high'] - a0['ci_low']) / 2,
                      ci_half_all=(a1['ci_high'] - a1['ci_low']) / 2)
    out[sd.name] = res
    print(sd.name, {c: (round(v['auroc_val_test'], 3), round(v['auroc_all'], 3), v['n_all']) for c, v in res.items()}, flush=True)
(REV / 'analysis').mkdir(exist_ok=True)
json.dump(out, open(REV / 'analysis' / 'unsw_allflows.json', 'w'), indent=1)
