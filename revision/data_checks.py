"""Measure, on the stored arrays, the statements the paper makes about the data.

Writes analysis/data_checks.json. Nothing here is typed: every entry is computed from the arrays.
* identical processed feature vectors between partitions (real training flows only for CICIDS2017)
* effect of clipping: share of real training flows that sit on the column maximum / minimum
* standardisation: largest |mean| and |std - 1| over the numeric columns of the real training flows
* class sizes over all partitions, and the two smallest attack classes
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

EXP = Path(__file__).parent
sys.path.insert(0, str(EXP))
import zd_common as Z  # noqa: E402


def rows_as_keys(X):
    X = np.ascontiguousarray(X)
    return X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()


def hits(train, other):
    """Rows of ``other`` whose processed vector also occurs in ``train``, split by label agreement."""
    xa, ya = train
    xb, yb = other
    ka, kb = rows_as_keys(xa), rows_as_keys(xb)
    seen = {}
    for key, lab in zip(ka, np.asarray(ya).tolist()):
        seen.setdefault(key.tobytes(), set()).add(lab)
    found = np.array([key.tobytes() in seen for key in kb])
    same = sum(lab in seen.get(key.tobytes(), ()) for key, lab in zip(kb, np.asarray(yb).tolist()))
    return dict(rows=int(found.sum()), same_label=same, different_label=int(found.sum()) - same, of=int(len(kb)))


out = {}
for ds in ('CICIDS2017', 'UNSW-NB15'):
    classes = Z.load_classes(ds)
    data = {s: Z.load_split(ds, s) for s in ('train', 'val', 'test')}
    n_train_stored = len(data['train'][1])
    if ds == 'CICIDS2017':
        d = Z.DATA_ROOT / Z.DATASETS[ds]['dir']
        clean = json.load(open(d / 'done.json', encoding='utf-8'))['rows_after_clean']
        n_real = clean - len(data['val'][1]) - len(data['test'][1])
        data['train'] = (data['train'][0][:n_real], data['train'][1][:n_real])
        numeric = data['train'][0].shape[1]
    else:
        numeric = 39
    xtr = np.asarray(data['train'][0][:, :numeric], dtype=np.float64)
    at_max = (xtr == xtr.max(0)).mean(0)
    at_min = (xtr == xtr.min(0)).mean(0)
    totals = {c: int(sum((np.asarray(y) == k).sum() for _, y in data.values())) for k, c in enumerate(classes)}
    attacks = sorted((c for c in classes if c != Z.DATASETS[ds]['benign']), key=totals.get)
    out[ds] = dict(
        train_real=int(len(data['train'][1])), train_stored=int(n_train_stored),
        val=int(len(data['val'][1])), test=int(len(data['test'][1])),
        identical_train_val=hits(data['train'], data['val']),
        identical_train_test=hits(data['train'], data['test']),
        identical_val_test=hits(data['val'], data['test']),
        numeric_columns=int(numeric),
        share_at_column_max_median=float(np.median(at_max)), share_at_column_max_q90=float(np.quantile(at_max, 0.9)),
        share_at_column_min_median=float(np.median(at_min)),
        max_abs_mean=float(np.abs(xtr.mean(0)).max()), max_abs_std_minus_1=float(np.abs(xtr.std(0) - 1).max()),
                class_totals=totals, smallest_attack_classes=attacks[:2])
    names = (joblib.load((Z.DATA_ROOT / Z.DATASETS[ds]['dir'] if ds == 'CICIDS2017' else Path(Z.DATASETS[ds]['dir']))
                         / 'preprocess.joblib')['feature_names'])
    out[ds]['constant_after_clipping'] = [names[j] for j in np.where(xtr.std(0) < 1e-6)[0]]
    print(ds, json.dumps({k: v for k, v in out[ds].items() if k != 'class_totals'}))
(EXP / 'analysis').mkdir(exist_ok=True)
json.dump(out, open(EXP / 'analysis' / 'data_checks.json', 'w'), indent=1)
