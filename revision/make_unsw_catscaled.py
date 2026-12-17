"""Corrected UNSW-NB15 arrays: standardise the three ordinal-encoded categorical columns.

The preprocessed UNSW-NB15 arrays used in the original submission contain the ordinal codes of
proto/service/state (columns 39-41) *unscaled* (proto codes up to 119, 99.7% of the benign
squared magnitude). They are z-scored here with training-split statistics only.
"""
import json
import os
import shutil
from pathlib import Path
import numpy as np

SRC = Path(os.environ.get('MH_DATA_ROOT', 'data/processed')) / 'UNSW-NB15'
DST = Path(__file__).parent / 'data' / 'UNSW-NB15_catscaled'
DST.mkdir(parents=True, exist_ok=True)
COLS = [39, 40, 41]
Xtr = np.load(SRC / 'X_train.npy')
mu, sd = Xtr[:, COLS].mean(0), Xtr[:, COLS].std(0)
for split in ('train', 'val', 'test'):
    X = np.load(SRC / f'X_{split}.npy').copy()
    X[:, COLS] = (X[:, COLS] - mu) / sd
    np.save(DST / f'X_{split}.npy', X.astype(np.float32))
    shutil.copy(SRC / f'y_{split}.npy', DST / f'y_{split}.npy')
for f in ('preprocess.joblib', 'done.json', 'leakage_report.json'):
    shutil.copy(SRC / f, DST / f)
json.dump(dict(columns=COLS, names=['proto', 'service', 'state'], train_mean=mu.tolist(),
               train_std=sd.tolist(), note='z-score of ordinal codes using training split only'),
          open(DST / 'catscale.json', 'w'), indent=1)
X = np.load(DST / 'X_train.npy')
print('saved', DST, '| benign-free check: mean(x^2) over all train rows =', float((X ** 2).mean()))
