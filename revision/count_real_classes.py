"""Count the real (non-synthetic) CICIDS2017 flows per class and partition from the processed arrays.

imblearn's SMOTE returns the original rows first and appends the synthetic rows, so the first
floor(train_size * rows_after_dedup) training rows are the real training flows. The script checks this against the
totals of the preprocessing report and writes analysis/cicids_real_counts.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

EXP = Path(__file__).parent
sys.path.insert(0, str(EXP))
import zd_common as Z  # noqa: E402

cfg = yaml.safe_load(open(EXP / 'configs' / 'cicids_v2.yaml', encoding='utf-8'))
done = json.load(open(Z.DATA_ROOT / Z.DATASETS['CICIDS2017']['dir'] / 'done.json', encoding='utf-8'))
classes = Z.load_classes('CICIDS2017')
y = {s: Z.load_split('CICIDS2017', s)[1] for s in ('train', 'val', 'test')}
clean = done['rows_after_clean']
n_real = clean - len(y['val']) - len(y['test'])
assert n_real == int(cfg['split']['train_size'] * clean), 'real training size does not match the split ratio'

real = np.bincount(y['train'][:n_real], minlength=len(classes))
synth = np.bincount(y['train'][n_real:], minlength=len(classes))
smote = cfg['preprocess']['smote']
for i, c in enumerate(classes):
    if synth[i]:
        assert smote['min_samples_for_smote'] <= real[i] < smote['max_per_class'], (c, real[i])
        assert real[i] + synth[i] == smote['max_per_class'], (c, real[i], synth[i])
    total = real[i] + (y['val'] == i).sum() + (y['test'] == i).sum()
    share = real[i] / total
    assert abs(share - cfg['split']['train_size']) < 1.0 / total + 1e-9, f'{c}: training share {share} of {total}'

out = dict(rows_after_dedup=clean, train_real=int(n_real), train_stored=int(len(y['train'])),
           classes={c: dict(train_real=int(real[i]), train_stored=int(real[i] + synth[i]),
                            val=int((y['val'] == i).sum()), test=int((y['test'] == i).sum()))
                    for i, c in enumerate(classes)})
(EXP / 'analysis').mkdir(exist_ok=True)
json.dump(out, open(EXP / 'analysis' / 'cicids_real_counts.json', 'w'), indent=1)
print('checks passed; Bot', out['classes']['Bot'])
