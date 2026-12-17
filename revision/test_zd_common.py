"""Sanity checks for the evaluation helpers (run once; results go into the supplement notes)."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import zd_common as Z

rng = np.random.RandomState(0)
worst = 0.0
for trial in range(200):
    m, n = rng.randint(5, 400), rng.randint(50, 5000)
    shift = rng.uniform(0, 2)
    pos = rng.randn(m) + shift
    neg = rng.randn(n)
    if trial % 3 == 0:                      # heavy ties
        pos, neg = np.round(pos, 1), np.round(neg, 1)
    a = Z.auroc_delong(pos, neg)['auroc']
    b = roc_auc_score(np.r_[np.ones(m), np.zeros(n)], np.r_[pos, neg])
    worst = max(worst, abs(a - b))
print('max |AUROC(DeLong impl) - sklearn| over 200 random cases:', worst)

# coverage of the 95% interval
cover, trials = 0, 400
true_auc = 0.5 + 0.5 * (2 * 0.7 - 1)
for t in range(trials):
    pos = rng.randn(60) + 0.7
    neg = rng.randn(600)
    r = Z.auroc_delong(pos, neg)
    from scipy.stats import norm
    true = norm.cdf(0.7 / np.sqrt(2))
    cover += r['ci_low'] <= true <= r['ci_high']
print('empirical coverage of nominal 95% CI (m=60, n=600):', cover / trials)
cover = 0
for t in range(trials):
    pos = rng.randn(25) + 1.0
    neg = rng.randn(3000)
    r = Z.auroc_delong(pos, neg)
    true = norm.cdf(1.0 / np.sqrt(2))
    cover += r['ci_low'] <= true <= r['ci_high']
print('empirical coverage of nominal 95% CI (m=25, n=3000):', cover / trials)
import json
(Path(__file__).parent / 'analysis').mkdir(exist_ok=True)
json.dump(dict(n_pos=25, n_neg=3000, trials=trials, coverage=cover / trials, max_abs_diff_vs_sklearn=worst),
          open(Path(__file__).parent / 'analysis' / 'delong_coverage.json', 'w'), indent=1)

# sweep sanity: realised FPR close to the target
val = rng.randn(100000)
te = rng.randn(100000)
sw = Z.sweep(val, te, rng.randn(1000) + 2)
print({k: round(v['actual_fpr'], 4) for k, v in sw.items()})
