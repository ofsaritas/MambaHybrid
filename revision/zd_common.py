"""Shared evaluation helpers for the revision experiments (data, AUROC + CI, FPR sweep)."""
import json
import os
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import rankdata

DATA_ROOT = Path(os.environ.get('MH_DATA_ROOT', 'data/processed'))
DATASETS = {
    'CICIDS2017': dict(dir='CICIDS2017_smote3', benign='BENIGN'),
    'UNSW-NB15': dict(dir=str(Path(__file__).parent / 'data' / 'UNSW-NB15_catscaled'), benign='Normal'),
}
FPR_TARGETS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
BASE_RATE = 1e-4


def load_split(dataset, split):
    p = Path(DATASETS[dataset]['dir'])
    p = p if p.is_absolute() else DATA_ROOT / p
    return np.load(p / f'X_{split}.npy'), np.load(p / f'y_{split}.npy')


def load_classes(dataset):
    p = Path(DATASETS[dataset]['dir'])
    p = p if p.is_absolute() else DATA_ROOT / p
    prep = joblib.load(p / 'preprocess.joblib')
    return list(prep['label_encoder'].classes_)


def auroc_delong(pos, neg):
    """AUROC (pos should score higher) with a DeLong 95% confidence interval."""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return dict(auroc=float('nan'), ci_low=float('nan'), ci_high=float('nan'), n_pos=m, n_neg=n)
    sn, sp = np.sort(neg), np.sort(pos)
    v10 = (np.searchsorted(sn, pos, 'left') + np.searchsorted(sn, pos, 'right')) / (2.0 * n)
    v01 = 1.0 - (np.searchsorted(sp, neg, 'left') + np.searchsorted(sp, neg, 'right')) / (2.0 * m)
    auc = float(v10.mean())
    var = (v10.var(ddof=1) / m if m > 1 else 0.0) + (v01.var(ddof=1) / n if n > 1 else 0.0)
    se = float(np.sqrt(var))
    return dict(auroc=auc, ci_low=max(0.0, auc - 1.96 * se), ci_high=min(1.0, auc + 1.96 * se),
                n_pos=m, n_neg=n)


def auroc_bootstrap_pos(pos, neg, n_boot=2000, seed=0):
    """Bootstrap CI that resamples the (few) positives and the negatives (stratified)."""
    rng = np.random.RandomState(seed)
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    sn = np.sort(neg)
    n = len(neg)
    base = (np.searchsorted(sn, pos, 'left') + np.searchsorted(sn, pos, 'right')) / (2.0 * n)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        pb = rng.randint(0, len(pos), len(pos))
        nb = np.sort(neg[rng.randint(0, n, min(n, 20000))])
        s = pos[pb]
        aucs[b] = ((np.searchsorted(nb, s, 'left') + np.searchsorted(nb, s, 'right')) / (2.0 * len(nb))).mean()
    return dict(auroc=float(base.mean()), ci_low=float(np.percentile(aucs, 2.5)),
                ci_high=float(np.percentile(aucs, 97.5)))


def sweep(val_benign_scores, test_benign_scores, pos_scores):
    """Thresholds from held-out benign validation scores; FPR measured on benign test."""
    out = {}
    for f in FPR_TARGETS:
        thr = float(np.quantile(val_benign_scores, 1 - f))
        fpr = float((test_benign_scores > thr).mean())
        tpr = float((pos_scores > thr).mean()) if len(pos_scores) else float('nan')
        prec = tpr * BASE_RATE / (tpr * BASE_RATE + fpr * (1 - BASE_RATE)) if (tpr * BASE_RATE + fpr) > 0 else float('nan')
        out[f'{f:.3f}'] = dict(threshold=thr, actual_fpr=fpr, detection_rate=tpr,
                               precision_at_base_rate=float(prec))
    return out


def known_class_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, balanced_accuracy_score
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
                weighted_f1=float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
                macro_f1=float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
                mcc=float(matthews_corrcoef(y_true, y_pred)))


def evaluate_scores(dataset, holdout, scores_val, scores_test, yva, yte, classes):
    """Zero-day protocol for one anomaly score (higher = more anomalous).

    Negatives: benign test samples ("vs benign", the protocol of the original submission) or,
    for ``extended_vs_known``, benign + known-attack test samples (open-set / novelty protocol).
    Positives: (a) held-out class test samples only
    (the protocol of the original submission) and (b) held-out class val+test samples
    (never used for training, threshold or model selection).
    """
    benign = classes.index(DATASETS[dataset]['benign'])
    neg = scores_test[yte == benign]
    hidx = [classes.index(c) for c in holdout]
    neg_known = scores_test[~np.isin(yte, hidx)]   # benign + known attack classes (test)
    val_neg = scores_val[yva == benign]
    res = {}
    for c in holdout:
        ci = classes.index(c)
        pos_t = scores_test[yte == ci]
        pos_e = np.concatenate([pos_t, scores_val[yva == ci]])
        r_t = auroc_delong(pos_t, neg)
        r_e = auroc_delong(pos_e, neg)
        entry = dict(test_only=r_t, extended=r_e,
                     extended_vs_known=auroc_delong(pos_e, neg_known))
        if len(pos_e) < 200:
            entry['extended_bootstrap'] = auroc_bootstrap_pos(pos_e, neg)
        entry['sweep_extended'] = sweep(val_neg, neg, pos_e)
        res[c] = entry
    return res
