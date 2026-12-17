"""Evaluate MambaHybrid checkpoints under the revised protocol.

For every finished run (``metrics/run_summary.json`` present) this writes ``eval.json``:
known-class classification metrics, zero-day AUROC with DeLong CIs (test-only and
extended val+test positives), FPR sweep, open-set scores from the classifier
(MSP, energy, max-logit), the head-combination analysis and mean reconstruction errors.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from multi.model import MambaHybrid  # noqa: E402
import zd_common as Z  # noqa: E402

REV = Path(__file__).parent
EXTRA_HOLDOUTS = {'v1': ['Bot', 'PortScan'],
                  'v3': ['DDoS', 'DoS Hulk', 'DoS GoldenEye', 'DoS slowloris', 'DoS Slowhttptest']}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


@torch.no_grad()
def forward_all(model, X, bs=4096):
    logits, err = [], []
    for i in range(0, len(X), bs):
        x = torch.tensor(X[i:i + bs], dtype=torch.float32, device=DEV)
        lg, rec = model(x, return_recon=True)
        logits.append(lg.float().cpu().numpy())
        err.append(((x - rec) ** 2).mean(dim=1).cpu().numpy())
    return np.concatenate(logits), np.concatenate(err)


def build_model(ck, cfg):
    mc = cfg.get('model', {})
    m = MambaHybrid(n_features=ck['n_features'], n_classes=ck['n_classes'],
                    d_model=mc.get('d_model', 128), depth=mc.get('depth', 4),
                    d_state=mc.get('d_state', 16), d_conv=mc.get('d_conv', 4),
                    expansion=mc.get('expansion', 2), dropout=mc.get('dropout', 0.1),
                    decoder_depth=cfg.get('hybrid', {}).get('decoder_depth', 2)).to(DEV)
    m.load_state_dict(ck['model'])
    m.eval()
    return m


def logsumexp(a):
    m = a.max(1, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(1, keepdims=True))).ravel()


def evaluate_run(run_dir, dataset, ckpt='best.pt', n_pct=95, holdout_override=None, tag=None):
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / 'checkpoints' / ckpt, map_location=DEV, weights_only=False)
    cfg = yaml.safe_load(open(run_dir / 'config_snapshot.yaml', encoding='utf-8'))
    classes = Z.load_classes(dataset)
    benign = classes.index(Z.DATASETS[dataset]['benign'])
    holdout_idx = ([classes.index(c) for c in holdout_override] if holdout_override
                   else ck['holdout_indices'])
    holdout = [classes[i] for i in holdout_idx]
    kept = sorted(set(range(len(classes))) - set(holdout_idx))
    remap = {o: n for n, o in enumerate(kept)}
    perm = np.array(ck.get('feature_perm', list(range(ck['n_features']))))

    Xva, yva = Z.load_split(dataset, 'val')
    Xte, yte = Z.load_split(dataset, 'test')
    Xva, Xte = Xva[:, perm], Xte[:, perm]
    model = build_model(ck, cfg)
    lg_va, err_va = forward_all(model, Xva)
    lg_te, err_te = forward_all(model, Xte)

    res = dict(run_dir=str(run_dir), dataset=dataset, holdout=holdout,
               mode=ck.get('mode', 'joint'), checkpoint_epoch=ck['epoch'],
               class_weights_applied=ck.get('class_weights_applied', None))

    # ---- known-class classification (held-out classes excluded) ----
    km = ~np.isin(yte, holdout_idx)
    if res['mode'] == 'ae_only':
        res['known_class_metrics'] = None     # classifier head is untrained in this control
    else:
        pred_known = lg_te[km].argmax(1)
        y_known = np.array([remap[v] for v in yte[km]])
        res['known_class_metrics'] = Z.known_class_metrics(y_known, pred_known)
    res['n_known_classes'] = len(kept)
    res['n_test_known'] = int(km.sum())

    # ---- zero-day scores ----
    msp_va, msp_te = 1 - np.exp(lg_va - logsumexp(lg_va)[:, None]).max(1), 1 - np.exp(lg_te - logsumexp(lg_te)[:, None]).max(1)
    en_va, en_te = -logsumexp(lg_va), -logsumexp(lg_te)
    ml_va, ml_te = -lg_va.max(1), -lg_te.max(1)
    bn = remap[benign]
    pa_va = 1 - np.exp(lg_va - logsumexp(lg_va)[:, None])[:, bn]
    pa_te = 1 - np.exp(lg_te - logsumexp(lg_te)[:, None])[:, bn]
    res['zeroday'] = {
        'reconstruction': Z.evaluate_scores(dataset, holdout, err_va, err_te, yva, yte, classes),
        'msp': Z.evaluate_scores(dataset, holdout, msp_va, msp_te, yva, yte, classes),
        'energy': Z.evaluate_scores(dataset, holdout, en_va, en_te, yva, yte, classes),
        'max_logit': Z.evaluate_scores(dataset, holdout, ml_va, ml_te, yva, yte, classes),
        'p_attack': Z.evaluate_scores(dataset, holdout, pa_va, pa_te, yva, yte, classes),
    }
    # classifier scores are only meaningful for models trained with a classifier
    if res['mode'] == 'ae_only':
        for k in ('msp', 'energy', 'max_logit', 'p_attack'):
            res['zeroday'].pop(k)

    # ---- mean reconstruction errors ----
    res['recon_error_mean'] = {'benign_test': float(err_te[yte == benign].mean())}
    for c in holdout:
        res['recon_error_mean'][c] = float(err_te[yte == classes.index(c)].mean())

    # ---- head combination at the 95th-percentile threshold ----
    tau = float(np.percentile(err_va[yva == benign], n_pct))
    res['threshold'] = tau
    res['checkpoint'] = ckpt
    fname = ('eval' if ckpt == 'best.pt' else 'eval_last') + (f'_{tag}' if tag else '') + '.json'
    if res['mode'] == 'ae_only':      # classifier head is untrained: no head combination
        res['head_combination'] = None
        json.dump(res, open(run_dir / fname, 'w'), indent=1)
        return res
    pred_orig_te = np.array(kept)[lg_te.argmax(1)]
    flag = err_te > tau
    pred_attack = pred_orig_te != benign
    groups = {'benign': yte == benign,
              'known_attacks': (~np.isin(yte, holdout_idx)) & (yte != benign)}
    for c in holdout:
        groups[c] = yte == classes.index(c)
    # extended held-out positives (val+test) for the combination table
    Xva_flag = err_va > tau
    pred_attack_va = np.array(kept)[lg_va.argmax(1)] != benign
    comb = {}
    for g, mask in groups.items():
        f, p = flag[mask], pred_attack[mask]
        if g in holdout:
            ci = classes.index(g)
            f = np.concatenate([f, Xva_flag[yva == ci]])
            p = np.concatenate([p, pred_attack_va[yva == ci]])
        n = len(f)
        comb[g] = dict(n=int(n), flagged_by_reconstruction=float(f.mean()),
                       classifier_predicts_attack=float(p.mean()),
                       flagged_and_classifier_attack=float((f & p).mean()),
                       flagged_only=float((f & ~p).mean()),
                       classifier_attack_only=float((~f & p).mean()),
                       neither=float((~f & ~p).mean()),
                       alert_either_head=float((f | p).mean()))
    if res['mode'] != 'ae_only':
      comb['known_attacks']['classifier_correct_class'] = float(
          (pred_orig_te[groups['known_attacks']] == yte[groups['known_attacks']]).mean())
    res['head_combination'] = comb
    res['checkpoint'] = ckpt
    fname = ('eval' if ckpt == 'best.pt' else 'eval_last') + (f'_{tag}' if tag else '') + '.json'
    json.dump(res, open(run_dir / fname, 'w'), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--run_dir')
    ap.add_argument('--dataset')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.run_dir:
        r = evaluate_run(a.run_dir, a.dataset)
        print(json.dumps({k: r[k] for k in ('known_class_metrics',)}, indent=1))
        return
    root = REV / 'runs'
    n = 0
    for ds_dir in sorted(root.iterdir()):
        for run in sorted(ds_dir.iterdir()):
            for seed in sorted(run.glob('seed_*')):
                if (seed / 'metrics' / 'run_summary.json').exists():
                    if not (seed / 'eval.json').exists():
                        evaluate_run(seed, ds_dir.name, 'best.pt')
                        n += 1
                        print('evaluated best', seed, flush=True)
                    if not (seed / 'eval_last.json').exists():
                        evaluate_run(seed, ds_dir.name, 'last.pt')
                        print('evaluated last', seed, flush=True)
                    if run.name == 'ae_only' and ds_dir.name == 'CICIDS2017':
                        for tag, ho in EXTRA_HOLDOUTS.items():
                            if not (seed / f'eval_{tag}.json').exists():
                                evaluate_run(seed, ds_dir.name, 'best.pt', holdout_override=ho, tag=tag)
                                print('evaluated ae_only', tag, seed, flush=True)
    print('evaluated runs:', n)


if __name__ == '__main__':
    main()
