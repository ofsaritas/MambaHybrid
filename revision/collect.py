"""Collect all revision results into one structure (used by the table/macro generators)."""
import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).parent
RUNS = EXP / 'runs'
BASE = EXP / 'baselines'

CFG = {
    'v1': dict(ds='CICIDS2017', run='v1_joint', base='cicids_v1', ae_tag='v1',
               holdout=['Bot', 'PortScan']),
    'v2': dict(ds='CICIDS2017', run='v2_joint', base='cicids_v2', ae_tag=None,
               holdout=['DDoS', 'DoS Hulk']),
    'v3': dict(ds='CICIDS2017', run='v3_joint', base='cicids_v3_dosfamily', ae_tag='v3',
               holdout=['DDoS', 'DoS Hulk', 'DoS GoldenEye', 'DoS slowloris', 'DoS Slowhttptest']),
    'unsw': dict(ds='UNSW-NB15', run='joint', base='unsw', ae_tag=None,
                 holdout=['Worms', 'Shellcode']),
}
MH_SCORES = ['reconstruction', 'msp', 'energy', 'max_logit', 'p_attack']


def load_runs(ds, run, fname='eval.json'):
    out = {}
    for d in sorted((RUNS / ds / run).glob('seed_*')) if (RUNS / ds / run).exists() else []:
        f = d / fname
        if f.exists():
            out[int(d.name.split('_')[1])] = json.load(open(f))
    return out


def vals(evals, score, cls, key='extended', field='auroc'):
    return [e['zeroday'][score][cls][key][field] for e in evals.values()]


def ms(v):
    v = np.asarray(v, dtype=float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))


def collect():
    R = {}
    for k, c in CFG.items():
        entry = dict(cfg=c)
        entry['joint'] = load_runs(c['ds'], c['run'])
        entry['joint_last'] = load_runs(c['ds'], c['run'], 'eval_last.json')
        ae_name = 'ae_only'
        fname = 'eval.json' if c['ae_tag'] is None else f"eval_{c['ae_tag']}.json"
        entry['ae_only'] = load_runs(c['ds'], ae_name, fname)
        bf = BASE / f"{c['base']}.json"
        entry['baselines'] = json.load(open(bf)) if bf.exists() else None
        R[k] = entry
    return R


if __name__ == '__main__':
    R = collect()
    for k, e in R.items():
        print(k, 'joint seeds', sorted(e['joint']), '| ae_only', sorted(e['ae_only']),
              '| baselines', e['baselines'] is not None)
        if not e['joint']:
            continue
        for c in e['cfg']['holdout']:
            line = f'  {c:16s}'
            for sc in MH_SCORES:
                m, s, n = ms(vals(e['joint'], sc, c))
                line += f' {sc[:5]} {m:.3f}±{s:.3f}'
            if e['ae_only']:
                m, s, n = ms(vals(e['ae_only'], 'reconstruction', c))
                line += f' | AE-only {m:.3f}±{s:.3f}'
            print(line)
