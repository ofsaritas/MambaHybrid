"""Poll experiment outputs and print one line per milestone (used with the Monitor tool)."""
import json
import time
from pathlib import Path

EXP = Path(__file__).parent
RUNS = EXP / 'runs'
STATE = EXP / 'milestones_emitted.json'


def done(ds, run, seeds):
    return all((RUNS / ds / run / f'seed_{s}' / 'metrics' / 'run_summary.json').exists() for s in seeds)


M = {
    'M1 UNSW joint x5 + AE-only x5 finished': lambda: done('UNSW-NB15', 'joint', [42, 1, 2, 3, 4]) and done('UNSW-NB15', 'ae_only', [42, 1, 2, 3, 4]),
    'M2 CICIDS v1+v2 seed 42 finished': lambda: done('CICIDS2017', 'v1_joint', [42]) and done('CICIDS2017', 'v2_joint', [42]),
    'M3 CICIDS main (v1,v2 x3 seeds + AE-only x3) finished': lambda: done('CICIDS2017', 'v1_joint', [42, 1, 2]) and done('CICIDS2017', 'v2_joint', [42, 1, 2]) and done('CICIDS2017', 'ae_only', [42, 1, 2]),
    'M4 CICIDS v3 family holdout x3 finished': lambda: done('CICIDS2017', 'v3_joint', [42, 1, 2]),
    'M5 UNSW sensitivity (orders, class weights) finished': lambda: all(done('UNSW-NB15', r, [42, 1, 2]) for r in ('order_reversed', 'order_perm1', 'order_perm2', 'joint_cw')),
    'M6 CICIDS sensitivity (orders, class weights) finished': lambda: done('CICIDS2017', 'v2_order_reversed', [42]) and done('CICIDS2017', 'v2_order_perm1', [42]) and done('CICIDS2017', 'v2_joint_cw', [42]),
    'M7 CICIDS seeds 3,4 finished (ALL TRAINING DONE)': lambda: done('CICIDS2017', 'v1_joint', [3, 4]) and done('CICIDS2017', 'v2_joint', [3, 4]),
    'B1 baselines cicids_v1 saved': lambda: (EXP / 'baselines' / 'cicids_v1.json').exists(),
    'B2 baselines cicids_v2 saved': lambda: (EXP / 'baselines' / 'cicids_v2.json').exists(),
    'B3 baselines cicids_v3_dosfamily saved': lambda: (EXP / 'baselines' / 'cicids_v3_dosfamily.json').exists(),
}
emitted = set(json.load(open(STATE))) if STATE.exists() else set()
seen_fail = set()
t_end = time.time() + 29 * 60
while time.time() < t_end:
    for name, fn in M.items():
        if name not in emitted and fn():
            emitted.add(name)
            json.dump(sorted(emitted), open(STATE, 'w'))
            print('MILESTONE', name, flush=True)
    q = EXP / 'queue_status.json'
    if q.exists():
        try:
            for x in json.load(open(q))['log']:
                key = (x['ds'], x['run'], x['seed'])
                if str(x['state']).startswith('FAILED') and key not in seen_fail:
                    seen_fail.add(key)
                    print('FAILED RUN', key, x['state'], flush=True)
        except Exception:
            pass
    time.sleep(60)
print('monitor window ended (re-arm if needed)', flush=True)
