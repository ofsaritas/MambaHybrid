"""Sequential experiment queue for the IJISS revision (one GPU, skips finished runs)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REV = Path(__file__).resolve().parent
REPO = REV.parent
RUNS = REV / 'runs'
LOGS = REV / 'logs'
LOGS.mkdir(exist_ok=True)

# (config, dataset_dir_name, run_name, seed, mode, feature_order)
Q = []
def add(cfg, ds, run, seed, mode='joint', order='orig'):
    Q.append(dict(cfg=cfg, ds=ds, run=run, seed=seed, mode=mode, order=order))

for s in (42, 1, 2, 3, 4):
    add('unsw', 'UNSW-NB15', 'joint', s)
add('cicids_v1', 'CICIDS2017', 'v1_joint', 42)
add('cicids_v2', 'CICIDS2017', 'v2_joint', 42)
for s in (42, 1, 2, 3, 4):
    add('unsw', 'UNSW-NB15', 'ae_only', s, 'ae_only')
add('cicids_v2', 'CICIDS2017', 'ae_only', 42, 'ae_only')
for s in (1, 2):
    add('cicids_v1', 'CICIDS2017', 'v1_joint', s)
    add('cicids_v2', 'CICIDS2017', 'v2_joint', s)
    add('cicids_v2', 'CICIDS2017', 'ae_only', s, 'ae_only')
for s in (42, 1, 2):
    add('cicids_v3_dosfamily', 'CICIDS2017', 'v3_joint', s)
for o in ('reversed', 'perm1', 'perm2'):
    for s in (42, 1, 2):
        add('unsw', 'UNSW-NB15', f'order_{o}', s, 'joint', o)
for s in (42, 1, 2):
    add('unsw_cw', 'UNSW-NB15', 'joint_cw', s)
for o in ('reversed', 'perm1'):
    for s in (42, 1, 2):
        add('cicids_v2', 'CICIDS2017', f'v2_order_{o}', s, 'joint', o)
add('cicids_v2_cw', 'CICIDS2017', 'v2_joint_cw', 42)
for s in (1, 2):  # same seeds as the v2 order variants, so the sensitivity table compares three seeds
    add('cicids_v2_cw', 'CICIDS2017', 'v2_joint_cw', s)
for s in (3, 4):
    add('cicids_v1', 'CICIDS2017', 'v1_joint', s)
    add('cicids_v2', 'CICIDS2017', 'v2_joint', s)

# round 2: main configurations with five seeds, and a second fixed permutation on CICIDS2017 v2
for s in (3, 4):
    add('cicids_v3_dosfamily', 'CICIDS2017', 'v3_joint', s)
    add('cicids_v2', 'CICIDS2017', 'ae_only', s, 'ae_only')
for s in (42, 1, 2):
    add('cicids_v2', 'CICIDS2017', 'v2_order_perm2', s, 'joint', 'perm2')

status = REV / 'queue_status.json'
done_log = []
env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
for i, j in enumerate(Q):
    out = RUNS / j['ds'] / j['run'] / f"seed_{j['seed']}"
    if (out / 'metrics' / 'run_summary.json').exists():
        done_log.append({**j, 'state': 'skipped_done'})
        continue
    cmd = [sys.executable, '-m', 'multi.train_hybrid', '--config', str(REV / 'configs' / f"{j['cfg']}.yaml"),
           '--seed', str(j['seed']), '--mode', j['mode'], '--feature_order', j['order'],
           '--run_name', j['run']]
    log = LOGS / f"{j['ds']}_{j['run']}_seed{j['seed']}.log"
    t0 = time.time()
    with open(log, 'w', encoding='utf-8') as lf:
        rc = subprocess.call(cmd, cwd=str(REPO), env=env, stdout=lf, stderr=subprocess.STDOUT)
    done_log.append({**j, 'state': 'ok' if rc == 0 else f'FAILED rc={rc}',
                     'minutes': round((time.time() - t0) / 60, 1)})
    status.write_text(json.dumps({'finished': i + 1, 'total': len(Q), 'log': done_log}, indent=1))
    print(f"[{i+1}/{len(Q)}] {j['ds']}/{j['run']}/seed{j['seed']}: {done_log[-1]['state']} "
          f"({done_log[-1].get('minutes')} min)", flush=True)
status.write_text(json.dumps({'finished': len(Q), 'total': len(Q), 'log': done_log, 'ALL_DONE': True}, indent=1))
print('QUEUE COMPLETE', flush=True)
