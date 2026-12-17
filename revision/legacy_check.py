import os
"""Identical weights, identical inputs: CUDA-kernel-trained checkpoints evaluated with the
pure-PyTorch/Triton implementation, compared with the metrics stored by the original
(official CUDA kernel) evaluation.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import revision_eval as E  # noqa: E402

REV = Path(__file__).parent
KOD = Path(os.environ.get('MH_LEGACY_DIR', 'legacy_outputs/CICIDS2017'))
CASES = {'v1': 'mamba_hybrid', 'v2': 'mamba_hybrid_v2'}
out = {}
for tag, name in CASES.items():
    src = KOD / name / 'seed_42'
    dst = REV / 'legacy' / name / 'seed_42'
    (dst / 'checkpoints').mkdir(parents=True, exist_ok=True)
    shutil.copy(src / 'checkpoints' / 'best.pt', dst / 'checkpoints' / 'best.pt')
    shutil.copy(src / 'config_snapshot.yaml', dst / 'config_snapshot.yaml')
    res = E.evaluate_run(dst, 'CICIDS2017')
    stored_an = json.load(open(src / 'metrics' / 'anomaly_results.json', encoding='utf-8'))
    stored_tm = json.load(open(src / 'metrics' / 'test_metrics.json', encoding='utf-8'))
    cmp = {'zeroday_auroc_test_only': {}, 'known_class_metrics': {}, 'recon_error': {}}
    for c, v in stored_an['zeroday_holdout'].items():
        ours = res['zeroday']['reconstruction'][c]['test_only']['auroc']
        cmp['zeroday_auroc_test_only'][c] = dict(stored_official_kernel=v['auroc'], ours=ours,
                                                 abs_diff=abs(ours - v['auroc']))
    for k in ('accuracy', 'weighted_f1', 'macro_f1', 'mcc'):
        ours = res['known_class_metrics'][k]
        cmp['known_class_metrics'][k] = dict(stored_official_kernel=stored_tm[k], ours=ours,
                                             abs_diff=abs(ours - stored_tm[k]))
    cmp['recon_error']['benign_mean'] = dict(stored_official_kernel=stored_an['recon_err_benign_mean'],
                                             ours=res['recon_error_mean']['benign_test'],
                                             abs_diff=abs(stored_an['recon_err_benign_mean']
                                                          - res['recon_error_mean']['benign_test']))
    out[tag] = cmp
    print(tag, json.dumps(cmp, indent=1))
json.dump(out, open(REV / 'legacy' / 'legacy_comparison.json', 'w'), indent=1)
