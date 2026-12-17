"""Equivalence check: official `mamba_ssm.Mamba` block vs the pure-PyTorch block.

The official CUDA selective-scan kernel cannot be built on the Windows
workstation used for the experiments, so the comparison is made against the
official Mamba *module* from the PyPI source distribution, executed with the
official pure-PyTorch reference scan (`selective_scan_ref`), which is the
function the upstream CUDA kernel is validated against.

Same weights and same inputs are passed through (i) the official module and
(ii) three implementations of our block: Triton fused scan, torch scan with a
manual backward pass, and the original TorchScript sequential scan. Forward
outputs and all gradients (input and every parameter) are compared, and the
initialisation of dt_proj is compared to the official one.

Usage:  python scripts/verify_equivalence.py
"""

import io
import json
import os
import sys
import tarfile
import tempfile
import types
import urllib.request

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_official():
    meta = json.load(urllib.request.urlopen('https://pypi.org/pypi/mamba-ssm/json', timeout=30))
    version = meta['info']['version']
    sdist = [u for u in meta['urls'] if u['packagetype'] == 'sdist'][0]
    cache = os.path.join(tempfile.gettempdir(), f'mamba_ssm_official_{version}')
    if not os.path.isdir(cache):
        data = urllib.request.urlopen(sdist['url'], timeout=120).read()
        tf = tarfile.open(fileobj=io.BytesIO(data), mode='r:gz')
        want = ('modules/mamba_simple.py', 'ops/selective_scan_interface.py', 'utils/torch.py')
        os.makedirs(cache)
        for m in tf.getmembers():
            if any(m.name.endswith(w) for w in want):
                tf.extract(m, cache)
    root = os.path.join(cache, f'mamba_ssm-{version}')
    sys.path.insert(0, root)
    # the CUDA extension and Triton layer-norm are not needed for the reference path
    sys.modules['selective_scan_cuda'] = types.ModuleType('selective_scan_cuda')
    tri = types.ModuleType('mamba_ssm.ops.triton')
    ln = types.ModuleType('mamba_ssm.ops.triton.layer_norm')
    ln._layer_norm_fwd = None
    sys.modules['mamba_ssm.ops.triton'] = tri
    sys.modules['mamba_ssm.ops.triton.layer_norm'] = ln
    from mamba_ssm.modules import mamba_simple
    from mamba_ssm.ops import selective_scan_interface as ssi
    mamba_simple.selective_scan_fn = ssi.selective_scan_ref
    return mamba_simple.Mamba, version


def max_rel(a, b):
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-30))


def run(Mod, x):
    x = x.clone().requires_grad_(True)
    y = Mod(x)
    w = torch.linspace(-1, 1, y.numel(), device=y.device, dtype=y.dtype).reshape_as(y)
    (y * w).sum().backward()
    grads = {k: p.grad.clone() for k, p in Mod.named_parameters()}
    return y.detach(), x.grad.clone(), grads


def main():
    from src.models import networks as nw
    Official, version = load_official()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = {'official_mamba_ssm_version': version, 'device': dev,
               'official_scan': 'selective_scan_ref (pure PyTorch)', 'cases': []}

    variants = {
        'reference_torchscript': dict(use_reference_scan=True),
        'torch_manual_backward': dict(use_torch_scan=True),
        'triton_fused': dict(),
    }
    # The official reference scan itself casts u, delta, B, C to float32, so the
    # module-level comparison is made in float32 (3 independent weight/input draws).
    for dtype in (torch.float32,):
      for rep in range(3):
        for L in (70, 42):
            torch.manual_seed(1234 + L + 100 * rep)
            off = Official(d_model=128, d_state=16, d_conv=4, expand=2,
                           use_fast_path=False).to(dev).to(dtype)
            # keep fp32 master parameters (A_log, D) as in the official code
            x = torch.randn(16, L, 128, device=dev, dtype=dtype)
            y0, gx0, g0 = run(off, x)
            for name, flags in variants.items():
                if name == 'triton_fused' and (dtype != torch.float32 or dev != 'cuda'
                                               or not nw.TRITON_SCAN_AVAILABLE):
                    continue
                ours = nw._SelectiveSSM(128, 16, 4, 2).to(dev).to(dtype)
                ours.load_state_dict(off.state_dict(), strict=True)
                for k, v in flags.items():
                    setattr(ours, k, v)
                if name == 'triton_fused':
                    ours.use_reference_scan = False
                y1, gx1, g1 = run(ours, x)
                case = {
                    'dtype': str(dtype).replace('torch.', ''), 'seq_len': L, 'draw': rep,
                    'implementation': name,
                    'forward_max_abs': float((y0 - y1).abs().max()),
                    'forward_max_rel': max_rel(y1, y0),
                    'input_grad_max_rel': max_rel(gx1, gx0),
                    'param_grad_max_rel': {k: max_rel(g1[k], g0[k]) for k in g0},
                }
                case['all_grad_max_rel'] = max([case['input_grad_max_rel']]
                                               + list(case['param_grad_max_rel'].values()))
                results['cases'].append(case)
                print(f"draw{rep} {case['dtype']:8s} L={L:3d} {name:24s} fwd_rel={case['forward_max_rel']:.2e} "
                      f"grad_rel_max={case['all_grad_max_rel']:.2e}")

    # initialisation: compare dt_proj bias / weight distributions (500 draws each)
    torch.manual_seed(0)
    ob, ow, nb, nwt = [], [], [], []
    for _ in range(500):
        o = Official(d_model=128, d_state=16, d_conv=4, expand=2, use_fast_path=False)
        n = nw._SelectiveSSM(128, 16, 4, 2)
        ob.append(torch.nn.functional.softplus(o.dt_proj.bias.detach()).numpy())
        nb.append(torch.nn.functional.softplus(n.dt_proj.bias.detach()).numpy())
        ow.append(o.dt_proj.weight.detach().numpy().ravel())
        nwt.append(n.dt_proj.weight.detach().numpy().ravel())
    from scipy.stats import ks_2samp
    ob, nb, ow, nwt = [np.concatenate(v) for v in (ob, nb, ow, nwt)]
    results['init_dt_bias_softplus'] = {
        'official_min_max_mean': [float(ob.min()), float(ob.max()), float(ob.mean())],
        'ours_min_max_mean': [float(nb.min()), float(nb.max()), float(nb.mean())],
        'ks_pvalue': float(ks_2samp(ob, nb).pvalue)}
    results['init_dt_weight'] = {
        'official_std': float(ow.std()), 'ours_std': float(nwt.std()),
        'ks_pvalue': float(ks_2samp(ow, nwt).pvalue)}
    print('init dt bias KS p =', results['init_dt_bias_softplus']['ks_pvalue'],
          '| dt weight KS p =', results['init_dt_weight']['ks_pvalue'])

    out = os.path.join(ROOT, 'results', 'equivalence_check.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(results, open(out, 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
