"""Fused selective-scan kernels in Triton (forward and backward).

Computes, for every (batch b, channel d), the recurrence of the Mamba selective SSM

    h_t[d, n] = exp(dt_t[d] * A[d, n]) * h_{t-1}[d, n] + dt_t[d] * x_t[d] * B_t[n]
    y_t[d]    = sum_n C_t[n] * h_t[d, n]

without materialising the (B, L, D, N) discretisation tensors. It is a drop-in
replacement for `SelectiveScanFn` in `networks.py` (same maths, same fp32
accumulation) and is used automatically when Triton and a CUDA device are
available.  Verified against the pure-PyTorch reference in
`scripts/verify_equivalence.py`.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan_fwd_kernel(dt_ptr, x_ptr, B_ptr, C_ptr, A_ptr, y_ptr, H_ptr,
                     L, D,
                     N: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    pd = tl.program_id(1)
    offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, N)
    md = offs_d < D
    A = tl.load(A_ptr + offs_d[:, None] * N + offs_n[None, :],
                mask=md[:, None], other=0.0)
    h = tl.zeros([BLOCK_D, N], dtype=tl.float32)
    for t in range(0, L):
        base = (b * L + t) * D
        dt = tl.load(dt_ptr + base + offs_d, mask=md, other=0.0)
        x = tl.load(x_ptr + base + offs_d, mask=md, other=0.0)
        bn = tl.load(B_ptr + (b * L + t) * N + offs_n)
        cn = tl.load(C_ptr + (b * L + t) * N + offs_n)
        a = tl.exp(dt[:, None] * A)
        h = a * h + (dt * x)[:, None] * bn[None, :]
        y = tl.sum(h * cn[None, :], axis=1)
        tl.store(y_ptr + base + offs_d, y, mask=md)
        tl.store(H_ptr + (base + offs_d[:, None]) * N + offs_n[None, :], h,
                 mask=md[:, None])


@triton.jit
def _scan_bwd_kernel(dt_ptr, x_ptr, B_ptr, C_ptr, A_ptr, H_ptr, gy_ptr,
                     ddt_ptr, dx_ptr, dB_ptr, dC_ptr, dA_ptr,
                     L, D,
                     N: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    pd = tl.program_id(1)
    offs_d = pd * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, N)
    md = offs_d < D
    A = tl.load(A_ptr + offs_d[:, None] * N + offs_n[None, :],
                mask=md[:, None], other=0.0)
    carry = tl.zeros([BLOCK_D, N], dtype=tl.float32)
    dA_acc = tl.zeros([BLOCK_D, N], dtype=tl.float32)
    for i in range(0, L):
        t = L - 1 - i
        base = (b * L + t) * D
        dt = tl.load(dt_ptr + base + offs_d, mask=md, other=0.0)
        x = tl.load(x_ptr + base + offs_d, mask=md, other=0.0)
        gy = tl.load(gy_ptr + base + offs_d, mask=md, other=0.0)
        bn = tl.load(B_ptr + (b * L + t) * N + offs_n)
        cn = tl.load(C_ptr + (b * L + t) * N + offs_n)
        a = tl.exp(dt[:, None] * A)
        h = tl.load(H_ptr + (base + offs_d[:, None]) * N + offs_n[None, :],
                    mask=md[:, None], other=0.0)
        hprev = tl.load(H_ptr + (base - D + offs_d[:, None]) * N
                        + offs_n[None, :],
                        mask=md[:, None] & (t > 0), other=0.0)
        g = gy[:, None] * cn[None, :] + carry
        gb = tl.sum(g * bn[None, :], axis=1)
        ddt = tl.sum(g * hprev * A * a, axis=1) + x * gb
        dx = dt * gb
        d_b = tl.sum(g * (dt * x)[:, None], axis=0)
        d_c = tl.sum(gy[:, None] * h, axis=0)
        tl.store(ddt_ptr + base + offs_d, ddt, mask=md)
        tl.store(dx_ptr + base + offs_d, dx, mask=md)
        tl.atomic_add(dB_ptr + (b * L + t) * N + offs_n, d_b)
        tl.atomic_add(dC_ptr + (b * L + t) * N + offs_n, d_c)
        dA_acc += g * hprev * dt[:, None] * a
        carry = a * g
    tl.atomic_add(dA_ptr + offs_d[:, None] * N + offs_n[None, :], dA_acc,
                  mask=md[:, None])


class TritonSelectiveScan(torch.autograd.Function):
    BLOCK_D = 32

    @staticmethod
    def forward(ctx, dt, x, Bm, Cm, A):
        dt, x, Bm, Cm, A = [t.contiguous().float() for t in (dt, x, Bm, Cm, A)]
        Bsz, L, D = dt.shape
        N = A.shape[1]
        y = torch.empty_like(dt)
        H = torch.empty(Bsz, L, D, N, device=dt.device, dtype=torch.float32)
        grid = (Bsz, triton.cdiv(D, TritonSelectiveScan.BLOCK_D))
        _scan_fwd_kernel[grid](dt, x, Bm, Cm, A, y, H, L, D, N=N,
                               BLOCK_D=TritonSelectiveScan.BLOCK_D,
                               num_warps=1)
        ctx.save_for_backward(dt, x, Bm, Cm, A, H)
        return y

    @staticmethod
    def backward(ctx, gy):
        dt, x, Bm, Cm, A, H = ctx.saved_tensors
        gy = gy.contiguous().float()
        Bsz, L, D = dt.shape
        N = A.shape[1]
        ddt = torch.empty_like(dt)
        dx = torch.empty_like(dt)
        dB = torch.zeros_like(Bm)
        dC = torch.zeros_like(Cm)
        dA = torch.zeros_like(A)
        grid = (Bsz, triton.cdiv(D, TritonSelectiveScan.BLOCK_D))
        _scan_bwd_kernel[grid](dt, x, Bm, Cm, A, H, gy, ddt, dx, dB, dC, dA,
                               L, D, N=N,
                               BLOCK_D=TritonSelectiveScan.BLOCK_D,
                               num_warps=1)
        return ddt, dx, dB, dC, dA


def triton_selective_scan(dt, x, Bm, Cm, A):
    return TritonSelectiveScan.apply(dt, x, Bm, Cm, A)
