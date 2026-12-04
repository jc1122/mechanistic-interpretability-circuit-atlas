"""Bank-1 dense readout/feedback. Only the Torch reference materializes a vocab plane.

A row program keeps its vocab tiles local. Save two FP32 scalars per row (the max
and log of the shifted denominator, separately to avoid cancellation). Backward
remakes the probabilities; a second grid reduces dR and dE along rows, with a
bounded split-K workspace instead of a vocab-plane adjoint or per-row atomics.
"""
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
except ImportError:  # CPU-only PyTorch distributions need not ship Triton
    triton = None

_INTERPRET = os.environ.get('TRITON_INTERPRET') == '1'
# An installed CUDA wheel alone does not provide an Intel XPU backend. Query
# the registry once outside graph capture, without initializing a device.
_ACCELS = () if triton is None else tuple(dev for dev, name in
    (('cuda', 'hip' if torch.version.hip else 'cuda'), ('xpu', 'xpu'))
    if any(b.compiler.supports_target(GPUTarget(name, 0, 32)) for b in triton.backends.backends.values()))


def _reference(h, u, readout, emb, temp, target, valid):
    lp = (F.linear(u, readout).float() / temp).log_softmax(-1)
    soft = lp.exp().to(h.dtype) @ emb
    if target is None:  # discarded prefix: no indexed loss or consistency work
        return soft, None
    ce = F.nll_loss(lp.transpose(1, 2), target, ignore_index=-100)
    cons = ((h - soft).square().sum(-1) * valid).sum() / valid.sum().clamp_min(1)
    return soft, torch.stack((ce, cons))


if triton is not None:
    # The NumPy interpreter stores bf16 as uint16; widen dot *operands* there,
    # not on an accelerator. All AMP rounding boundaries are still explicit.
    _NUMPY_DOT = tl.constexpr(_INTERPRET)

    @triton.jit
    def _dot(a, b, acc=None):
        if _NUMPY_DOT:
            a = a.to(tl.float32)
            b = b.to(tl.float32)
        return tl.dot(a, b, acc=acc, input_precision='ieee')

    @triton.jit
    def _tile(A, row, d, N: tl.constexpr, D: tl.constexpr):
        return tl.load(A + row[:, None] * D + d[None, :],
                       (row[:, None] < N) & (d[None, :] < D), other=0)

    @triton.jit
    def _scores(u, w, t, v, V: tl.constexpr):
        # F.linear under AMP rounds its output BEFORE division and log_softmax.
        z = _dot(u, tl.trans(w)).to(u.dtype).to(tl.float32) / t
        return tl.where(v[None, :] < V, z, -float('inf'))

    @triton.jit
    def _columns(x, cols, M: tl.constexpr, C: tl.constexpr):
        return tl.gather(x, tl.broadcast_to(cols[None, :], (M, C)), axis=1)

    @triton.jit
    def _readout(x, W, v, V: tl.constexpr, D: tl.constexpr, M: tl.constexpr, S: tl.constexpr):
        # The accumulator has all vocab columns; NEVER stage the full 512x64
        # operand. A short K loop bounds SLM/register pressure on smaller cards.
        z = tl.full((M, S), 0, tl.float32)
        for i in range(tl.cdiv(D, 16)):
            d = i * 16 + tl.arange(0, 16)
            z = _dot(_columns(x, d, M, 16), tl.trans(_tile(W, v, d, V, D)), z)
        return z.to(x.dtype).to(tl.float32)

    @triton.jit
    def _project(p, W, d, V: tl.constexpr, D: tl.constexpr, M: tl.constexpr, K: tl.constexpr, C: tl.constexpr):
        out = tl.full((M, K), 0, tl.float32)
        for i in range(tl.cdiv(V, C)):
            v = i * C + tl.arange(0, C)
            out = _dot(_columns(p, v, M, C), _tile(W, v, d, V, D), out)
        return out

    @triton.jit
    def _feedback_fwd(U, R, E, H, Temp, Y, Valid, Soft, Rows, Parts,
                      N: tl.constexpr, D: tl.constexpr, V: tl.constexpr,
                      M: tl.constexpr, K: tl.constexpr, C: tl.constexpr, STATS: tl.constexpr):
        pid = tl.program_id(0)
        row = pid * M + tl.arange(0, M)
        d = tl.arange(0, K)
        u = _tile(U, row, d, N, D)
        S: tl.constexpr = max(C, triton.next_power_of_2(V))
        v = tl.arange(0, S)
        z = _readout(u, R, v, V, D, M, S) / tl.load(Temp)
        z = tl.where(v[None, :] < V, z, -float('inf'))
        mx = tl.max(z, 1)
        shifted = z - mx[:, None]
        ld = tl.log(tl.sum(tl.exp(shifted), 1))
        lp = shifted - ld[:, None]
        if STATS:
            y = tl.load(Y + row, row < N, other=-100)
            col = tl.maximum(0, tl.minimum(y, V - 1)).to(tl.int32)  # safe even for ignored labels
            indexed = tl.reshape(tl.gather(lp, col[:, None], axis=1), (M,))
            nll = tl.where(y != -100, -indexed, 0.)
        soft_out = _project(tl.exp(lp).to(u.dtype), E, d, V, D, M, K, C).to(u.dtype)
        tl.store(Soft + row[:, None] * D + d[None, :], soft_out, (row[:, None] < N) & (d[None, :] < D))
        if STATS:
            delta = _tile(H, row, d, N, D) - soft_out.to(tl.float32)
            live = tl.load(Valid + row, row < N, other=0) != 0
            tl.store(Rows + row, mx, row < N)
            tl.store(Rows + N + row, ld, row < N)
            tl.store(Parts + 4 * pid, tl.sum(nll, 0))
            tl.store(Parts + 4 * pid + 1, tl.sum(tl.where(live, tl.sum(delta * delta, 1), 0.), 0))
            tl.store(Parts + 4 * pid + 2, tl.sum((y != -100).to(tl.int32), 0))
            tl.store(Parts + 4 * pid + 3, tl.sum(live.to(tl.int32), 0))

    @triton.jit
    def _dlogp(p, gs, e, y, v, gce):
        # exp's VJP uses the unrounded p; the matmul VJP has AMP's dtype.
        dp = _dot(gs, tl.trans(e)).to(gs.dtype).to(tl.float32)
        return p * dp - tl.where(v[None, :] == y[:, None], gce, 0.)

    @triton.jit
    def _feedback_bwd_rows(U, R, E, H, Temp, Y, Valid, Soft, Rows, GSoft, Scales,
                           DU, DH, GS, RowSum, DT, N: tl.constexpr, D: tl.constexpr, V: tl.constexpr,
                           M: tl.constexpr, K: tl.constexpr, C: tl.constexpr, WEIGHTS: tl.constexpr,
                           WANT_DT: tl.constexpr):
        pid = tl.program_id(0)
        row = pid * M + tl.arange(0, M)
        d = tl.arange(0, K)
        at = row[:, None] * D + d[None, :]
        mask = (row[:, None] < N) & (d[None, :] < D)
        u = _tile(U, row, d, N, D)
        mx = tl.load(Rows + row, row < N, other=0)
        ld = tl.load(Rows + N + row, row < N, other=0)
        y = tl.load(Y + row, row < N, other=-100)
        live = tl.load(Valid + row, row < N, other=0) != 0
        t = tl.load(Temp)
        gce = tl.load(Scales)
        delta = _tile(H, row, d, N, D) - _tile(Soft, row, d, N, D).to(tl.float32)
        dh = (2. * delta) * tl.where(live, tl.load(Scales + 1), 0.)[:, None]
        tl.store(DH + at, dh, mask)
        gs = (_tile(GSoft, row, d, N, D).to(tl.float32) - dh.to(u.dtype).to(tl.float32)).to(u.dtype)
        S: tl.constexpr = max(C, triton.next_power_of_2(V))
        v = tl.arange(0, S)
        z = _readout(u, R, v, V, D, M, S) / t
        p = tl.where(v[None, :] < V, tl.exp((z - mx[:, None]) - ld[:, None]), 0.)
        dp = _readout(gs, E, v, V, D, M, S)
        # g is the adjoint of log p from both uses (exp and indexed CE).
        # Only its row sum, not dlogits, is needed by the weight-gradient grid.
        g = p * dp - tl.where(y[:, None] == v[None, :], gce, 0.)
        red = tl.sum(g, 1)
        dz = (g - p * red[:, None]) / t
        du = _project(dz.to(u.dtype), R, d, V, D, M, K, C)
        tl.store(DU + at, du, mask)
        if WEIGHTS:
            tl.store(GS + at, gs, mask)
            tl.store(RowSum + row, red, row < N)
        if WANT_DT:
            tl.store(DT + pid, -tl.sum(tl.sum(dz * z, 1), 0))

    @triton.jit
    def _feedback_bwd_weights(U, R, E, Temp, Y, Rows, GS, RowSum, Scales, DR, DE,
                              N: tl.constexpr, D: tl.constexpr, V: tl.constexpr, M: tl.constexpr,
                              K: tl.constexpr, C: tl.constexpr, GROUPS: tl.constexpr,
                              WANT_R: tl.constexpr, WANT_E: tl.constexpr):
        v = tl.program_id(0) * C + tl.arange(0, C)
        group = tl.program_id(1)
        d = tl.arange(0, K)
        w = _tile(R, v, d, V, D)
        t = tl.load(Temp)
        dr = tl.full((C, K), 0, tl.float32)
        de = tl.full((C, K), 0, tl.float32)
        if WANT_R:
            e = _tile(E, v, d, V, D)
            gce = tl.load(Scales)
        for block in range(group, tl.cdiv(N, M), GROUPS):
            row = block * M + tl.arange(0, M)
            u = _tile(U, row, d, N, D)
            gs = _tile(GS, row, d, N, D)
            mx = tl.load(Rows + row, row < N, other=0)
            ld = tl.load(Rows + N + row, row < N, other=0)
            p = tl.exp((_scores(u, w, t, v, V) - mx[:, None]) - ld[:, None])
            if WANT_E:
                de = _dot(tl.trans(p.to(u.dtype)), gs, de)
            if WANT_R:
                y = tl.load(Y + row, row < N, other=-100)
                red = tl.load(RowSum + row, row < N, other=0)
                g = _dlogp(p, gs, e, y, v, gce)
                dz = ((g - p * red[:, None]) / t).to(u.dtype)
                dr = _dot(tl.trans(dz), u, dr)
        at = (group * V + v[:, None]) * D + d[None, :]
        mask = (v[:, None] < V) & (d[None, :] < D)
        if WANT_R:
            tl.store(DR + at, dr, mask)
        if WANT_E:
            tl.store(DE + at, de, mask)


def _forward(u, readout, emb, h, temp, target, valid):
    v, d = emb.shape
    n = u.numel() // d
    blocks = triton.cdiv(n, 16)
    soft = torch.empty_like(u)
    rows = parts = None
    if target is not None:
        rows = h.new_empty((2, n))
        parts = h.new_empty((blocks, 4))
    _feedback_fwd[(blocks,)](u, readout, emb, h, temp, target, valid, soft, rows, parts,
                             n, d, v, 16, max(16, triton.next_power_of_2(d)), 32, target is not None,
                             num_warps=8, num_stages=1)
    return soft, rows, parts


class _Feedback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, readout, emb, h, temp, target, valid):
        soft, rows, parts = _forward(u, readout, emb, h, temp, target, valid)
        totals = parts.sum(0)
        # Like mean NLLLoss, an all-ignored batch has NaN CE and zero CE gradient.
        counts = torch.stack((totals[2], totals[3].clamp_min(1)))
        ctx.save_for_backward(u, readout, emb, h, temp, target, valid, soft, rows, counts)
        return soft, totals[:2] / counts

    @staticmethod
    def backward(ctx, gsoft, gstats):
        u, readout, emb, h, temp, target, valid, soft, rows, counts = ctx.saved_tensors
        v, d = emb.shape
        n = u.numel() // d
        blocks, k = triton.cdiv(n, 16), max(16, triton.next_power_of_2(d))
        _, want_r, want_e, _, want_dt, _, _ = ctx.needs_input_grad
        weights = want_r or want_e
        scales = gstats / counts.clamp_min(1)  # all-ignored mean: NaN value, zero CE VJP
        du, dh = torch.empty_like(u), torch.empty_like(h)
        gs = torch.empty_like(u) if weights else None
        red = h.new_empty(n) if weights else None
        dt = h.new_empty(blocks) if want_dt else None
        _feedback_bwd_rows[(blocks,)](u, readout, emb, h, temp, target, valid, soft, rows,
            gsoft.contiguous(), scales, du, dh, gs, red, dt, n, d, v, 16, k, 32, weights, want_dt,
            num_warps=8, num_stages=1)
        dr = de = None
        if weights:
            groups = min(32, triton.cdiv(n, 128))
            shape = (groups, v, d)
            dr = h.new_empty(shape) if want_r else None
            de = h.new_empty(shape) if want_e else None
            _feedback_bwd_weights[(triton.cdiv(v, 16), groups)](u, readout, emb, temp, target, rows,
                gs, red, scales, dr, de, n, d, v, 16, k, 16, groups, want_r, want_e, num_stages=1)
            if want_r:
                dr = dr.sum(0).to(readout.dtype)
            if want_e:
                de = de.sum(0).to(emb.dtype)
        return du, dr, de, dh, dt.sum().reshape_as(temp) if want_dt else None, None, None


def feedback(h, readout, emb, gain, bias, temp, target, valid):
    """Return bare E[p] and [mean indexed CE, mean valid consistency].

    target=None is *only* for the caller's discarded, detached prefix. Norm
    stays in PyTorch so affine gradients, freeze/tying and AMP retain ordinary
    autograd semantics. Unsupported shapes/dtypes use the reference, not a
    silent catch-and-retry after a kernel error or graph capture failure.
    """
    u = F.layer_norm(h, (h.size(-1),), gain, bias)
    device = h.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else u.dtype
    if (triton is None or (device not in _ACCELS and not (device == 'cpu' and _INTERPRET))
            or not h.numel() or h.dtype != torch.float32 or dtype not in (torch.float32, torch.bfloat16)
            or h.size(-1) > 64 or emb.size(0) > 512 or not isinstance(temp, torch.Tensor)
            or temp.numel() != 1 or temp.dtype != torch.float32 or temp.device != h.device):
        return _reference(h, u, readout, emb, temp, target, valid)
    args = (u.to(dtype).contiguous(), readout.to(dtype).contiguous(), emb.to(dtype).contiguous(),
            h.contiguous(), temp, target.contiguous() if target is not None else None,
            valid.contiguous() if target is not None else None)
    if target is None:
        return _forward(*args)[0], None
    return _Feedback.apply(*args)


def _check(dev, mode):
    """One-batch qualification, NOT the three-seed 1.4b training-quality gate."""
    from contextlib import nullcontext
    from copy import deepcopy
    import tempfile
    from ..dense import DenseTrainStep
    from ..model import Config, LFC
    from ..trainer import fp32_reference

    device = torch.device('cuda' if dev == 'rocm' else dev)
    if dev != 'cpu' and (device.type not in _ACCELS or _INTERPRET):
        raise RuntimeError('GPU qualification requires native Triton for this backend')
    if device.type == 'cuda' and bool(torch.version.hip) != (dev == 'rocm'):
        raise ValueError('wrong torch runtime for requested board')
    torch.manual_seed(209)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    close = dict(rtol=1e-5, atol=1e-6)
    n, l, d, v = 3, 47, 64, 466  # vocab tail, row tail, two split-K groups
    h, w, e, gain, bias = (torch.randn(shape, device=device).mul_(scale).requires_grad_()
        for shape, scale in (((n, l, d), 1.), ((v, d), .125), ((v, d), .125), ((d,), .8), ((d,), .2)))
    t = torch.tensor(1.35, device=device, requires_grad=True)
    y = torch.randint(v, (n, l * 2), device=device)[:, ::2]
    y[:, ::3] = -100
    live = torch.rand(n, l, device=device) > .3
    ds = torch.randn_like(h) / (n*l)
    gy = t.new_tensor([.8, .13])
    for ignored in (False, True):
        if ignored:
            y.fill_(-100)
        inputs = (h, w, e, gain, bias, t)
        actual = feedback(*inputs, y, live)
        ref = _reference(h, F.layer_norm(h, (d,), gain, bias), w, e, t, y, live)
        for out, expected in zip(actual, ref):
            torch.testing.assert_close(out, expected, equal_nan=ignored, **close)
        for grad, expected in zip(*(torch.autograd.grad(out, inputs, (ds, gy)) for out in (actual, ref))):
            torch.testing.assert_close(grad, expected, **close)
    with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
        soft, unused = feedback(*inputs, None, live)
        assert unused is None and soft.dtype == torch.bfloat16 and soft.shape == h.shape

    cpu = LFC(Config('language', v, 'fixture', 0, 1, d, 4, 4, 1, 1, tied=True))
    tok = torch.randint(2, v, (2, 19))
    kind = torch.randint(4, tok.shape, dtype=torch.int8)
    target = torch.randint(v, (4, *tok.shape)).masked_fill(kind < 3, -100)

    def run(where, fast, flag, amp, cache):
        m = deepcopy(cpu).to(where)
        with nullcontext() if amp else fp32_reference(m):
            step = DenseTrainStep(m, fast, seed=3, lr=1e-3, consistency_weight=.1, cache_dir=cache,
                                  amp=amp, bptt_last=2, fused_feedback=flag)
            batch = tuple(x.to(where) for x in (tok, kind, target))
            loss, ce, cons = step.dense_loss(*batch, 4, torch.tensor(1.35, device=where))
            loss.backward()
        grads = torch.cat([p.grad.detach().flatten().cpu() for p in m.parameters()])
        return torch.stack((loss, ce, cons)).detach().cpu(), grads

    with tempfile.TemporaryDirectory() as cache:
        ref = run(device, 'off', 'off', False, cache)
        for output, expected in zip(run(device, 'off', 'on', False, cache), ref):
            torch.testing.assert_close(output, expected, **close)
        cpu_loss, cpu_grad = ref if dev == 'cpu' else run('cpu', 'off', 'off', False, cache)
        loss, grad = run(device, mode, 'on', True, cache)
    rel = float((loss[0] - cpu_loss[0]).abs() / cpu_loss[0].abs())
    cos = float(F.cosine_similarity(grad, cpu_grad, dim=0))
    assert torch.isfinite(grad).all() and torch.isfinite(loss).all() and rel <= .01 and cos >= .99, (rel, cos)
    return dict(fp32='pass', bf16_loss_relative_error=rel, bf16_gradient_cosine=cos,
                backend=dev, triton=triton.__version__ if triton else None, interpreter=_INTERPRET)


if __name__ == '__main__':
    import argparse
    import json
    p = argparse.ArgumentParser(description=_check.__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda', 'xpu', 'rocm'), default='cpu')
    p.add_argument('--fast', choices=('off', 'compile', 'graphs'), default='off')
    a = p.parse_args()
    print(json.dumps(_check(a.device, a.fast), allow_nan=False))
