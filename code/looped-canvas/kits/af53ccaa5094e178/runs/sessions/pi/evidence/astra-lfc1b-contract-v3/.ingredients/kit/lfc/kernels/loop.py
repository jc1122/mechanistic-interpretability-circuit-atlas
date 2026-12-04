"""Persistent, forward-only prefix for the bank-1 R1 block.

One program owns a whole example (so every query sees all its keys). The
pass counter is a runtime scalar, not K launches or K unrolled copies. x/h
are FP32, not BF16; only the AMP edges are rounded. No labels, statistics,
activation scratch pointers or saved tensors cross the kernel boundary.

Budget hoisted block matrices against the device's per-workgroup shared
memory. Stream the rest (and the vocab weights) from cache when possible.
Triton controls the final allocation and may still spill registers.
"""
from contextlib import nullcontext
from functools import lru_cache
import os
import warnings

import torch

try:
    import triton
    import triton.language as tl
    from triton.runtime.errors import OutOfResources
except ImportError:  # CPU-only install or a runtime without the Triton plugin
    triton = None


_INTERPRETING = os.environ.get('TRITON_INTERPRET') == '1'
_WARNED = set()


@lru_cache(None)
def _shared_limit(device):
    if device.type == 'cpu':  # interpreter: no driver; default to the SM120 limit
        return 99 * 1024
    return triton.runtime.driver.active.utils.get_device_properties(device.index)['max_shared_mem']


_Q = 8       # query / feedback rows
_C = 32      # vocabulary rows per projection


def _shared_bytes(rows, hoisted, *, int8=False):
    """Single-stage shared-memory allowance, not total live bytes or a spill prediction."""
    matrix = 64 * 64 * (1 if int8 else 2) + (64 * 4 if int8 else 0)
    # Allow whole dot layouts for out/FF1/FF2. Q/K/V are distributed values:
    # only a dynamically selected 16-channel slice of each enters a dot.
    persistent = min(3, hoisted) * matrix
    projections = 3 * 16 * 64 * 2 + (matrix if hoisted == 6 else 0)  # slices + gather exchange
    # Shuffle one [rows,16] BF16 head plane at a time; two KV operands and
    # room for FP32 scores/acc. The BF16 norm layout can span the head loop.
    scores = rows * 16 * 2 + 2 * 16 * 16 * 2 + 2 * _Q * 16 * 4
    attention = rows * 64 * 2 + max(projections, scores)
    # After the head loop: gather BF16 attention or half-width FP32 residual;
    # feedback may stage FP32 master weights *before* rounding for the dot.
    gather = rows * 32 * 4
    feedback = max(_Q * 512 * 2, _C * 64 * 4) + _Q * 64 * 4
    return persistent + max(attention, gather, feedback)


def _staging(length, limit, *, int8=False):
    rows = max(16, 1 << (length - 1).bit_length())
    # Out/MLP are used per live query tile; sliced Q/K/V just once per head/pass.
    hoisted = next((n for n in (6, 3, 0) if _shared_bytes(rows, n, int8=int8) <= limit), None)
    return rows, hoisted


def _slice_epilogue(device_type, limit):
    # Fewer private spills on RDNA3 and Xe2; keep the single full-width dots on SM120.
    return device_type == 'xpu' or limit <= 64 * 1024


if triton is not None:
    _SIM = tl.constexpr(_INTERPRETING)

    @triton.jit
    def _bf(x):
        if _SIM:
            # Interpreter's BF16 dot multiplies uint16 encodings in some
            # releases. Keep exactly the BF16 values in FP32 for numpy.dot.
            u = x.to(tl.float32).to(tl.uint32, bitcast=True)
            u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
            return u.to(tl.float32, bitcast=True)
        else:
            return x.to(tl.bfloat16)

    @triton.jit
    def _norm(x, Gain, Bias):
        # Cheap vectors; avoid keeping replicated FP32 affine parameters live across phases.
        cols = tl.arange(0, 64)
        gain = tl.load(Gain + cols, volatile=True)
        bias = tl.load(Bias + cols, volatile=True)
        d = x - (tl.sum(x, 1) / 64.)[:, None]
        rstd = tl.rsqrt(tl.sum(d * d, 1) / 64. + 1.e-5)
        return _bf(d * rstd[:, None] * gain[None, :] + bias[None, :])

    @triton.jit
    def _rope(x, cos, sin):
        rows: tl.constexpr = x.shape[0]
        halves = x.to(tl.float32).reshape((rows, 2, 8))
        a, b = tl.split(tl.permute(halves, (0, 2, 1)))
        c, s = cos.to(tl.float32), sin.to(tl.float32)
        # rotate() in eager BF16 rounds each product before the add/sub.
        lo = _bf(_bf(a * c).to(tl.float32) - _bf(b * s).to(tl.float32))
        hi = _bf(_bf(b * c).to(tl.float32) + _bf(a * s).to(tl.float32))
        return tl.permute(tl.join(lo, hi), (0, 2, 1)).reshape((rows, 16))

    @triton.jit
    def _rows(x, r):
        idx = r[:, None] + tl.full((r.shape[0], x.shape[1]), 0, tl.int32)
        return tl.gather(x, idx, 0)

    @triton.jit
    def _put_cols(x, tile, g):
        # Insert a contiguous group of 16 channels without an FP32 layout change.
        wide = tl.broadcast_to(tile[:, None, :], (x.shape[0], 4, 16)).reshape(x.shape)
        return tl.where((tl.arange(0, 64) // 16 == g)[None, :], wide, x)

    @triton.jit
    def _attention(ctx, qw, kw, vw, cos, sin, keys, write, L: tl.constexpr, T: tl.constexpr):
        # All rows see the *same* pre-pass K/V. Only this head's projections live
        # across query tiles; no accumulator or score matrix survives the head.
        q = _rope(_bf(tl.dot(ctx, qw)), cos, sin)
        k = _rope(_bf(tl.dot(ctx, kw)), cos, sin)
        v = _bf(tl.dot(ctx, vw))
        out = _bf(tl.full((L, 16), 0., tl.float32))
        for tile in range(L // T):
            r = tile * T + tl.arange(0, T)
            if tl.sum(tl.gather(write, r, 0).to(tl.int32), 0) > 0:
                qr = _rows(q, r)
                top = tl.full((T,), -float('inf'), tl.float32)
                den = tl.full((T,), 0., tl.float32)
                acc = tl.full((T, 16), 0., tl.float32)
                for block in range(L // 16):
                    kr = block * 16 + tl.arange(0, 16)
                    s = tl.dot(qr, tl.trans(_rows(k, kr))) * .25
                    s = tl.where(tl.gather(keys, kr, 0)[None, :], s, -float('inf'))
                    new = tl.maximum(top, tl.max(s, 1))
                    # Even a live query can have *no* valid keys in the first block.
                    safe = tl.where(new == -float('inf'), 0., new)
                    alpha = tl.exp(top - safe)
                    p = tl.exp(s - safe[:, None])
                    den = den * alpha + tl.sum(p, 1)
                    acc = tl.dot(_bf(p), _rows(v, kr), acc * alpha[:, None])
                    top = new
                a = _bf(acc / den[:, None])
                wide = tl.broadcast_to(a[None, :, :], (L // T, T, 16)).reshape((L, 16))
                out = tl.where((tl.arange(0, L) // T == tile)[:, None], wide, out)
        return out

    @triton.jit
    def _feedback(z, Read, Emb, temp, V: tl.constexpr, C: tl.constexpr):
        # Eight BF16 rows, after K/V die; no second readout projection.
        T: tl.constexpr = z.shape[0]
        BV: tl.constexpr = max(C, triton.next_power_of_2(V))
        plane = _bf(tl.full((T, BV), 0., tl.float32))
        voc = tl.arange(0, C)
        vd = voc[:, None] * 64 + tl.arange(0, 64)[None, :]
        top = tl.full((T,), -float('inf'), tl.float32)
        den = tl.full((T,), 0., tl.float32)
        for j in range(tl.cdiv(V, C)):
            valid = j * C + voc < V
            w = _bf(tl.load(Read + j * C * 64 + vd, valid[:, None], other=0.))
            logits = _bf(tl.dot(z, tl.trans(w)))
            wide = tl.broadcast_to(logits[:, None, :], (T, BV // C, C)).reshape((T, BV))
            plane = tl.where((tl.arange(0, BV) // C == j)[None, :], wide, plane)
            s = tl.where(valid[None, :], logits.to(tl.float32) / temp, -float('inf'))
            new = tl.maximum(top, tl.max(s, 1))
            den = den * tl.exp(top - new) + tl.sum(tl.exp(s - new[:, None]), 1)
            top = new
        log_den = tl.log(den)
        acc = tl.full((T, 64), 0., tl.float32)
        for j in range(tl.cdiv(V, C)):
            valid = j * C + voc < V
            cols = j * C + voc[None, :] + tl.full((T, C), 0, tl.int32)
            sj = tl.gather(plane, cols, 1).to(tl.float32) / temp
            s = tl.where(valid[None, :], sj, -float('inf'))
            p = _bf(tl.exp((s - top[:, None]) - log_den[:, None]))
            e = _bf(tl.load(Emb + j * C * 64 + vd, valid[:, None], other=0.))
            acc = tl.dot(p, e, acc)
        return _bf(acc).to(tl.float32)

    @triton.jit
    def _pack(w, INT8: tl.constexpr):
        if INT8:  # speculative, opt-in diagnostic only; scales per OUTPUT channel
            peak = tl.max(tl.abs(w), 1)
            scale = tl.where(peak == 0., 1., peak / 127.)
            u = w / scale[:, None]
            rounded = tl.where(u >= 0., tl.floor(u + .5), tl.ceil(u - .5))
            return tl.clamp(rounded, -127., 127.).to(tl.int8), scale
        else:
            return _bf(w), 1.

    @triton.jit
    def _matrix(ptr, dd, KEEP: tl.constexpr, INT8: tl.constexpr):
        if KEEP:
            return _pack(tl.load(ptr + dd), INT8)
        else:
            return ptr, 1.

    @triton.jit
    def _slice(matrix, g, KEEP: tl.constexpr, INT8: tl.constexpr):
        cols = g * 16 + tl.arange(0, 16)
        w, scale = matrix
        if KEEP:
            block = _rows(w, cols)
            if INT8:
                scale = tl.gather(scale, cols, 0)
        else:
            offsets = cols[:, None] * 64 + tl.arange(0, 64)[None, :]
            block, scale = _pack(tl.load(w + offsets, volatile=True), INT8)
        if INT8:
            block = _bf(block.to(tl.float32) * scale[:, None])
        return tl.trans(block)

    @triton.jit
    def _linear(z, matrix, bias, BIAS: tl.constexpr, KEEP: tl.constexpr, SLICED: tl.constexpr, INT8: tl.constexpr):
        if KEEP and not SLICED and not INT8:
            w, _ = matrix
            a = tl.dot(z, tl.trans(w))
            if BIAS:
                a += bias[None, :]
            return _bf(a).to(tl.float32)
        else:
            # Keep compact rows instead of three replicated whole MMA operands.
            out = _bf(tl.full((z.shape[0], 64), 0., tl.float32))
            for g in range(4):
                a = tl.dot(z, _slice(matrix, g, KEEP, INT8))
                if BIAS:
                    a += tl.gather(bias, g * 16 + tl.arange(0, 16), 0)[None, :]
                out = _put_cols(out, _bf(a), g)
            return out.to(tl.float32)

    @triton.jit(do_not_specialize=['K'])
    def _prefix_kernel(X, H, Write, Keys, Pos, Temp, Cos, Sin, AW, AB, QW, KVW, OW,
                       MW, MB, W1, B1, W2, B2, Emb, Gain, Bias, Read, X1, H1, K,
                       N: tl.constexpr, L: tl.constexpr, V: tl.constexpr, C: tl.constexpr,
                       HAS_POS: tl.constexpr, HOIST: tl.constexpr, T: tl.constexpr,
                       SLICED: tl.constexpr, INT8: tl.constexpr):
        b = tl.program_id(0)
        row, d = tl.arange(0, L), tl.arange(0, 64)
        inside = row < N  # round up only the on-chip tile, never the global row stride
        at = (b * N + row[:, None]) * 64 + d[None, :]
        x = tl.load(X + at, inside[:, None], other=0.)
        write = tl.load(Write + b * N + row, inside, other=False)
        keys = tl.load(Keys + b * N + row, inside, other=False)  # includes dense_loss's all-PAD guard
        temp = tl.load(Temp)
        angle = row[:, None] * 8 + tl.arange(0, 8)[None, :]
        cos = _bf(tl.load(Cos + angle, inside[:, None], other=1.))
        sin = _bf(tl.load(Sin + angle, inside[:, None], other=0.))

        dd = d[:, None] * 64 + d[None, :]
        qs = _matrix(QW, dd, HOIST == 6, INT8)
        ks = _matrix(KVW, dd, HOIST == 6, INT8)
        vs = _matrix(KVW + 4096, dd, HOIST == 6, INT8)
        ow = _matrix(OW, dd, HOIST >= 3, INT8)
        w1 = _matrix(W1, dd, HOIST >= 3, INT8)
        w2 = _matrix(W2, dd, HOIST >= 3, INT8)

        for i in range(K):
            ctx = _norm(x, AW, AB)
            ans = _bf(tl.full((L, 64), 0., tl.float32))
            for head in range(4):
                qw = _slice(qs, head, HOIST == 6, INT8)
                kw = _slice(ks, head, HOIST == 6, INT8)
                vw = _slice(vs, head, HOIST == 6, INT8)
                a = _attention(ctx, qw, kw, vw, cos, sin, keys, write, L, T)
                ans = _put_cols(ans, a, head)

            # Only BF16 attention crosses phases. KV/layout space is reusable;
            # updating a disjoint query tile now cannot change any attention.
            for tile in range(L // T):
                r = tile * T + tl.arange(0, T)
                qa = (b * N + r[:, None]) * 64 + d[None, :]
                ok = (r < N)[:, None]
                live = tl.gather(write, r, 0)
                proposal = tl.full((T, 64), 0., tl.float32)
                if tl.sum(live.to(tl.int32), 0) > 0:
                    # Two half-width exchanges; do NOT round the residual to fit.
                    even, odd = tl.split(x.reshape((L, 32, 2)))
                    xq = tl.join(_rows(even, r), _rows(odd, r)).reshape((T, 64))
                    y = xq + _linear(_rows(ans, r), ow, 0., False, HOIST >= 3, SLICED, INT8)
                    b1 = _bf(tl.load(B1 + d, volatile=True)).to(tl.float32)
                    z = _linear(_norm(y, MW, MB), w1, b1, True, HOIST >= 3, SLICED, INT8)
                    z = _bf(0.5 * z * (1. + tl.erf(z * 0.7071067811865476)))
                    b2 = _bf(tl.load(B2 + d, volatile=True)).to(tl.float32)
                    proposal = y + _linear(z, w2, b2, True, HOIST >= 3, SLICED, INT8)
                    soft = _feedback(_norm(proposal, Gain, Bias), Read, Emb, temp, V, C)
                    if HAS_POS:
                        soft += tl.load(Pos + qa, ok, other=0.)
                    wide = tl.broadcast_to(soft[None, :, :], (L // T, T, 64)).reshape((L, 64))
                    x = tl.where((write & (row // T == tile))[:, None], wide, x)
                if i + 1 == K:
                    old_h = tl.load(H + qa, ok, other=0.)
                    tl.store(H1 + qa, tl.where(live[:, None], proposal, old_h), ok)
        tl.store(X1 + at, x, inside[:, None])


@torch.no_grad()
def try_prefix(run, passes, x, h, write, key_mask, pos, temp, weights, *, experimental_int8=False):
    """Return (first remaining level, x, h); 0 reuses the unmodified pass loop.

    experimental_int8 is a diagnostic only, never selected by the trainer or fit planner.
    """
    fallback = (0, x, h)
    device = x.device
    if triton is None or not run.amp or not run.rope_on or run.has_extra or run.attn_kernel != 'default':
        return fallback
    if device.type == 'cpu':
        if not _INTERPRETING:
            return fallback
    elif device.type == 'xpu':
        if not {'intel', 'xpu'}.intersection(triton.backends.backends):
            return fallback
    elif device.type == 'cuda':  # includes ROCm
        backend = 'amd' if torch.version.hip else 'nvidia'
        if backend not in triton.backends.backends:
            return fallback
        if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
            return fallback
    else:
        return fallback
    c = run.model.config
    batch, length, width = x.shape
    if (passes < 1 or batch == 0 or not 1 <= length <= 128 or width != 64 or c.heads != 4
            or c.mlp_mult != 1 or not 1 <= c.vocab_size <= 512):
        if length > 128 and length not in _WARNED:  # recorded 'on' but this bucket runs the pass loop
            _WARNED.add(length)
            warnings.warn(f'--onchip-prefix: bucket length {length} > 128 uses the pass loop')
        return fallback
    if (any(t.dtype != torch.float32 or not t.is_contiguous() for t in (x, h, pos, temp, *weights))
            or any(t.dtype != torch.bool or not t.is_contiguous() for t in (write, key_mask))):
        return fallback

    # weights is the no-grad tuple built by dense_loss, including current
    # (not cached across optimizer steps!) projections, cos/sin and ends.
    # Tied ends omit the readout in the dense ABI; give the kernel E twice.
    args = (*weights, weights[-3]) if run.tied else weights
    signature = (device, length, c.vocab_size, pos.ndim != 0, run.tied, experimental_int8)
    if signature in getattr(run, '_prefix_oversize', ()):
        return fallback
    dm = getattr(torch, device.type)
    with dm.device(device) if device.type != 'cpu' else nullcontext():
        try:
            limit = _shared_limit(device)
            rows, hoisted = _staging(length, limit, int8=experimental_int8)
            if hoisted is None:
                raise OutOfResources(_shared_bytes(rows, 0, int8=experimental_int8), limit, 'estimated shared memory')
            x1, h1 = torch.empty_like(x), torch.empty_like(h)
            # If the compiler needs more than estimated, retry with fewer hoisted matrices (Fable 11-30).
            for hoist in [n for n in (6, 3, 0) if n <= hoisted]:
                try:
                    _prefix_kernel[(batch,)](x, h, write, key_mask, pos, temp, *args, x1, h1, passes,
                        N=length, L=rows, V=c.vocab_size, C=_C, HAS_POS=pos.ndim != 0, HOIST=hoist, T=_Q,
                        SLICED=_slice_epilogue(device.type, limit), INT8=experimental_int8,
                        num_warps=8, num_stages=1, enable_fp_fusion=False)
                    break
                except OutOfResources:
                    if hoist == 0:
                        raise
        except OutOfResources as exc:
            # SLM/LDS/register-file limits differ by board. Don't retry on
            # every update; don't swallow compiler/launch/correctness errors.
            run._prefix_oversize = {*getattr(run, '_prefix_oversize', ()), signature}
            warnings.warn(f'onchip prefix {signature} exceeds device resources; using dense passes: {exc}')
            return fallback
    return passes, x1, h1
