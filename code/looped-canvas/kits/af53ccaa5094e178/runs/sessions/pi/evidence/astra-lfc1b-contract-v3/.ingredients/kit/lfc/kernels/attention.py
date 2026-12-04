"""Window-shaped attention for --fused-attention on: an example's writable rows against all its keys.

PyTorch's kernel works in 64 x 64 tiles of queries x keys whatever the row count. Here one program takes
one (example, head): its keys and values once, then its query rows a tile at a time. The keys come in two
parts under one softmax: the slots no pass writes, stored once per update (dense.update_inputs), and the
window rows' own, fresh each pass. Only the inputs are saved; backward remakes the probabilities.
"""
import torch
import torch.nn.functional as F

from .feedback import _ACCELS, _INTERPRET

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only PyTorch distributions need not ship Triton
    triton = None

MAX_KEYS = 128  # one key tile; round 4's and R1's longest canvas is 118
MAX_ROWS = 32   # on a card: one query tile; round 4's and R1's widest window is 32


def _reference(q, k, v, keep):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=keep[:, None, None, :], is_causal=False,
    ).transpose(1, 2)


if triton is not None:
    from .feedback import _dot

    @triton.jit
    def _attn_tile(A, base, row, n, head, ch, H: tl.constexpr, HD: tl.constexpr):
        # One head's [rows, channels] of a contiguous [.., rows, H, HD] tensor; zero outside it.
        return tl.load(A + ((base + row[:, None]) * H + head) * HD + ch[None, :],
                       (row[:, None] < n) & (ch[None, :] < HD), other=0)

    @triton.jit
    def _split_probs(q, kb, keepb, kw, live, HD: tl.constexpr):
        # One softmax over two key sets: the never-written slots, then the window's own rows.
        sb = tl.where(keepb[None, :], _dot(q, tl.trans(kb)) * (HD ** -0.5), -float('inf'))
        sw = tl.where(live[None, :], _dot(q, tl.trans(kw)) * (HD ** -0.5), -float('inf'))
        top = tl.maximum(tl.max(sb, 1), tl.max(sw, 1))[:, None]
        eb = tl.exp(sb - top)
        ew = tl.exp(sw - top)
        total = (tl.sum(eb, 1) + tl.sum(ew, 1))[:, None]
        return eb / total, ew / total

    @triton.jit
    def _split_fwd(Q, KB, VB, KeepB, KW, VW, Live, Out, W: tl.constexpr, L: tl.constexpr, H: tl.constexpr,
                   HD: tl.constexpr, TW: tl.constexpr, LP: tl.constexpr, HP: tl.constexpr, WP: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // H
        head = pid % H
        key = tl.arange(0, LP)
        col = tl.arange(0, WP)
        ch = tl.arange(0, HP)
        keepb = tl.load(KeepB + b * L + key, key < L, other=0) != 0
        live = tl.load(Live + b * W + col, col < W, other=0) != 0
        kb = _attn_tile(KB, b * L, key, L, head, ch, H, HD)
        vb = _attn_tile(VB, b * L, key, L, head, ch, H, HD)
        kw = _attn_tile(KW, b * W, col, W, head, ch, H, HD)
        vw = _attn_tile(VW, b * W, col, W, head, ch, H, HD)
        for t in range(tl.cdiv(W, TW)):
            row = t * TW + tl.arange(0, TW)
            q = _attn_tile(Q, b * W, row, W, head, ch, H, HD)
            pb, pw = _split_probs(q, kb, keepb, kw, live, HD)
            out = _dot(pw.to(q.dtype), vw, _dot(pb.to(q.dtype), vb))
            tl.store(Out + ((b * W + row[:, None]) * H + head) * HD + ch[None, :], out.to(q.dtype),
                     (row[:, None] < W) & (ch[None, :] < HD))

    @triton.jit
    def _split_bwd(Q, KB, VB, KeepB, KW, VW, Live, DO, DQ, DKB, DVB, DKW, DVW, W: tl.constexpr, L: tl.constexpr,
                   H: tl.constexpr, HD: tl.constexpr, TW: tl.constexpr, LP: tl.constexpr, HP: tl.constexpr,
                   WP: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // H
        head = pid % H
        key = tl.arange(0, LP)
        col = tl.arange(0, WP)
        ch = tl.arange(0, HP)
        keepb = tl.load(KeepB + b * L + key, key < L, other=0) != 0
        live = tl.load(Live + b * W + col, col < W, other=0) != 0
        kb = _attn_tile(KB, b * L, key, L, head, ch, H, HD)
        vb = _attn_tile(VB, b * L, key, L, head, ch, H, HD)
        kw = _attn_tile(KW, b * W, col, W, head, ch, H, HD)
        vw = _attn_tile(VW, b * W, col, W, head, ch, H, HD)
        dkb = tl.zeros((LP, HP), tl.float32)
        dvb = tl.zeros((LP, HP), tl.float32)
        dkw = tl.zeros((WP, HP), tl.float32)
        dvw = tl.zeros((WP, HP), tl.float32)
        for t in range(tl.cdiv(W, TW)):
            row = t * TW + tl.arange(0, TW)
            q = _attn_tile(Q, b * W, row, W, head, ch, H, HD)
            do = _attn_tile(DO, b * W, row, W, head, ch, H, HD)
            pb, pw = _split_probs(q, kb, keepb, kw, live, HD)
            dpb = _dot(do, tl.trans(vb))
            dpw = _dot(do, tl.trans(vw))
            mean = (tl.sum(pb * dpb, 1) + tl.sum(pw * dpw, 1))[:, None]
            dsb = (pb * (dpb - mean) * (HD ** -0.5)).to(q.dtype)
            dsw = (pw * (dpw - mean) * (HD ** -0.5)).to(q.dtype)
            tl.store(DQ + ((b * W + row[:, None]) * H + head) * HD + ch[None, :],
                     _dot(dsw, kw, _dot(dsb, kb)).to(q.dtype), (row[:, None] < W) & (ch[None, :] < HD))
            dkb = _dot(tl.trans(dsb), q, dkb)
            dvb = _dot(tl.trans(pb.to(q.dtype)), do, dvb)
            dkw = _dot(tl.trans(dsw), q, dkw)
            dvw = _dot(tl.trans(pw.to(q.dtype)), do, dvw)
        at = ((b * L + key[:, None]) * H + head) * HD + ch[None, :]
        mask = (key[:, None] < L) & (ch[None, :] < HD)
        tl.store(DKB + at, dkb.to(kb.dtype), mask)
        tl.store(DVB + at, dvb.to(kb.dtype), mask)
        at = ((b * W + col[:, None]) * H + head) * HD + ch[None, :]
        mask = (col[:, None] < W) & (ch[None, :] < HD)
        tl.store(DKW + at, dkw.to(kb.dtype), mask)
        tl.store(DVW + at, dvw.to(kb.dtype), mask)


def _tiles(w, length, h, hd):
    """The kernels' constexprs: W, L, H, HD, then the padded tiles of the query rows, the stored keys, the
    channels and the window's own keys (every dot side >= 16)."""
    return (w, length, h, hd, 16 if w <= 16 else 32, max(16, triton.next_power_of_2(length)),
            max(16, triton.next_power_of_2(hd)), max(16, triton.next_power_of_2(w)))


# Warps per program, from the RTX 5060 Ti (12-01, fable-lfc-cuda-attn-v1 Results 3 and 5). 2 are the fastest per
# call for 16- and 32-channel heads (bench_attention). For 64-channel heads 4 are faster per call (26-44 against
# 29-66 us) but level per update (B64 D256: 2.78 against 2.86 ms), so one constant serves every width.
WARPS = 2

# _check's operand shapes as (window rows, keys): each padded tile of R1's and round 4's windows and _check's
# own step.
_CHECK_SHAPES = ((8, 23), (10, 35), (15, 118), (19, 19), (32, 40), (24, 94))


def supported(device, length, dtype=torch.bfloat16, rows=1):
    """Whether the kernels run for this device type, key count, dtype and window width (else split_attention()
    is the reference).

    A card runs them in bf16 on windows of up to MAX_ROWS rows. One program then needs at most 39 KB of shared
    memory (64-channel heads, 128 keys); the smallest card here has 64. A 40-row window needs 90 KB. fp32 needs
    119 KB where an RTX 5060 Ti has 99: its backward raised OutOfResources (Result 6).
    """
    if triton is None or length > MAX_KEYS:
        return False
    if device == 'cpu':
        return _INTERPRET and dtype in (torch.float32, torch.bfloat16)
    return device in _ACCELS and dtype == torch.bfloat16 and rows <= MAX_ROWS


def _split_reference(q, kb, vb, keepb, kw, vw, live):
    return _reference(q, torch.cat((kb, kw), 1), torch.cat((vb, vw), 1), torch.cat((keepb, live), 1))


class _SplitAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kb, vb, keepb, kw, vw, live):
        ctx.save_for_backward(q, kb, vb, keepb, kw, vw, live)
        b, w, h, hd = q.shape
        out = torch.empty_like(q)
        _split_fwd[(b * h,)](q, kb, vb, keepb, kw, vw, live, out, *_tiles(w, kb.size(1), h, hd),
                             num_warps=WARPS, num_stages=1)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, kb, vb, keepb, kw, vw, live = ctx.saved_tensors
        b, w, h, hd = q.shape
        dq, dkb, dvb, dkw, dvw = (torch.empty_like(t) for t in (q, kb, vb, kw, vw))
        _split_bwd[(b * h,)](q, kb, vb, keepb, kw, vw, live, grad.contiguous(), dq, dkb, dvb, dkw, dvw,
                             *_tiles(w, kb.size(1), h, hd), num_warps=WARPS, num_stages=1)
        return dq, dkb, dvb, None, dkw, dvw, None


def split_attention(q, kb, vb, keepb, kw, vw, live):
    """Attention of q [B, W, H, d] over keys in two parts: kb, vb [B, L, H, d] where keepb [B, L], and the
    query rows' own kw, vw [B, W, H, d] where live [B, W]. One softmax over both; a key's place does not matter.

    Returns [B, W, H, d] in q's dtype: F.scaled_dot_product_attention's math without its head-first layout.
    """
    tensors = (q, kb, vb, kw, vw)
    if (not supported(q.device.type, kb.size(1), q.dtype, q.size(1)) or not q.numel()
            or any(t.dtype != q.dtype for t in tensors)):
        return _split_reference(q, kb, vb, keepb, kw, vw, live)
    return _SplitAttention.apply(q.contiguous(), kb.contiguous(), vb.contiguous(), keepb.contiguous(),
                                 kw.contiguous(), vw.contiguous(), live.contiguous())


def _check(dev, mode, windows=()):
    """One-batch qualification of the kernel pair on a card; NOT the fixtures or the three-seed training fit.

    Reports 1 = at the repo's bf16 rule (rtol 1.6e-2, atol 1.6e-2 x RMS of the reference): the pair against
    exact fp32 attention on the same operands, and the bf16 window step with it against PyTorch's.
    The pair's number is the worst of some 100,000 elements: rounding alone reaches about 1.2 (PyTorch's own
    bf16 attention does on three of these operand sets), wrong code hundreds. So a shape fails above 2.
    The step runs a 19-slot canvas, all of it window; windows adds steps for (execution length, window rows)
    pairs, e.g. a recipe's: a compiled pass builds its own kernel binaries, one per pair.
    The report's failed list names what missed its bound; a step that raised carries its error.
    """
    from contextlib import nullcontext
    from copy import deepcopy
    import tempfile
    from ..clock import Supervision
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
    bf = torch.bfloat16

    def rule(actual, expected):
        actual, expected = actual.float().cpu(), expected.float().cpu()
        return float(((actual - expected).abs() / (1.6e-2 * (expected.abs() + expected.square().mean().sqrt()))).max())

    report = dict(backend=dev, mode=mode, triton=triton.__version__ if triton else None, interpreter=_INTERPRET,
                  op_bf16_rule={}, op_fp32_max_error={}, step={}, failed=[])
    for b, h, hd, w, length in ((3, 4, hd, *shape) for hd in (16, 32, 64) for shape in _CHECK_SHAPES):
        # Exact in bf16, so that the bf16 run differs from the fp32 reference (on the CPU) by the pair's rounding alone.
        q, k, v, g, kw, vw = (torch.randn(b, n, h, hd).to(bf).float() for n in (w, length, length, w, w, w))
        keep, live = torch.rand(b, length) > .3, torch.rand(b, w) > .3
        keep[:, 0] = True
        name = f'{w}x{length}x{h}x{hd}'
        leaves = [t.clone().requires_grad_() for t in (q, k, v, kw, vw)]

        def call(fn, t, to):
            return fn(t[0], t[1], t[2], keep.to(to), t[3], t[4], live.to(to))

        ref = call(_split_reference, leaves, 'cpu')
        expected = (ref, *torch.autograd.grad(ref, leaves, g))

        def pair(dtype):
            args = [t.detach().to(device, dtype).requires_grad_() for t in leaves]
            out = call(split_attention, args, device)
            assert out.dtype == dtype and 'Attention' in type(out.grad_fn).__name__, out.grad_fn
            return zip((out, *torch.autograd.grad(out, args, g.to(device, dtype))), expected)

        exact = 0.  # a card runs the pair in bf16 only (supported()); the interpreter also in fp32
        if supported(device.type, length, torch.float32, w):
            exact = report['op_fp32_max_error'][name] = max(float((x.detach().cpu() - y).abs().max())
                                                            for x, y in pair(torch.float32))
        worst = report['op_bf16_rule'][name] = round(max(rule(x, y) for x, y in pair(bf)), 3)
        if not (exact <= 1e-4 and worst <= 2):
            report['failed'].append(f'op {name}')

    def batch(length, window):
        tok = torch.randint(2, 466, (3, length))
        kind = torch.randint(4, tok.shape, dtype=torch.int8)
        if window < length:  # writable slots per row: the window full, then two and four short of it
            order = torch.rand(tok.shape).argsort(1)
            kind = torch.where(order < window - 2 * torch.arange(3)[:, None], kind | 2, kind & 1)
        # Round 4's [B, L, C] candidates: one draw, repeated over C. The loss takes each example's best candidate
        # (clock.pass_ce); random ones tie within rounding, and then the choice changes the gradient, not the loss.
        labels = torch.randint(466, (*tok.shape, 3))[..., :1].expand(-1, -1, 3)
        return tok, kind, labels.masked_fill((kind < 2)[..., None], -100)

    def run(cpu, where, fast, amp, cache, tok, kind, labels, window, **flags):
        m = deepcopy(cpu).to(where)
        target = Supervision(labels.to(where), torch.ones(tok.shape, dtype=torch.long, device=where))
        with nullcontext() if amp else fp32_reference(m):
            # As round 4 runs it: graphs come with the graph tape, and the loss sits inside it like an update's.
            step = DenseTrainStep(m, fast, seed=3, lr=1e-3, consistency_weight=.1, cache_dir=cache, amp=amp,
                                  bptt_last=2, write_window={tok.size(1): window},
                                  graph_tape='on' if fast == 'graphs' else 'off', **flags)
            with step.tape or nullcontext():
                loss, ce, cons = step.dense_loss(tok.to(where), kind.to(where), target, 4, torch.tensor(1.35, device=where))
                loss.backward()
        return [torch.stack((loss, ce, cons)).detach().cpu(), *(p.grad.detach().cpu() for p in m.parameters())]

    def against(got, ref):
        flat, want = (torch.cat([t.flatten() for t in ts[1:]]) for ts in (got, ref))
        assert all(torch.isfinite(t).all() for t in got)
        errors = [float((x - y).norm() / y.norm()) for x, y in zip(got[1:], ref[1:])]  # in report['parameters'] order
        return dict(loss_relative_error=float((got[0][0] - ref[0][0]).abs() / ref[0][0].abs()),
                    gradient_cosine=float(F.cosine_similarity(flat, want, dim=0)),
                    worst_tensor_relative_error=max(errors), tensor_relative_errors=[round(e, 4) for e in errors])

    for length, window in ((19, 19), *windows):
        data = (*batch(length, window), window)
        for width in (64, 128, 256):
            torch._dynamo.reset()  # every step compiles its own passes; together they exceed Dynamo's recompile limit
            cpu = LFC(Config('language', 466, 'fixture', 0, 1, width, 4, 4, 1, 1))
            report['parameters'] = [n for n, _ in cpu.named_parameters()]
            name = f'D{width}' if (length, window) == (19, 19) else f'D{width} L{length} W{window}'
            row = report['step'][name] = {}
            with tempfile.TemporaryDirectory() as cache:
                try:  # a step that does not compile must not hide the others
                    ref = run(cpu, 'cpu', 'off', False, cache, *data)
                    plain = run(cpu, device, 'off', True, cache, *data)
                    row['pytorch'] = dict(bf16_vs_cpu_fp32=against(plain, ref))
                    got = run(cpu, device, mode, True, cache, *data, fused_attention='on')
                    near = against(got, ref)
                    row['on'] = dict(bf16_vs_cpu_fp32=near,
                                     vs_pytorch_bf16_rule=round(max(rule(x, y) for x, y in zip(got, plain)), 3))
                    ok = near['loss_relative_error'] <= .01 and near['gradient_cosine'] >= .99
                except Exception as e:
                    row['error'], ok = f'{type(e).__name__}: {e}'[:600], False
                if not ok:
                    report['failed'].append(f'step {name}')
    return report


if __name__ == '__main__':
    import argparse
    import json
    p = argparse.ArgumentParser(description=_check.__doc__)
    p.add_argument('--device', choices=('cpu', 'cuda', 'xpu', 'rocm'), default='cpu')
    p.add_argument('--fast', choices=('off', 'compile', 'graphs'), default='off')
    p.add_argument('--windows', default='', help='more steps, as length:rows,... (e.g. 94:24,118:15)')
    a = p.parse_args()
    report = _check(a.device, a.fast, [tuple(map(int, w.split(':'))) for w in a.windows.split(',') if w])
    print(json.dumps(report))
    raise SystemExit(bool(report['failed']))
