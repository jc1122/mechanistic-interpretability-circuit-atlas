"""Dense batched fast path for a single looped block (bank_size == 1).

Avoids per-pass route packing, context gather and page tiling when one shared
block serves every writable slot. Supports eager, torch.compile and CUDA/ROCm/XPU
graphs with static shapes per length bucket and no host syncs inside the loop.
"""
from contextlib import nullcontext
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .buckets import resolve_buckets
from .clock import Supervision, combine_stats, pass_ce
from .fast import (DEFAULT_MUON_LR, DEFAULT_WEIGHT_DECAY, REMAT_MODES, OptimizerStep,
                   _compile_state, _detach_args, _ensure_bucket_compile_limit, _graph_tape, _isolated, _run_graphed,
                   _normalize_matmul_precision, _replay_nograd, attn_kernel_context, check_attn_kernel, configure)
from .model import rotary_table, rotate, target_at
from .routing import upload


def check_supported(model):
    c = model.config
    if not c.loop_bank or c.bank_size != 1 or len(model.blocks) != 1 or model.lights:
        raise ValueError('--dense-loop on requires a bank-1 looped block (stage-1 language or v8 specialist)')


def _block_weights(block):
    weights = (
        block.attn_norm.weight, block.attn_norm.bias,
        block.q.weight, block.kv.weight, block.out.weight,
        block.mlp_norm.weight, block.mlp_norm.bias,
        block.mlp[0].weight, block.mlp[0].bias,
        block.mlp[2].weight, block.mlp[2].bias,
    )
    if hasattr(block, 'extra'):
        weights += (block.extra[0].weight, block.extra[0].bias, block.extra[2].weight)
    return weights


def dense_pass(x, h, write, key_mask, valid, target, pos, temp, *rest,
               heads, rope_on, tied, has_extra, fused=None):
    """One looped block application plus soft-token feedback and pass losses."""
    idx = 0
    if rope_on:
        cos, sin = rest[idx], rest[idx + 1]
        idx += 2
    aw, ab, qw, kvw, ow, mw, mb, w1, b1, w2, b2 = rest[idx:idx + 11]
    idx += 11
    if has_extra:
        ew1, eb1, ew2 = rest[idx:idx + 3]
        idx += 3
    emb, gain, bias = rest[idx:idx + 3]
    readout = emb if tied else rest[idx + 3]

    b, length, width = x.shape
    head_dim = width // heads
    ctx = F.layer_norm(x, (width,), aw, ab)
    q = F.linear(ctx, qw).view(b, length, heads, head_dim)
    k, v = F.linear(ctx, kvw).view(b, length, 2, heads, head_dim).unbind(2)
    if rope_on:
        # Keep q/k in SDPA's working dtype (no-op in fp32; avoids bf16/fp32 mismatch under AMP).
        cos_q, sin_q = cos.to(q.dtype), sin.to(q.dtype)
        q = rotate(q, cos_q, sin_q)
        k = rotate(k, cos_q, sin_q)
    a = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=key_mask[:, None, None, :], is_causal=False,
    )
    y = x + F.linear(a.transpose(1, 2).reshape(b, length, width), ow)
    z = F.layer_norm(y, (width,), mw, mb)
    mlp_out = F.linear(F.gelu(F.linear(z, w1, b1)), w2, b2)
    if has_extra:
        mlp_out = mlp_out + F.linear(F.gelu(F.linear(z, ew1, eb1)), ew2)
    proposal = y + mlp_out

    h = torch.where(write, proposal, h)
    if fused is not None:
        soft, stats = fused(h, readout, emb, gain, bias, temp, target, valid)
        return torch.where(write, soft + pos, x), h, stats
    logits = F.linear(F.layer_norm(h, (width,), gain, bias), readout)
    lp = (logits.float() / temp).log_softmax(-1)
    soft = lp.exp().to(x.dtype) @ emb
    ce = pass_ce(lp, target)
    cons = ((h - soft).square().sum(-1) * valid).sum() / valid.sum().clamp_min(1)
    return torch.where(write, soft + pos, x), h, combine_stats(ce, cons)


def window_pass(x, idx, live, rank, write, key_mask, target, pos, temp, *rest,
                heads, rope_on, tied, has_extra, fused=None):
    """dense_pass for the writable slots only (--write-window on).

    A pass changes no other slot, so only they need a query, an MLP and a readout; keys and values
    still cover every slot. idx[b] lists row b's writable slots (live marks the real entries) and
    rank maps a slot back to its window column. Stats are [mean CE, mean consistency of the window].
    """
    at = 0
    if rope_on:
        cos, sin = rest[0], rest[1]
        at = 2
    aw, ab, qw, kvw, ow, mw, mb, w1, b1, w2, b2 = rest[at:at + 11]
    at += 11
    if has_extra:
        ew1, eb1, ew2 = rest[at:at + 3]
        at += 3
    emb, gain, bias = rest[at:at + 3]
    readout = emb if tied else rest[at + 3]

    b, length, width = x.shape
    window, head_dim = idx.size(1), width // heads
    xw = x.gather(1, idx.unsqueeze(-1).expand(b, window, width))
    q = F.linear(F.layer_norm(xw, (width,), aw, ab), qw).view(b, window, heads, head_dim)
    k, v = F.linear(F.layer_norm(x, (width,), aw, ab), kvw).view(b, length, 2, heads, head_dim).unbind(2)
    if rope_on:
        cos_q, sin_q = cos.to(q.dtype), sin.to(q.dtype)
        q = rotate(q, cos_q[idx], sin_q[idx])
        k = rotate(k, cos_q, sin_q)
    a = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=key_mask[:, None, None, :], is_causal=False,
    )
    y = xw + F.linear(a.transpose(1, 2).reshape(b, window, width), ow)
    z = F.layer_norm(y, (width,), mw, mb)
    mlp_out = F.linear(F.gelu(F.linear(z, w1, b1)), w2, b2)
    if has_extra:
        mlp_out = mlp_out + F.linear(F.gelu(F.linear(z, ew1, eb1)), ew2)
    h = y + mlp_out

    if target is not None:
        at, keep = (idx[..., None].expand(-1, -1, target.size(-1)), live[..., None]) if target.ndim == 3 else (idx, live)
        target = target.gather(1, at).masked_fill(~keep, -100)
    if fused is not None:
        soft, stats = fused(h, readout, emb, gain, bias, temp, target, live)
    else:
        logits = F.linear(F.layer_norm(h, (width,), gain, bias), readout)
        lp = (logits.float() / temp).log_softmax(-1)
        soft = lp.exp().to(x.dtype) @ emb
        ce = pass_ce(lp, target)
        cons = ((h - soft).square().sum(-1) * live).sum() / live.sum().clamp_min(1)
        stats = combine_stats(ce, cons)
    soft = soft.gather(1, rank.unsqueeze(-1).expand(b, length, width))
    return torch.where(write, soft + pos, x), stats


def update_inputs(x, idx, live, keys, pos, temp, *rest, heads, rope_on):
    """What every pass of one update reads unchanged (--fused-attention on), from one evaluation.

    First the keys and values of every slot of the update's input x: the slots no pass writes keep them
    for the whole update. Then state_pass's other inputs: keys, the window rows of x, idx, live, the
    window rows of pos, temp and the window rows of the RoPE table. As the outputs of one graph they sit
    at fixed addresses, so a pass graph reads them in place instead of staging its own copies.
    """
    aw, ab, kvw = rest[-3:]
    b, length, width = x.shape
    k, v = F.linear(F.layer_norm(x, (width,), aw, ab), kvw).view(b, length, 2, heads, width // heads).unbind(2)
    at = idx.unsqueeze(-1).expand(b, idx.size(1), width)
    rope = ()
    if rope_on:
        cos, sin = rest[0], rest[1]
        k = rotate(k, cos.to(k.dtype), sin.to(k.dtype))
        rope = (cos[idx], sin[idx])
    return (k.contiguous(), v.contiguous(), keys.clone(), x.gather(1, at), idx.clone(), live.clone(),
            pos.gather(1, at) if pos.ndim else pos.clone(), temp.clone(), *rope)


def state_pass(kb, vb, keys, xw, idx, live, target, pos, temp, *rest,
               heads, rope_on, tied, has_extra, attend, fused=None):
    """window_pass with the window rows as the loop state (--fused-attention on).

    xw [B, W, D] holds the writable slots idx of each row; pos and the RoPE table are already gathered
    to them. The rows attend to update_inputs' kb, vb where keys (the valid slots no pass writes) and to
    their own live rows, in one softmax: attend is kernels.attention.split_attention. Without a target
    (a no-grad prefix pass, whose losses nothing reads) the stats are None.
    """
    at = 0
    if rope_on:
        cos, sin = rest[0], rest[1]
        at = 2
    aw, ab, qw, kvw, ow, mw, mb, w1, b1, w2, b2 = rest[at:at + 11]
    at += 11
    if has_extra:
        ew1, eb1, ew2 = rest[at:at + 3]
        at += 3
    emb, gain, bias = rest[at:at + 3]
    readout = emb if tied else rest[at + 3]

    b, window, width = xw.shape
    head_dim = width // heads
    ctx = F.layer_norm(xw, (width,), aw, ab)
    q = F.linear(ctx, qw).view(b, window, heads, head_dim)
    k, v = F.linear(ctx, kvw).view(b, window, 2, heads, head_dim).unbind(2)
    if rope_on:
        cos_q, sin_q = cos.to(q.dtype), sin.to(q.dtype)
        q = rotate(q, cos_q, sin_q)
        k = rotate(k, cos_q, sin_q)
    a = attend(q, kb, vb, keys, k, v, live)
    y = xw + F.linear(a.reshape(b, window, width), ow)
    z = F.layer_norm(y, (width,), mw, mb)
    mlp_out = F.linear(F.gelu(F.linear(z, w1, b1)), w2, b2)
    if has_extra:
        mlp_out = mlp_out + F.linear(F.gelu(F.linear(z, ew1, eb1)), ew2)
    h = y + mlp_out

    if target is not None:
        at, keep = (idx[..., None].expand(-1, -1, target.size(-1)), live[..., None]) if target.ndim == 3 else (idx, live)
        target = target.gather(1, at).masked_fill(~keep, -100)
    if fused is not None:
        soft, stats = fused(h, readout, emb, gain, bias, temp, target, live)
    else:
        logits = F.linear(F.layer_norm(h, (width,), gain, bias), readout)
        lp = (logits.float() / temp).log_softmax(-1)
        soft = lp.exp().to(xw.dtype) @ emb
        stats = None
        if target is not None:
            ce = pass_ce(lp, target)
            cons = ((h - soft).square().sum(-1) * live).sum() / live.sum().clamp_min(1)
            stats = combine_stats(ce, cons)
    return torch.where(live.unsqueeze(-1), soft + pos, xw), stats


def fixed_consistency(x, fixed, temp, *ends, tied, fused=None):
    """Consistency summed over the slots no pass writes (--write-window on).

    They keep their input for the whole update, so one evaluation serves every pass of it.
    """
    emb, gain, bias = ends[:3]
    readout = emb if tied else ends[3]
    if fused is not None:
        ignored = torch.full(fixed.shape, -100, dtype=torch.long, device=fixed.device)
        return fused(x, readout, emb, gain, bias, temp, ignored, fixed)[1][1] * fixed.sum().clamp_min(1)
    logits = F.linear(F.layer_norm(x, (x.size(-1),), gain, bias), readout)
    soft = (logits.float() / temp).log_softmax(-1).exp().to(x.dtype) @ emb
    return ((x - soft).square().sum(-1) * fixed).sum()


class DenseKernel:
    """Compiled and optionally graphed dense pass kernel, keyed by bucket length."""
    def __init__(self, fn, dynamic_inputs, mode, device, amp, *, tape=None, shared=(), graph_nograd=False):
        """shared: the dynamic inputs another graph's outputs supply at one address for a whole update, so a
        graph reads them in place; graph_nograd: a no-grad call inside a tape update replays a graph too."""
        self.tape, self.shared, self.graph_nograd = tape, shared, graph_nograd
        _normalize_matmul_precision()
        compile_fn = torch.compile
        opts = {'triton.cudagraphs': False}
        compiled = compile_fn(fn, dynamic=False, fullgraph=True, options=opts)

        def wrap(target):
            def run(*args):
                with torch.autocast(device.type, torch.bfloat16, enabled=amp, cache_enabled=False):
                    return target(*args)
            return run

        self.fn = wrap(compiled)
        self._compile_nograd = lambda: wrap(compile_fn(_isolated(fn, 'nograd'), dynamic=False, fullgraph=True, options=opts))
        self.nograd = None
        self.eager = wrap(fn)
        self.state = _compile_state(device)
        self.dynamic_inputs, self.mode, self.device = dynamic_inputs, mode, device
        self.graphs = {}
        self.replays = 0

    def __call__(self, *xs, remat=False):
        if _compile_state(self.device) != self.state:
            if remat and torch.is_grad_enabled():
                return checkpoint(self.eager, *xs, use_reentrant=False, preserve_rng_state=False)
            return self.eager(*xs)
        if not torch.is_grad_enabled():  # truncated prefix: own compiled no-grad cache
            if self.nograd is None:
                self.nograd = self._compile_nograd()
            xs = _detach_args(xs)
            if self._replays_nograd():
                return _replay_nograd(self, xs)
            return self.nograd(*xs)
        if self.mode == 'compile':
            if remat:
                return checkpoint(self.fn, *xs, use_reentrant=False, preserve_rng_state=False)
            return self.fn(*xs)
        return _run_graphed(self, xs)

    def _replays_nograd(self):
        # Only inside a training update: its batch and lengths are the ones the graphs are keyed by.
        return self.graph_nograd and self.mode == 'graphs' and self.tape is not None and self.tape.positions is not None

    def chain(self, xs, passes, state):
        """passes no-grad calls, each output 0 fed back as input `state`; the last call's outputs.
        Where a no-grad call replays a graph, one graph holds up to fast.PREFIX_CHUNK of them."""
        xs = list(xs)
        if _compile_state(self.device) == self.state and self._replays_nograd():
            if self.nograd is None:
                self.nograd = self._compile_nograd()
            return _replay_nograd(self, _detach_args(xs), passes, state)
        for _ in range(passes):
            out = self(*xs)
            xs[state] = out[0]
        return out


class DenseTrainStep(OptimizerStep):
    """Drop-in TrainStep replacement for a bank-1 looped block."""
    def __init__(self, model, mode, *, seed, lr, consistency_weight, cache_dir, amp=None, max_len=None,
                 graph_tape='off',
                 passes_sample=None, bptt_last=None, remat='auto', buckets=None, attn_kernel='default', fused_feedback='off',
                 optim='adamw', weight_decay=DEFAULT_WEIGHT_DECAY, muon_lr=DEFAULT_MUON_LR, onchip_prefix='off',
                 write_window=None, fused_attention='off'):
        """write_window: {execution length: most writable slots}, e.g. buckets.write_windows(spec); None is off.
        fused_attention: 'on' keeps the window rows as the loop state, takes the other slots' keys once per
        update and attends in kernels.attention (needs write_window)."""
        self.onchip_prefix = onchip_prefix
        self.tape = _graph_tape(graph_tape, mode, remat)
        check_supported(model)
        self.model, self.mode = model.train(), mode
        self.device = model.ends.embed.weight.device
        self.amp = self.device.type != 'cpu' if amp is None else amp
        if remat not in REMAT_MODES:
            raise ValueError(f'--remat must be one of {REMAT_MODES}, got {remat!r}')
        self.remat = remat
        c = model.config
        check_attn_kernel(attn_kernel, self.device, heads=c.heads, head_dim=c.width // c.heads, amp=self.amp)
        self.attn_kernel = attn_kernel
        self.pass_range = passes_sample if passes_sample is not None else (1, c.depth)
        if not 1 <= self.pass_range[0] <= self.pass_range[1] <= c.depth:
            raise ValueError('--passes-sample requires 1 <= lo <= hi <= depth')
        if bptt_last is not None and bptt_last < 1:
            raise ValueError('--bptt-last must be positive')
        self.bptt_last = bptt_last
        configure(mode, self.device, cache_dir)
        self.gen = torch.Generator(device='cpu').manual_seed(seed)
        self.max_len = max_len
        self.buckets = resolve_buckets(max_len, buckets)
        self.batch_size = None
        self.weight = consistency_weight
        self.total = torch.zeros(3, device=self.device)
        self.count = 0
        self.rope_on = c.rope == 'on'
        self.tied = model.ends.readout is None
        self.has_extra = hasattr(model.blocks[0], 'extra')
        self.pass_fn = partial(dense_pass, heads=c.heads, rope_on=self.rope_on,
                               tied=self.tied, has_extra=self.has_extra)
        self.fused_feedback = fused_feedback
        if fused_feedback == 'on':
            from .kernels.feedback import feedback
            self.pass_fn = partial(self.pass_fn, fused=feedback)
        self.fused_attention = fused_attention
        if fused_attention not in ('off', 'on'):
            raise ValueError(f'--fused-attention must be off or on, got {fused_attention!r}')
        if fused_attention == 'on' and (write_window is None or attn_kernel != 'default' or onchip_prefix == 'on'):
            raise ValueError('--fused-attention requires --write-window on, the default --attn-kernel '
                             'and --onchip-prefix off')
        self.kernel = self.window_kernel = self.fixed_kernel = self.keys_kernel = None
        self.window = None
        if write_window is not None:
            self.window = {int(length): int(slots) for length, slots in write_window.items()}
            if any(not 1 <= slots <= length for length, slots in self.window.items()):
                raise ValueError('--write-window needs 1 <= writable slots <= length for every execution length')
            # Same keywords as pass_fn, including the fused feedback.
            self.window_fn = partial(window_pass, **self.pass_fn.keywords)
            if fused_attention == 'on':
                from .kernels.attention import split_attention
                self.window_fn = partial(state_pass, **self.pass_fn.keywords, attend=split_attention)
                self.keys_fn = partial(update_inputs, heads=c.heads, rope_on=self.rope_on)
            self.fixed_fn = partial(fixed_consistency, tied=self.tied, fused=self.pass_fn.keywords.get('fused'))
            self.overflow = torch.zeros((), dtype=torch.bool, device=self.device)
        self._check_kernel_flags(c)
        if mode != 'off':
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError('fast training requires fp32 checkpoint masters')
            _ensure_bucket_compile_limit(self.buckets)
            # Dynamic inputs: x, h, write, key_mask, valid, target, pos, temp[, cos, sin]
            with attn_kernel_context(self.attn_kernel):
                self.kernel = DenseKernel(self.pass_fn, 10 if self.rope_on else 8, mode, self.device, self.amp, tape=self.tape)
                if self.window is not None:
                    # Dynamic inputs: x, idx, live, rank, write, key_mask, target, pos, temp[, cos, sin]
                    dynamic, state = 11 if self.rope_on else 9, {}
                    if fused_attention == 'on':
                        # Dynamic inputs: kb, vb, keys, xw, idx, live, target, pos, temp[, cos, sin]. All but the
                        # state xw and the target are update_inputs' outputs. Its own: x, idx, live, keys, pos, temp[, cos, sin]
                        state = dict(shared=tuple(i for i in range(dynamic) if i not in (3, 6)), graph_nograd=True)
                        self.keys_kernel = DenseKernel(self.keys_fn, 8 if self.rope_on else 6, mode, self.device,
                                                       self.amp, tape=self.tape)
                    self.window_kernel = DenseKernel(self.window_fn, dynamic, mode, self.device, self.amp,
                                                     tape=self.tape, **state)
                    # Dynamic inputs: x, fixed, temp
                    self.fixed_kernel = DenseKernel(self.fixed_fn, 3, mode, self.device, self.amp, tape=self.tape)
        super().__init__(model, lr=lr, optim=optim, weight_decay=weight_decay, muon_lr=muon_lr)

    def _check_kernel_flags(self, c):
        """A kernel flag recorded as 'on' must run its kernel: refuse configurations it would silently skip
        (Fable 11-30). Per-length fallback (L > 128) is warned in try_prefix; CPU keeps the reference path."""
        dev = self.device.type
        if dev == 'cpu':  # CPU runs are tests; they exercise the fallback on purpose
            return
        if self.onchip_prefix == 'on':
            from .kernels import loop
            want = {'intel', 'xpu'} if dev == 'xpu' else {'amd' if torch.version.hip else 'nvidia'}
            ok = loop.triton is not None and dev in ('cuda', 'xpu') and bool(want & set(loop.triton.backends.backends))
            if dev == 'cuda' and ok and not torch.version.hip:
                ok = torch.cuda.get_device_capability(self.device)[0] >= 8
            if not ok or not self.amp or not self.rope_on or self.has_extra or self.attn_kernel != 'default' \
                    or c.width != 64 or c.heads != 4 or c.mlp_mult != 1 or not 1 <= c.vocab_size <= 512:
                raise ValueError('--onchip-prefix on needs Triton on cuda/xpu (sm80+), --amp on, RoPE on, '
                                 'MLP x1, default attn kernel, D64, 4 heads, vocab <= 512')
        if self.fused_feedback == 'on':
            from .kernels import feedback
            ok = dev in feedback._ACCELS
            if not ok or c.width > 64 or c.vocab_size > 512:
                raise ValueError('--fused-feedback on needs Triton on cuda/xpu, D <= 64, vocab <= 512')
        if self.fused_attention != 'off':
            from .kernels import attention
            dtype = torch.bfloat16 if self.amp else torch.float32
            if not all(attention.supported(dev, length, dtype, rows) for length, rows in self.window.items()):
                raise ValueError(f'--fused-attention needs Triton on cuda/xpu, --amp on, execution lengths <= '
                                 f'{attention.MAX_KEYS} and write windows <= {attention.MAX_ROWS} slots')

    def _ends_weights(self):
        ends = self.model.ends
        base = (ends.embed.weight, ends.norm.weight, ends.norm.bias)
        return base if self.tied else (*base, ends.readout.weight)

    def dense_loss(self, tokens, kind, target, passes, temp, *, final_only=False):
        model, ends, c = self.model, self.model.ends, self.model.config
        block = model.blocks[0]
        if c.unshuffled:
            full_len = tokens.size(1) if self.max_len is None else self.max_len
            if full_len < tokens.size(1):
                raise ValueError('route draw length cannot be smaller than the canvas')
            torch.randint(1, (tokens.size(0), full_len), device='cpu', generator=self.gen)

        valid = kind != 0
        writable = kind >= 2
        cons_mask = writable if model.writable_consistency else valid  # never change the attention key mask
        write = writable.unsqueeze(-1)
        # Guard against all-PAD synthetic rows so SDPA never produces NaN gradients.
        key_mask = valid | ~valid.any(dim=-1, keepdim=True)
        ids = tokens.masked_fill(writable, c.mask).masked_fill(~valid, c.pad)
        pos = ends.position(kind)
        x = F.embedding(ids, ends.embed.weight) + pos
        if self.mode != 'off' and torch.is_grad_enabled():
            # Fixed input gradient signature across passes even with frozen ends.
            x.requires_grad_(True)
        h = x.clone()
        rope_args = rotary_table(x, c.width // c.heads, c.rope_base) if self.rope_on else ()
        ends_args = self._ends_weights()

        prefix = 0 if self.bptt_last is None else max(0, passes - self.bptt_last)
        suffix = passes - prefix
        if self.remat == 'off':
            remat = False
        elif self.remat == 'on':
            remat = True
        else:
            remat = suffix > 1 and suffix * tokens.numel() * c.width >= 2**23
        if prefix > 0:
            with torch.no_grad():
                prefix_weights = (*rope_args, *_block_weights(block), *ends_args)
        suffix_weights = (*rope_args, *_block_weights(block), *ends_args)

        windowed = self.window is not None
        if windowed:
            length = tokens.size(1)
            slots = self.window.get(length)
            if slots is None:
                raise ValueError(f'--write-window has no width for execution length {length}')
            # Writable slots first, in order; rows with fewer repeat a masked last slot.
            idx = torch.where(writable, torch.arange(length, device=self.device), length).sort(dim=1).values[:, :slots]
            live = idx < length
            idx = idx.clamp_max(length - 1)
            rank = (writable.cumsum(1) - 1).clamp(0, slots - 1)
            fixed = valid & ~writable
            # No host read here; metrics() raises if a row ever had more writable slots than the window.
            torch.logical_or(self.overflow, (writable.sum(1) > slots).any(), out=self.overflow)
        split = windowed and self.fused_attention == 'on'  # the passes carry the window rows, not the canvas

        per_pass = []
        cut = self.bptt_last is not None and passes > self.bptt_last
        eager_ctx = (torch.autocast(self.device.type, torch.bfloat16, enabled=self.amp,
                                    cache_enabled=False if cut else None)
                     if self.mode == 'off' else nullcontext())
        with eager_ctx:
            first = 0
            if prefix and self.onchip_prefix == 'on':
                from .kernels.loop import try_prefix
                first, x, h = try_prefix(self, prefix, x, h, write, key_mask, pos, temp, prefix_weights)
            if split:
                # A truncated update sends no gradient to its input canvas; the keys still train the block.
                canvas = x
                if prefix > 0:
                    canvas = x.detach()
                    if self.mode != 'off' and torch.is_grad_enabled():
                        canvas.requires_grad_(True)
                if not model.writable_consistency:
                    base = self._call(self.fixed_kernel, self.fixed_fn, (canvas, fixed, temp, *ends_args), False)
                # From here the loop state is the window rows; the passes read the rest where this call leaves it.
                kb, vb, keys, x, idx, live, pos_w, temp_w, *rope_w = self._call(self.keys_kernel, self.keys_fn, (
                    canvas, idx, live, key_mask & ~writable, pos, temp, *rope_args,
                    block.attn_norm.weight, block.attn_norm.bias, block.kv.weight), False)
                # A graph hands back every float output as differentiable; these are the update's constants.
                temp_w, rope_w = temp_w.detach(), [t.detach() for t in rope_w]
                block_ends = (*_block_weights(block), *ends_args)
                if prefix and self.window_kernel is not None:
                    # The no-grad prefix in one call: its passes take no target and differ only in the state.
                    with torch.no_grad():
                        x = self.window_kernel.chain((kb, vb, keys, x, idx, live, None, pos_w, temp_w, *rope_w,
                                                      *block_ends), prefix, 3)[0]
                    first = prefix
            for level in range(first, passes):
                # A no-grad prefix pass reports no losses where its kernel can leave them out.
                tick_target = (None if level < prefix and (split or self.fused_feedback == 'on')
                               else target_at(target, level))
                if level == prefix and prefix > 0 and self.mode != 'off' and torch.is_grad_enabled():
                    x.requires_grad_(True)
                    h.requires_grad_(True)
                weights = prefix_weights if level < prefix else suffix_weights
                args = (x, h, write, key_mask, cons_mask, tick_target, pos, temp, *weights)
                with torch.no_grad() if level < prefix else nullcontext():
                    if split:
                        x, stats = self._call(self.window_kernel, self.window_fn, (
                            kb, vb, keys, x, idx, live, tick_target, pos_w, temp_w, *rope_w, *block_ends), remat)
                    elif windowed:
                        if level == prefix and not model.writable_consistency:
                            base = self._call(self.fixed_kernel, self.fixed_fn, (x, fixed, temp, *ends_args), False)
                        x, stats = self._call(self.window_kernel, self.window_fn, (
                            x, idx, live, rank, write, key_mask, tick_target, pos, temp, *weights), remat)
                    elif self.kernel is not None:
                        x, h, stats = self.kernel(*args, remat=remat)
                    elif remat and torch.is_grad_enabled():
                        x, h, stats = checkpoint(self.pass_fn, *args, use_reentrant=False, preserve_rng_state=False)
                    else:
                        x, h, stats = self.pass_fn(*args)
                if level >= prefix:
                    per_pass.append(stats)
        if isinstance(target, Supervision):
            ce, cons = target.reduce(per_pass, final_only)
        else:
            ce, cons = torch.stack(per_pass).mean(0).unbind()
            if final_only:
                ce = per_pass[-1][0]
        if model.writable_consistency:
            # Subtract the fixed-slot contribution, NOT a new mean over writables.
            # On the write window, `base` was never evaluated.
            cons = cons * (live if windowed else writable).sum().clamp_min(1) / valid.sum().clamp_min(1)
        elif windowed:  # every pass shares the never-written slots; all valid slots share one mean
            cons = (cons * live.sum().clamp_min(1) + base) / valid.sum().clamp_min(1)
        return ce + self.weight * cons, ce, cons

    @staticmethod
    def _call(kernel, fn, args, remat):
        if kernel is not None:
            return kernel(*args, remat=remat)
        if remat and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
        return fn(*args)

    def step(self, batch, *, temperature, light_p=0., passes=None, lr=None, final_only=False, settled_passes=None):
        """One update from a validated CPU (tokens, kind, target) batch. No metric read."""
        if light_p:
            raise ValueError('--dense-loop on does not support light scaffolds')
        if temperature <= 0:
            raise ValueError('bad temperature')
        if self.mode != 'off':
            n, length = batch[0].shape
            if self.batch_size is None:
                self.batch_size = n
                if self.buckets is None:
                    self.buckets = [length]
            if n != self.batch_size or length not in self.buckets:
                raise ValueError(f'fast training needs batch size {self.batch_size} and length in {self.buckets}')
        _, passes = self.horizons(passes, settled_passes)  # bank-1 draws no per-pass route IDs
        tokens, kind, target = (upload(t, self.device) for t in batch)
        self.model.temperature = temperature
        self.zero_grad()
        temp = torch.full((), temperature, device=self.device, dtype=torch.float32)
        with attn_kernel_context(self.attn_kernel), self.tape or nullcontext():
            loss, ce, cons = self.dense_loss(tokens, kind, target, passes, temp, final_only=final_only)
            loss.backward()
        self.apply_gradients(lr)
        self.total.add_(torch.stack((loss, ce, cons)).detach())
        self.count += 1
        return passes

    def metrics(self):
        if self.window is not None and bool(self.overflow):
            raise RuntimeError('--write-window: a row had more writable slots than its execution length allows')
        values = (self.total / self.count).tolist()
        self.total.zero_()
        self.count = 0
        return dict(zip(('loss', 'ce', 'consistency'), values))

    def graph_counts(self):
        if self.kernel is None:
            return dict(graph_pairs=0, page_or_feedback_calls_graphed=0)
        kernels = [k for k in (self.kernel, self.window_kernel, self.fixed_kernel, self.keys_kernel) if k is not None]
        return dict(graph_pairs=sum(len(k.graphs) for k in kernels),
                    page_or_feedback_calls_graphed=sum(k.replays for k in kernels))
