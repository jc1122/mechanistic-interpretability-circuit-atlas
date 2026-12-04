"""Static train kernels shared by the CLI, parity check and wall-clock benchmark."""
import math
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import types

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import absorbed
from .buckets import resolve_buckets
from .model import objective, rotary_table, target_at
from .routing import Layout, NAMES, page, selected, upload

DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_MUON_LR = 0.02
REMAT_MODES = ('auto', 'off', 'on')
ATTN_KERNELS = ('default', 'math', 'efficient', 'flash', 'cudnn')
_SDP_BACKENDS = {
    'math': SDPBackend.MATH,
    'efficient': SDPBackend.EFFICIENT_ATTENTION,
    'flash': SDPBackend.FLASH_ATTENTION,
    'cudnn': SDPBackend.CUDNN_ATTENTION,
}


def attn_kernel_context(attn_kernel):
    if attn_kernel == 'default':
        return nullcontext()
    if attn_kernel not in _SDP_BACKENDS:
        raise ValueError(f'--attn-kernel must be one of {ATTN_KERNELS}, got {attn_kernel!r}')
    return sdpa_kernel(_SDP_BACKENDS[attn_kernel])


def check_attn_kernel(attn_kernel, device, *, heads, head_dim, amp):
    if attn_kernel == 'default':
        return
    if attn_kernel not in _SDP_BACKENDS:
        raise ValueError(f'--attn-kernel must be one of {ATTN_KERNELS}, got {attn_kernel!r}')
    dtype = torch.bfloat16 if amp else torch.float32
    try:
        with torch.autocast(device.type, enabled=False), sdpa_kernel(_SDP_BACKENDS[attn_kernel]), torch.enable_grad():
            q = torch.zeros((1, heads, 16, head_dim), device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros((1, heads, 16, head_dim), device=device, dtype=dtype, requires_grad=True)
            v = torch.zeros((1, heads, 16, head_dim), device=device, dtype=dtype, requires_grad=True)
            mask = torch.ones((1, 1, 1, 16), device=device, dtype=torch.bool)
            mask[..., -1] = False
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
            out.sum().backward()
    except RuntimeError as e:
        raise RuntimeError(
            f'--attn-kernel {attn_kernel} is unavailable on {device} '
            f'(dtype={dtype}, heads={heads}, head_dim={head_dim}, bool attn_mask): {e}'
        ) from e


def _ensure_bucket_compile_limit(buckets):
    # The dense, window and fixed-slot kernels compile through one shared wrapper code object (guard on
    # fn.func.__code__), each per bucket length and grad mode: up to 3 x 2 x lengths entries. Allow 8 per length
    # (12-01: --write-window hit the old limit of 8 on XPU/ROCm).
    if buckets is not None and 8 * len(buckets) > torch._dynamo.config.recompile_limit:
        torch._dynamo.config.recompile_limit = 8 * len(buckets)


def fast_args(p, default='off'):
    p.add_argument('--fast', choices=('off', 'compile', 'graphs'), default=default)
    p.add_argument('--cache-dir', type=Path, default=Path('~/.cache/lfc'), help='persistent Inductor/Triton cache root')


def configure(mode, device, cache_dir):
    if mode == 'off':
        return
    if mode == 'graphs' and device.type not in ('cuda', 'xpu'):
        raise ValueError('graphs require CUDA/ROCm or XPU; use --fast compile on CPU')
    root = Path(cache_dir).expanduser().resolve()
    for env, sub in [('TORCHINDUCTOR_CACHE_DIR', 'inductor'), ('TRITON_CACHE_DIR', 'triton')]:
        (root / sub).mkdir(parents=True, exist_ok=True)
        os.environ[env] = str(root / sub)
    os.environ['TORCHINDUCTOR_FX_GRAPH_CACHE'] = '1'
    os.environ['TORCHINDUCTOR_AUTOGRAD_CACHE'] = '1'


class _Replay(torch.autograd.Function):
    """One shared fwd/bwd graph pair can serve any number of passes/pages.

    Graph output and grad buffers alias across replays. Keep only call inputs,
    rematerialize *this* forward just before its backward, return fresh storage.
    """
    @staticmethod
    def forward(ctx, run, *xs):
        ctx.run = run
        ctx.save_for_backward(*xs)
        out = run(*xs)
        return tuple(t.clone() for t in out) if isinstance(out, tuple) else out.clone()

    @staticmethod
    def backward(ctx, *dy):
        xs = [x.detach().requires_grad_(grad) for x, grad in zip(ctx.saved_tensors, ctx.needs_input_grad[1:])]
        with torch.enable_grad():
            out = ctx.run(*xs)
            # An index or mask output takes no gradient (dense.update_inputs).
            grown = [(o, g) for o, g in zip(out if isinstance(out, tuple) else (out,), dy, strict=True) if o.requires_grad]
            dx = iter(torch.autograd.grad([o for o, _ in grown], [x for x in xs if x.requires_grad], [g for _, g in grown]))
        return (None, *(next(dx).clone() if x.requires_grad else None for x in xs))


class _GraphTape:
    """Lease each kernel's slots in forward order for the duration of one step.

    Never wrap modulo bptt_last: routed ticks may issue multiple pages. Only
    differentiable graphed calls take a slot. The next step can reuse them all
    because backward has run (enqueued on the training stream), not merely
    because another forward has begun. Training clears leaf grads to None on
    each step; snapshot a grad if it must outlive the update's borrowed buffers.
    """
    def __init__(self):
        self.positions = None

    def __enter__(self):
        if self.positions is not None:
            raise RuntimeError('overlapping graph-tape updates')
        self.positions = {}

    def __exit__(self, *exc):
        self.positions = None


def _graph_tape(setting, mode, remat):
    if setting == 'off':
        return None
    if setting != 'on' or mode != 'graphs' or remat != 'auto':
        raise ValueError('--graph-tape must be off, or on with --fast graphs --remat auto')
    return _GraphTape()


def _run_graphed(kernel, xs):
    key = xs[0].size(1)  # fixed batch; one kernel specialization per execution length
    tape = kernel.tape
    if tape is not None:
        if tape.positions is None:
            # Standalone loss calls may have overlapping lifetimes. Ordinary
            # compiled autograd storage, not borrowed training slots, is safe.
            return kernel.fn(*xs)
        slot = tape.positions.get(kernel, 0)
        tape.positions[kernel] = slot + 1
        key = (key, slot)
    if key not in kernel.graphs:
        # One make_graphed_callables invocation = a PRIVATE pool and static
        # activation/output/gradient buffers. Do not share a pool across slots:
        # the sampled horizon (and thus the playback order) changes each step.
        dm = getattr(torch, kernel.device.type)  # ROCm uses torch.cuda too
        with dm.device(kernel.device), torch.enable_grad():
            samples = []
            for i, x in enumerate(xs):
                sample = x.detach()
                # Point at persistent masters. Stage changing inputs (including
                # effective adapter weights) privately for each live tape.
                # A shared input already sits at one address: another graph's output (dense.update_inputs).
                if (i < kernel.dynamic_inputs or (tape is not None and not x.is_leaf)) and i not in getattr(kernel, 'shared', ()):
                    sample = sample.clone()
                samples.append(sample.requires_grad_(x.requires_grad))
            kernel.graphs[key] = dm.make_graphed_callables(kernel.fn, tuple(samples))
    run = kernel.graphs[key]
    kernel.replays += 1
    return run(*xs) if tape is not None else _Replay.apply(run, *xs)


PREFIX_CHUNK = 32  # most no-grad passes in one graph


def _replay_nograd(kernel, xs, passes=1, state=None):
    """Forward-only graphs for no-grad passes: one launch per graph, not one per kernel of a pass.

    passes > 1 chains them, each pass's output 0 fed back as input `state`, in graphs of 32, 16, ... 1
    passes: six graphs per length serve any prefix. Inputs are staged as _run_graphed stages them. A graph
    returns tensors only, so an output the pass leaves out (None: its losses, when it has no target) is put
    back here. The outputs are the graph's own buffers: the next replay overwrites them, after it has
    staged its inputs.
    """
    present = tuple(x is not None for x in xs)  # an absent target is another kernel
    given = [i for i, there in enumerate(present) if there]
    at = None if state is None else given.index(state)
    xs = [xs[i] for i in given]
    while passes:
        chunk = min(PREFIX_CHUNK, 1 << passes.bit_length() - 1)
        key = ('nograd', xs[0].size(1), present, chunk)
        if key not in kernel.graphs:
            absent = []

            def fn(*args, chunk=chunk, absent=absent):
                args = list(args)
                for _ in range(chunk):
                    it = iter(args)
                    out = kernel.nograd(*(next(it) if there else None for there in present))
                    if at is not None:
                        args[at] = out[0]
                absent[:] = [o is None for o in out]
                return tuple(o for o in out if o is not None)

            dm = getattr(torch, kernel.device.type)  # ROCm uses torch.cuda too
            with dm.device(kernel.device):
                samples = tuple(x.clone() if i < kernel.dynamic_inputs and i not in kernel.shared else x
                                for i, x in zip(given, xs))
                kernel.graphs[key] = dm.make_graphed_callables(fn, samples), absent
        run, absent = kernel.graphs[key]
        kernel.replays += 1
        out = run(*xs)
        passes -= chunk
        if passes:
            xs[at] = out[0]
    out = iter(out)
    return tuple(None if gone else next(out) for gone in absent)


def _compile_state(device):
    return (
        torch.get_float32_matmul_precision(),
        getattr(torch.backends.cuda.matmul, 'fp32_precision', None),
        torch.is_autocast_enabled(device.type),
        torch.get_autocast_dtype(device.type),
        torch.is_autocast_cache_enabled(),
        torch.is_inference_mode_enabled(),
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
        getattr(torch.backends.cuda, 'cudnn_sdp_enabled', lambda: False)(),
    )


def _normalize_matmul_precision():
    # PyTorch 2.15 boots with fp32_precision='none'; the first set_float32_matmul_precision
    # (e.g. from trainer.fp32_reference) flips it permanently to 'ieee' and invalidates
    # Dynamo's cuda_matmul_precision guard even when get_float32_matmul_precision() matches.
    if getattr(torch.backends.cuda.matmul, 'fp32_precision', None) == 'none':
        torch.set_float32_matmul_precision(torch.get_float32_matmul_precision())


def _isolated(fn, tag):
    """Distinct code object so Dynamo gives this compiled kernel its own cache."""
    def entry(*args):
        return fn(*args)
    name = getattr(fn, '__name__', getattr(getattr(fn, 'func', None), '__name__', 'kernel'))
    code = entry.__code__.replace(co_name=f'{name}_{tag}')
    return types.FunctionType(code, entry.__globals__, code.co_name, None, entry.__closure__)


def _detach_args(xs):
    return tuple(x.detach() if getattr(x, 'requires_grad', False) else x for x in xs)


class Kernel:
    """Dynamic inputs first, then persistent fp32 weights (one closure per bank)."""
    def __init__(self, fn, dynamic_inputs, mode, device, amp, *, remat=True, tape=None):
        _normalize_matmul_precision()
        # Compile page and feedback themselves: a common wrapper's Dynamo frame
        # would share one recompile limit across bound pages, lights AND feedback.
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
        self.dynamic_inputs, self.mode, self.device, self.remat = dynamic_inputs, mode, device, remat
        self.tape = tape
        self.graphs = {}  # length, or (length, slot) with a tape
        self.replays = 0

    def __call__(self, *xs):
        if _compile_state(self.device) != self.state:
            if self.remat and torch.is_grad_enabled():
                return checkpoint(self.eager, *xs, use_reentrant=False, preserve_rng_state=False)
            return self.eager(*xs)
        if not torch.is_grad_enabled():  # truncated prefix: own compiled no-grad cache, no graph capture
            if self.nograd is None:
                self.nograd = self._compile_nograd()
            return self.nograd(*_detach_args(xs))
        if self.mode == 'compile':
            if self.remat:
                # Don't keep every KV projection alive through D=16 backward.
                return checkpoint(self.fn, *xs, use_reentrant=False, preserve_rng_state=False)
            return self.fn(*xs)
        return _run_graphed(self, xs)


class Bank:
    def __init__(self, blocks, kernel, adapted=False):
        self.kernel = kernel
        self.count = len(blocks)
        self.active = np.zeros(self.count, bool)
        self.adapters = blocks if adapted else None
        if adapted:
            # Effective projections are non-leaves; autograd must see W0+BA,
            # not persistent detached master views. Stack once per block/tick,
            # never per token. Extra columns go through their own GELU branch.
            names = NAMES + (('extra.0.weight', 'extra.0.bias', 'extra.2.weight') if hasattr(blocks[0], 'extra') else ())
            self.sources = [(attr, [b.get_submodule(owner) for b in blocks])
                            for owner, _, attr in (name.rpartition('.') for name in names)]
            return
        self.columns = [tuple(b.get_parameter(name) for b in blocks) for name in NAMES]
        self.weights = []
        # Persistent stacked masters. The original modules/checkpoint and stock
        # AdamW see individual leaf views of exactly the same fp32 storage.
        with torch.no_grad():
            for col in self.columns:
                w = torch.stack(col).requires_grad_(col[0].requires_grad)
                for p, row in zip(col, w.unbind()):
                    p.set_(row)
                self.weights.append(w)

    def arguments(self):
        if self.adapters is None:
            return self.weights
        return [torch.stack([getattr(layer, attr) for layer in layers]) for attr, layers in self.sources]

    def route(self, x, ids, layout, rope):
        packed = layout.pack(ids, self.count)
        if packed is not None and torch.is_grad_enabled() and (self.adapters is not None or self.weights[0].requires_grad):
            self.active |= (packed[0] >= 0).any(axis=(0, 2, 3))
        return selected(self.kernel, self.arguments(), x, packed, rope)

    def hand_off_grads(self):
        if self.adapters is not None:
            for i in np.flatnonzero(~self.active):  # a zero slice is NOT an AdamW skip
                self.adapters[i].zero_grad(set_to_none=True)
            self.active.fill(False)
            return
        active = np.flatnonzero(self.active)
        for w, col in zip(self.weights, self.columns):
            if w.grad is not None:
                slices = w.grad.unbind()
                for i in active:
                    col[i].grad = slices[i]
                w.grad = None
        # Unused blocks retain grad=None: Adam momentum, step and decay also skip.
        self.active.fill(False)


class AbsorbedBank(Bank):
    def __init__(self, blocks, kernel, attend, adapted=False):
        super().__init__(blocks, kernel(partial(absorbed.query_page, heads=blocks[0].heads), 2), adapted)
        self.output = kernel(absorbed.output_page, 3)
        self.attend = attend

    def route(self, x, ids, layout, valid):
        packed = layout.pack(ids, self.count)
        if packed is None:
            return x
        qi, inv, active = packed
        if torch.is_grad_enabled():
            self.active |= active
        pages = upload(torch.from_numpy(qi), x.device).unbind()
        inv = upload(torch.from_numpy(inv), x.device)
        index = inv.clamp_min(0)

        def restore(parts):
            # [pages x bank x capacity, features] -> [example, position, features]
            flat = torch.cat(parts) if len(parts) > 1 else parts[0]
            return F.embedding(index, flat.flatten(0, 1).flatten(1))

        z = F.layer_norm(x, (x.size(-1),))
        aw, ab, qw, kvw, *tail = self.arguments()
        q = [self.kernel(z, at, aw, ab, qw, kvw) for at in pages]
        pooled = self.attend(restore(q).unflatten(-1, q[0].shape[-2:]), z, valid)
        y = restore([self.output(x, pooled, at, aw, ab, kvw, *tail) for at in pages])
        return torch.where(inv[..., None] >= 0, y, x)


def static_lookup(ids, weight):
    # No embedding-table atomicAdd backward. Frozen tables need only the gather.
    if not weight.requires_grad:
        return F.embedding(ids, weight)
    return (ids[..., None] == torch.arange(len(weight), device=ids.device)).float() @ weight


def feedback(proposal, x, h, write, valid, target, pos, temp, emb, gain, bias, *readout):
    h = torch.where(write, proposal, h)
    logits = F.linear(F.layer_norm(h, (h.size(-1),), gain, bias), readout[0] if readout else emb)
    lp = (logits.float() / temp).log_softmax(-1)
    soft = lp.exp().to(x.dtype) @ emb
    ce = F.nll_loss(lp.transpose(1, 2), target, ignore_index=-100)
    cons = ((h - soft).square().sum(-1) * valid).sum() / valid.sum().clamp_min(1)
    return torch.where(write, soft + pos, x), h, torch.stack((ce, cons))


class OptimizerStep:
    """Shared eager update, outside the compiled/captured forward and backward."""
    def __init__(self, model, *, lr, optim, weight_decay, muon_lr):
        if not 0 <= weight_decay < math.inf:
            raise ValueError('--weight-decay must be finite and nonnegative')
        params = [p for p in model.parameters() if p.requires_grad]
        self.muon = None
        if optim == 'muon':
            if not 0 < muon_lr < math.inf:
                raise ValueError('--muon-lr must be positive and finite')
            # Select by projection owner, not just ndim (embeddings and readout
            # are matrices too). Keep model order for the resume slot IDs.
            matrices = set()
            for b in model.blocks:
                projections = [b.q, b.kv, b.out, b.mlp[0], b.mlp[2]]  # fused K/V
                if hasattr(b, 'extra'):
                    projections.extend((b.extra[0], b.extra[2]))
                matrices.update(p for layer in projections for p in layer.parameters() if p.ndim == 2)
            self.muon = torch.optim.Muon([p for p in params if p in matrices], lr=muon_lr, weight_decay=weight_decay)
            params = [p for p in params if p not in matrices]
        elif optim != 'adamw':
            raise ValueError(f'unknown optimizer {optim!r}')
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)

    def horizons(self, passes, settled_passes):
        # Keep the ordinary CPU horizon draw even when ISA overrides it, so
        # the next update still sees its original RNG cursor.
        if passes is None:
            lo, hi = self.pass_range
            passes = int(torch.randint(lo, hi + 1, (), device='cpu', generator=self.gen).numpy())
        actual = passes if settled_passes is None else settled_passes
        self.model.config.check_passes(actual, reuse=settled_passes is not None)
        return passes, actual

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=True)
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=True)

    def apply_gradients(self, lr):
        if lr is not None:
            # Fused AdamW reuses its device scalar. Stock Muon uses a Python
            # scalar: apply the same schedule fraction without a device read.
            group = self.opt.param_groups[0]
            if not isinstance(group['lr'], torch.Tensor):
                group['lr'] = torch.empty((), device=group['params'][0].device, dtype=torch.float32)
            group['lr'].fill_(lr)
            if self.muon is not None:
                self.muon.param_groups[0]['lr'] = self.muon.defaults['lr'] * (lr / self.opt.defaults['lr'])
        self.opt.step()
        if self.muon is not None:
            self.muon.step()


class TrainStep(OptimizerStep):
    def __init__(self, model, mode, *, seed, lr, consistency_weight, cache_dir, amp=None, max_len=None,
                 passes_sample=None, bptt_last=None, remat='auto', buckets=None, attn_kernel='default',
                 optim='adamw', weight_decay=DEFAULT_WEIGHT_DECAY, muon_lr=DEFAULT_MUON_LR, graph_tape='off'):
        self.tape = _graph_tape(graph_tape, mode, remat)
        self.model, self.mode = model.train(), mode
        self.device = model.ends.embed.weight.device
        self.amp = self.device.type != 'cpu' if amp is None else amp
        if remat not in REMAT_MODES:
            raise ValueError(f'--remat must be one of {REMAT_MODES}, got {remat!r}')
        self.remat = remat
        c = model.config
        n_heads = 1 if (mode != 'off' and c.rope == 'off') else c.heads
        head_dim = c.width if (mode != 'off' and c.rope == 'off') else c.width // c.heads
        check_attn_kernel(attn_kernel, self.device, heads=n_heads, head_dim=head_dim, amp=self.amp)
        self.attn_kernel = attn_kernel
        self.pass_range = passes_sample if passes_sample is not None else (1, c.depth)
        if not 1 <= self.pass_range[0] <= self.pass_range[1] <= c.depth:
            raise ValueError('--passes-sample requires 1 <= lo <= hi <= depth')
        if bptt_last is not None and bptt_last < 1:
            raise ValueError('--bptt-last must be positive')
        self.bptt_last = bptt_last
        configure(mode, self.device, cache_dir)
        self.gen = torch.Generator(device='cpu').manual_seed(seed)
        self.max_len = max_len  # logical RNG width even on a short canvas
        self.buckets = resolve_buckets(max_len, buckets)
        self.batch_size = None
        self.weight = consistency_weight
        self.total = torch.zeros(3, device=self.device)
        self.count = 0
        self.banks = []
        self.lights = None
        self.kernels = []
        if mode != 'off':
            if any(p.dtype != torch.float32 for p in model.parameters()):
                raise ValueError('fast training requires fp32 checkpoint masters')
            _ensure_bucket_compile_limit(self.buckets)
            with attn_kernel_context(self.attn_kernel):
                def kernel(fn, n):
                    k = Kernel(fn, n, mode, self.device, self.amp, remat=self.remat != 'off', tape=self.tape)
                    self.kernels.append(k)
                    return k

                attend = kernel(absorbed.attend, 3) if c.rope == 'off' else None

                def bank(blocks):
                    if attend is not None:
                        return AbsorbedBank(blocks, kernel, attend, c.adapted)
                    return Bank(blocks, kernel(page, 5), c.adapted)

                for i in range(0, len(model.blocks), c.bank_size):
                    self.banks.append(bank(model.blocks[i:i+c.bank_size]))
                if model.lights:
                    self.lights = bank(model.lights)
                self.finish = kernel(feedback, 8)
        super().__init__(model, lr=lr, optim=optim, weight_decay=weight_decay, muon_lr=muon_lr)

    def fast_loss(self, tokens, kind, target, host_kind, passes, light_p, temp, *, final_only=False, generator=None):
        model, ends, c = self.model, self.model.ends, self.model.config
        writable = host_kind >= 2
        layout = (Layout if c.rope == 'on' else absorbed.QueryLayout)(host_kind != 0)
        valid = kind != 0
        ids = tokens.masked_fill(kind >= 2, c.mask).masked_fill(~valid, c.pad)
        # FP32 master lookups even in the bf16 modes.
        pos = ends.position(kind, lookup=static_lookup)
        x = static_lookup(ids, ends.embed.weight) + pos
        # A fixed input gradient signature also for the first tick with frozen ends.
        if torch.is_grad_enabled():
            x.requires_grad_(True)
        h = x.clone()
        # The absorbed bank uses only the original padding mask in SDPA.
        geometry = rotary_table(x, c.width // c.heads, c.rope_base) if c.rope == 'on' else valid
        args = (pos, temp, ends.embed.weight, ends.norm.weight, ends.norm.bias)
        if ends.readout is not None:
            args += (ends.readout.weight,)
        plan, draws = model.routes(passes, tokens.shape, 'cpu', self.gen if generator is None else generator, light_p, self.max_len)
        if plan is not None:
            gaps, lights = (a.numpy() for a in plan)

        def tick(bank, picks):
            nonlocal x, h, stats
            picks = np.where(writable, picks, -1)
            if np.any(picks >= 0):
                proposal = bank.route(x, picks, layout, geometry)
                write = upload(torch.from_numpy(picks >= 0), self.device).unsqueeze(-1)
                x, h, stats = self.finish(proposal, x, h, write, valid, tick_target, *args)

        def gap(at):
            if plan is not None:
                for g, ids in zip(gaps, lights):
                    tick(self.lights, np.where(g == at, ids, -1))

        per_pass, stats = [], None
        prefix = 0 if self.bptt_last is None else max(0, passes - self.bptt_last)
        for level, ids in enumerate(draws):
            tick_target = target_at(target, level)  # same 2-D feedback kernel at every tick
            if level == prefix and prefix > 0 and torch.is_grad_enabled():
                # Fresh leaves at the cut keep the suffix's graph signature fixed.
                x.requires_grad_(True)
                h.requires_grad_(True)
            with torch.no_grad() if level < prefix else nullcontext():
                gap(level)
                i = 0 if c.loop_bank else level
                draw = ids.numpy() - i * c.bank_size
                tick(self.banks[i], draw)
            if level < prefix:
                continue
            if level + 1 == passes:
                gap(passes)
            per_pass.append(stats)
        ce, cons = torch.stack(per_pass).mean(0).unbind()
        if final_only:
            ce = per_pass[-1][0]
        return ce + self.weight * cons, ce, cons

    def step(self, batch, *, temperature, light_p=0., passes=None, lr=None, final_only=False, settled_passes=None):
        """One update from a validated CPU batch; target is static [N,L] or post-states [T,N,L]."""
        c = self.model.config
        if self.mode != 'off':
            n, length = batch[0].shape
            if self.batch_size is None:
                self.batch_size = n
                if self.buckets is None:  # fixed-shape benchmark / caller without a sampling cap
                    self.buckets = [length]
            if n != self.batch_size or length not in self.buckets:
                raise ValueError(f'fast training needs batch size {self.batch_size} and length in {self.buckets}')
        sampled, passes = self.horizons(passes, settled_passes)
        gen = self.gen
        if passes != sampled and (light_p or (c.bank_size > 1 and not c.unshuffled)):
            # Keep subsequent horizons/routes paired in random banks too. Use a
            # private cursor for this ISA unroll; advance the saved one as before.
            gen = self.gen.clone_state()
            _, draws = self.model.routes(sampled, batch[0].shape, 'cpu', self.gen, light_p, self.max_len)
            for _ in draws:
                pass
        tokens, kind, target = (upload(t, self.device) for t in batch)
        self.model.temperature = temperature
        self.zero_grad()
        with attn_kernel_context(self.attn_kernel), self.tape or nullcontext():
            if self.mode == 'off':
                # Don't reuse a cast of a shared trainable weight made under no_grad
                # in the differentiable suffix (not all AMP versions separate them).
                cut = self.bptt_last is not None and passes > self.bptt_last
                use_remat = (self.remat == 'on') if self.remat != 'auto' else (tokens.numel() * c.width * c.depth >= 2**23)
                with torch.autocast(self.device.type, torch.bfloat16, enabled=self.amp, cache_enabled=False if cut else None):
                    trace = self.model(tokens, kind, generator=gen, passes=passes, light_p=light_p,
                                       rng_length=self.max_len, remat=use_remat, bptt_last=self.bptt_last,
                                       extend_training=settled_passes is not None)
                    loss, ce, cons = objective(trace, target, self.weight, first_level=passes-len(trace), final_only=final_only)
            else:
                temp = torch.full((), temperature, device=self.device)
                loss, ce, cons = self.fast_loss(tokens, kind, target, batch[1].numpy(), passes, light_p, temp,
                                                final_only=final_only, generator=gen)
            loss.backward()
        for bank in self.banks:
            bank.hand_off_grads()
        self.apply_gradients(lr)
        self.total.add_(torch.stack((loss, ce, cons)).detach())
        self.count += 1
        return passes

    def metrics(self):
        values = (self.total / self.count).tolist()  # one device read per logging window
        self.total.zero_()
        self.count = 0
        return dict(zip(('loss', 'ce', 'consistency'), values))

    def graph_counts(self):
        return dict(graph_pairs=sum(len(k.graphs) for k in self.kernels),
                    page_or_feedback_calls_graphed=sum(k.replays for k in self.kernels))
