"""Lingua Franca Canvas. Model inputs are problem tokens and slot kinds, never targets."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import absorbed, adapters
from .clock import Supervision, pass_stats
from .positions import FormulaPositions, SegmentPositions


@dataclass(frozen=True)
class Config:
    mode: str
    vocab_size: int
    vocab_sha256: str
    pad: int
    mask: int
    width: int
    heads: int
    depth: int
    bank_size: int  # B in language; per-level size (1 or M) otherwise
    mlp_mult: int
    tied: bool = False
    rope_base: float = 10000.0
    light_bank: int = 0  # separate, frozen stage-1 bank in specialist only
    light_mult: int = 0
    light_slots: int = 0
    unshuffled: bool = False  # A1: bank is S contiguous stacks of D
    cold: bool = False        # from-scratch specialist; no scaffold, trainable ends
    pos_max_index: int = 256  # inclusive per kind-segment; 0 disables the table (legacy ends)

    rope: str = 'on'
    bank_init: str = 'random'  # stage-1 provenance, inherited on handoff
    bank_init_from: str | None = None  # content SHA256, not a dependency at inference

    readout_fix: str = ''  # opus-lfc1b-readout-v1 readout chart, opt-in loader
    scale_tie: str = ''  # opus-lfc1b-scaletie-v1 shared-scale chart (stage1b/scale_tie2.py), opt-in loader
    chip_chart: str = ''  # opus-lfc1b-scaletie-v2 generated sign chips (evidence chipgen.py), opt-in loader
    mlp_extra: int = 0
    delta_rank: int = 0
    delta_mlp: bool = False
    positions: str = 'learned'
    done_slot: bool = False  # one public writable monitor; no additional parameters
    wire_rail: bool = False  # optional 1:2:1 scalar front-end to O, on H11 lane 0
    port_skip: bool = False  # compiled diagonal MLP identity leg; no oracle or extra pass
    mask_skip: int = 0  # protected physical token-prefix width on that same skip leg
    packet_rail: bool = False  # packet/1 serial entry decoder (stage-1b opt-in)
    reader_chart: str = ''  # reader/2 code-domain circuit, opt-in loader
    reader_bound: bool = False  # outer seal/1, before the ISA reader chart
    cd_chart: str = ''  # versioned standalone code-domain circuit (codedomain loaders)
    switch_chart: str = ''  # switch/1: every stage-1b frame in ONE bank block (integrate-v4)

    @property
    def adapted(self):
        return self.mode == 'specialist' and bool(self.mlp_extra or self.delta_rank)

    @property
    def loop_bank(self):
        return self.mode in ('language', 'merged') or self.adapted

    def check_passes(self, passes, *, reuse=False):
        if passes < 1 or (passes > self.depth and not (reuse and self.loop_bank and not self.unshuffled)):
            raise ValueError('passes outside trained budget; extra passes require a reusable loop bank')

    def fields(self):
        fields = asdict(self)
        if not self.done_slot:
            del fields['done_slot']
        if not self.wire_rail:
            del fields['wire_rail']
        if not self.port_skip:
            del fields['port_skip']
        if not self.mask_skip:
            del fields['mask_skip']
        if not self.packet_rail:
            del fields['packet_rail']
        if not self.reader_chart:
            del fields['reader_chart']
        if not self.reader_bound:
            del fields['reader_bound']
        if not self.cd_chart:
            del fields['cd_chart']
        if not self.switch_chart:
            del fields['switch_chart']
        if not self.readout_fix:
            del fields['readout_fix']
        if not self.scale_tie:
            del fields['scale_tie']
        if not self.chip_chart:
            del fields['chip_chart']
        if self.positions == 'learned':
            del fields['positions']
        if not (self.mlp_extra or self.delta_rank or self.delta_mlp):
            for name in ('mlp_extra', 'delta_rank', 'delta_mlp'):
                del fields[name]  # keep default export and resume recipes unchanged
        return fields

    def __post_init__(self):
        if self.mode not in ('language', 'specialist', 'interchange', 'merged'):
            raise ValueError('unknown LFC mode')
        if min(self.width, self.heads, self.depth, self.bank_size, self.mlp_mult) < 1:
            raise ValueError('width, heads, depth, bank size and MLP multiplier must be positive')
        if self.rope not in ('on', 'off') or self.width % self.heads:
            raise ValueError('expected rope on/off and width divisible by heads')
        if self.bank_init not in ('random', 'copy') or (self.bank_init_from is not None and self.bank_init != 'copy'):
            raise ValueError('invalid stage-1 bank initialization')
        if (self.rope == 'on' and self.width % (2 * self.heads)) or self.rope_base <= 0:
            raise ValueError('RoPE needs even head width and positive base')
        if not (0 <= self.pad < self.vocab_size and 0 <= self.mask < self.vocab_size and self.pad != self.mask):
            raise ValueError('invalid PAD/MASK ids')
        if self.positions not in ('learned', 'formula') or (self.positions == 'formula' and not self.pos_max_index):
            raise ValueError('formula positions need an enabled segment index')
        if not (0<=self.mask_skip<self.width) or (self.mask_skip and not self.port_skip):raise ValueError('bad protected token prefix')
        if (self.wire_rail or self.port_skip) and not (self.done_slot and self.width == 16*self.heads and self.heads >= 12 and self.bank_size == 1 and self.mode == 'language' and self.rope == 'on'):
            raise ValueError('wire rail expects the marked single stage-1 block')
        if self.done_slot and not self.pos_max_index:
            raise ValueError('the status role requires segment positions')
        if self.pos_max_index != 0 and self.pos_max_index < 256:
            raise ValueError('pos_max_index must be 0 (off) or at least 256')
        if min(self.mlp_extra, self.delta_rank) < 0 or (self.delta_mlp and not self.delta_rank):
            raise ValueError('expected nonnegative extra width/rank and a positive rank for MLP deltas')
        if (self.mlp_extra and self.mode not in ('specialist', 'merged')) or (self.delta_rank and not self.adapted):
            raise ValueError('memory/deltas require a v8 specialist (merge folds the deltas)')
        if self.unshuffled and (not self.loop_bank or self.bank_size % self.depth):
            raise ValueError('unshuffled language bank must contain whole stacks of depth D')
        if self.cold and (self.mode != 'specialist' or self.bank_size != 1 or self.adapted):
            raise ValueError('cold control requires a specialist with one block per level')
        if self.mode == 'specialist' and not self.cold and not self.adapted:
            if self.bank_size != 1 or min(self.light_bank, self.light_mult) < 1 or self.light_slots < 0:
                raise ValueError('specialist needs one block per level and a source light bank')
        elif (self.light_bank, self.light_mult, self.light_slots) != (0, 0, 0):
            raise ValueError('only a warm specialist has a light scaffold')


class Ends(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed = nn.Embedding(c.vocab_size, c.width)
        nn.init.normal_(self.embed.weight, std=c.width ** -0.5)
        self.norm = nn.LayerNorm(c.width)
        # Functional tying: only one entry in state_dict, including after reload.
        self.readout = None if c.tied else nn.Linear(c.width, c.vocab_size, bias=False)
        self.done_slot = c.done_slot
        self.pos_max_index = c.pos_max_index
        positions = FormulaPositions if c.positions == 'formula' else SegmentPositions
        self.pos = positions(c.pos_max_index, c.width) if c.pos_max_index else None

    def position(self, kind, *, lookup=F.embedding):
        if self.pos is None:
            return self.embed.weight.new_zeros(())
        if self.done_slot:
            return self.pos.at(kind, lookup=lookup, status=True)
        return self.pos.at(kind, lookup=lookup)

    def logp(self, h, temperature):
        w = self.embed.weight if self.readout is None else self.readout.weight
        logits = F.linear(self.norm(h), w)
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        return F.log_softmax(logits / temperature, dim=-1)


def rotary_table(x, head_width, base):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    i = torch.arange(0, head_width, 2, dtype=dtype, device=x.device)
    angle = torch.outer(torch.arange(x.size(1), device=x.device, dtype=dtype), base ** (-i / head_width))
    return angle.cos().to(x.dtype)[:, None, :], angle.sin().to(x.dtype)[:, None, :]


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class WireOutput(nn.Linear):
    """Guard the analogue ENABLE before fanout. Fixed wiring, real checkpointed weights.
    Only used by the eager opt-in circuit. The other 15 H11 lanes pass through.
    """
    def __init__(self, width):
        super().__init__(width, width, bias=False)
        self.rail = nn.Sequential(nn.Linear(1, 2), nn.GELU(), nn.Linear(2, 1, bias=False))

    def forward(self, a):
        j = 11 * 16
        return F.linear(torch.cat([a[..., :j], self.rail(a[..., j:j+1]), a[..., j+1:]], -1), self.weight)


class MaskSkip(nn.Module):
    """Only the skip leg. At the initial symbol's plateau restore its code,
    preserving the segment (constant on this physical prefix). Do not snap
    the two-hot or the computed MLP write. No ID or side-channel input.
    """
    def __init__(self,n):
        super().__init__();self.anchor=nn.Parameter(torch.zeros(n));self.rail=nn.Sequential(nn.Linear(n,2),nn.GELU(),nn.Linear(2,1,bias=False))

    def forward(self,y):
        n=self.anchor.numel();part=y[..., :n];mean=part.mean(-1,True);t=part-mean;g=self.rail(t)
        return torch.cat((mean+(1.-g)*t+g*self.anchor,y[...,n:]),-1)


class Block(nn.Module):
    def __init__(self, width, heads, mult):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, mult * width), nn.GELU(), nn.Linear(mult * width, width))

    def forward(self, x, valid, rows, cols, rope):
        """Output only the requested queries. Sorted rows; complete context per used row."""
        seqs, seq, counts = rows.unique_consecutive(return_inverse=True, return_counts=True)
        local = torch.arange(rows.numel(), device=x.device) - (counts.cumsum(0) - counts)[seq]
        if hasattr(self, 'packet'):
            x = self.packet(x)  # all keys, queries AND residual skip; never enters the bank bypass
        ctx = self.attn_norm(x[seqs])
        H, d = self.heads, x.size(-1) // self.heads
        q = self.q(ctx[seq, cols]).reshape(-1, H, d)
        k, v = self.kv(ctx).reshape(*ctx.shape[:2], 2, H, d).unbind(2)
        cos, sin = rope
        q = rotate(q, cos[cols], sin[cols])  # original positions, not packed indices
        k = rotate(k, cos, sin)
        # Ragged selected queries -> short rectangles for SDPA. KV is NOT restricted
        # to tokens which chose this block, nor duplicated once per selected query.
        packed = q.new_zeros((seqs.numel(), int(counts.max()), H, d))
        packed[seq, local] = q
        a = F.scaled_dot_product_attention(packed.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=valid[seqs, None, None, :], is_causal=False)
        y = x[rows, cols] + self.out(a.transpose(1, 2)[seq, local].reshape(-1, H * d))
        return self.feedforward(y)

    def feedforward(self, y):
        z = self.mlp_norm(y)
        out = self.mlp(z)
        if hasattr(self, 'extra'):
            out = out + self.extra(z)
        if hasattr(self,'mask_rest'):y=self.mask_rest(y)
        return (y * self.skip_gain if hasattr(self, 'skip_gain') else y) + out


def routed(bank, x, ids, valid, rope):
    """Equivalent to bank[ids[b,q]](x[b])[q]; -1 and PAD queries are identity."""
    flat = ids.masked_fill(~valid, -1).flatten()
    pos = (flat >= 0).nonzero().flatten()
    if pos.numel() == 0:
        return x
    sorted_ids, order = flat[pos].sort(stable=True)
    pos = pos[order]
    blocks, counts = sorted_ids.unique_consecutive(return_counts=True)
    if rope is None:
        return absorbed.eager(bank, x, valid, pos, blocks.tolist(), counts.tolist())
    ys = [bank[i](x, valid, at // x.size(1), at % x.size(1), rope)
          for i, at in zip(blocks.tolist(), pos.split(counts.tolist()))]
    return x.flatten(0, 1).index_copy(0, pos, torch.cat(ys)).view_as(x)


def scaffold(shape, slots, passes, bank, p, device, generator):
    """(gap, light id) for each candidate slot of each token; id -1 denotes dropped."""
    shape = (slots, *shape)
    gap = torch.randint(passes + 1, shape, device=device, generator=generator)
    block = torch.randint(bank, shape, device=device, generator=generator)
    keep = torch.rand(shape, device=device, generator=generator) < p
    return gap, block.masked_fill(~keep, -1)


def next_awake(awake, writable, prev, logp, epsilon, eta):
    p = logp.exp()
    kl = (p * (logp - prev)).sum(-1).clamp_min(0)  # KL(current || previous)
    entropy = -(p * logp).sum(-1)
    stable = kl < epsilon
    changed = awake & (~stable | (logp.argmax(-1) != prev.argmax(-1)))
    # Dense two-way softmax: the support of every query is ALL non-PAD keys
    # in its own example. Fixed keys never change. No top-k attention proxy.
    wake = changed.any(dim=1, keepdim=True)
    return writable & (wake | ~(stable & (entropy < eta)))


@dataclass
class Pass:
    h: Tensor
    logp: Tensor
    consistency: Tensor
    awake: Tensor       # actually updated on this pass
    next_awake: Tensor  # after settle/wake, before the budget check


class LFC(nn.Module):
    def __init__(self, c: Config, *, block0=None):
        super().__init__()
        self.config = c
        self.ends = Ends(c)
        n = c.bank_size if c.loop_bank else c.depth * c.bank_size
        # switch/1 never allocates the dense default block of its union width.
        self.blocks = nn.ModuleList(Block(c.width, c.heads, c.mlp_mult) for _ in range(0 if c.switch_chart else n))
        if c.switch_chart:
            from .stage1b.integrate4 import install
            install(self)
        if c.wire_rail:
            self.blocks[0].out = WireOutput(c.width)
        if c.port_skip:
            self.blocks[0].skip_gain = nn.Parameter(torch.ones(c.width))
        if c.mask_skip:
            self.blocks[0].mask_rest=MaskSkip(c.mask_skip)
        if c.packet_rail:
            from .stage1b.rules.contract import PacketRail
            self.blocks[0].packet=PacketRail(c)
        if c.reader_chart:
            from .stage1b.rules.contract import BoundReaderBlock,ReaderBlock,CodeNorm
            if not (c.done_slot and c.bank_size==1 and not (c.packet_rail or c.wire_rail or c.port_skip or c.mask_skip or c.tied) and c.width==16*c.heads and c.rope=='on' and c.positions=='learned'):
                raise ValueError('incompatible reader/2 loader or new seal not stripped')
            self.blocks[0]=(BoundReaderBlock if c.reader_bound else ReaderBlock)(c)
            if c.reader_chart.endswith('.v3'):
                if c.reader_bound:
                    raise ValueError('reader/3: separate bound export not implemented')
                self.blocks[0].install_v3_ends(self.ends)
            elif c.reader_chart.startswith('isa') and not c.reader_bound:self.blocks[0].install_mass_ends(self.ends)
            elif not c.reader_bound:self.ends.norm=CodeNorm(c.width)
        if c.cd_chart:
            from importlib import import_module
            names={'countsort.cd1':('countsort_cd','CountSort'),'dyck.cd1':('dyck_cd','Dyck'),'chase.cd1':('chase_cd','Chase'),'editdist.cd1':('editdist_cd','EditDistance'),
                   'chase.cd2':('chase_cd2','Chase2'),'editdist.cd2':('editdist_cd2','EditDistance2')}
            if c.cd_chart not in names or c.switch_chart or not (c.done_slot and c.rope=='on' and c.loop_bank and c.bank_size==1 and not (c.wire_rail or c.port_skip or c.mask_skip or c.tied)):
                raise ValueError('incompatible cd export')
            mod,cls=names[c.cd_chart]
            self.blocks[0]=getattr(import_module('.stage1b.rules.'+mod,__package__),cls)(c)
            self.blocks[0].install(self.ends)
        if c.readout_fix:
            from .stage1b.readout_fix import install
            install(self, c.readout_fix)
        if c.scale_tie:
            from .stage1b.scale_tie2 import install
            install(self, c.scale_tie)
        if c.chip_chart:
            from .chipgen import install
            install(self, c.chip_chart)
        if c.mode == 'language' and c.bank_init == 'copy':
            src = self.blocks[0] if block0 is None else block0
            state = src.state_dict()
            for block in self.blocks:
                if block is not src:
                    block.load_state_dict(state)  # independent parameters, never tied
        self.lights = nn.ModuleList(Block(c.width, c.heads, c.light_mult) for _ in range(c.light_bank))
        if c.mode != 'language' and not c.cold:
            self.ends.requires_grad_(False)
            self.lights.requires_grad_(False)
        if c.adapted or c.mode == 'merged':
            for block in self.blocks:
                adapters.attach(block, c)
            if c.mode == 'merged':
                self.requires_grad_(False)
        self.ends_sha256 = None  # pinned on stage handoff; not a moving hash
        self.temperature = 1.0  # final training T is persisted for stage handoff
        self.writable_consistency = False  # training objective, not architecture / inference state
        self.train_streams = []  # compact data recipes, not optimizer/resume state

    def draw(self, level, shape, device, generator):
        c = self.config
        offset = 0 if c.loop_bank else level * c.bank_size
        if c.bank_size == 1:
            return torch.full(shape, offset, device=device, dtype=torch.long)
        return torch.randint(c.bank_size, shape, device=device, generator=generator) + offset

    def draws(self, passes, shape, device, generator):
        c = self.config
        if c.unshuffled:
            first = torch.randint(c.bank_size // c.depth, shape, device=device, generator=generator) * c.depth
            for level in range(passes):
                yield first + level
        else:
            for level in range(passes):
                yield self.draw(level, shape, device, generator)

    def routes(self, passes, shape, device, generator, light_p, rng_length):
        # Draw at the original row stride, THEN take each row's bucket prefix.
        # Both the route of row 1+ and the RNG state for the next step depend on it.
        n, length = shape
        full = (n, length if rng_length is None else rng_length)
        if full[1] < length:
            raise ValueError('route draw length cannot be smaller than the canvas')
        plan = None
        if light_p:
            c = self.config
            plan = tuple(t[..., :length] for t in scaffold(full, c.light_slots, passes, c.light_bank,
                                                           light_p, device, generator))
        draws = (ids[:, :length] for ids in self.draws(passes, full, device, generator))
        return plan, draws

    def forward(self, tokens, kind, *, stream=False, **options):
        """Unroll the shared block. Deep skill gates can consume a lazy trace instead of retaining every logit."""
        if stream and self.training:
            raise ValueError('streaming readouts are evaluation only')
        trace = self._passes(tokens, kind, **options)
        return trace if stream else list(trace)

    def _passes(self, tokens, kind, *, generator=None, passes=None, temperature=None,
                light_p=0., epsilon=1e-3, eta=0.5, pinned=None, bypass=False, remat=False, rng_length=None,
                bptt_last=None, extrapolate=False, extend_training=False):
        """One pass = one language draw or one bound level (including its optional scaffold).

        `pinned` is an eval-only intervention: one absolute block id per level.
        With `bypass`, run the same soft-token loop but only the ends, no bank.
        Training with `bptt_last` returns only the differentiable suffix of the trace.
        """
        c = self.config
        temperature = self.temperature if temperature is None else temperature
        if temperature <= 0 or not 0 <= light_p <= 1 or min(epsilon, eta) < 0:
            raise ValueError('bad temperature, light probability or halt threshold')
        if bptt_last is not None and (not self.training or bptt_last < 1):
            raise ValueError('bptt_last needs training and a positive suffix length')
        if light_p and (c.mode != 'specialist' or c.cold or c.adapted or bypass):
            raise ValueError('lights require a specialist with its bank enabled')
        if (pinned is not None or bypass) and self.training:
            raise ValueError('route interventions are evaluation only')
        if pinned is not None and (len(pinned) != c.depth or not all(0 <= i < len(self.blocks) for i in pinned)):
            raise ValueError('bad pinned block ids')
        shape, device = tokens.shape, tokens.device
        draw_device = generator.device if generator is not None else device
        if passes is None:
            passes = int(torch.randint(1, c.depth + 1, (), device=draw_device, generator=generator)) if self.training else c.depth
        if extrapolate and (self.training or not c.loop_bank or c.unshuffled or pinned is not None):
            raise ValueError('extra eval passes require a reusable unpinned loop bank')
        c.check_passes(passes, reuse=extrapolate or (self.training and extend_training))
        valid, writable = kind != 0, kind >= 2
        cons_mask = writable if self.training and self.writable_consistency else valid
        # Even a malformed caller cannot seed a draft with a target id.
        pos = self.ends.position(kind)
        x = self.ends.embed(tokens.masked_fill(writable, c.mask).masked_fill(~valid, c.pad)) + pos
        h = x
        awake = writable
        rope = rotary_table(x, c.width // c.heads, c.rope_base) if c.rope == 'on' else None
        plan, draws = self.routes(passes, shape, draw_device, generator, light_p, rng_length)
        if plan is not None:
            plan = tuple(t.to(device) for t in plan)

        def tick(bank, ids):
            nonlocal x, h
            write = (ids >= 0).unsqueeze(-1)
            if remat and bank is not None and torch.is_grad_enabled():
                proposal = checkpoint(routed, bank, x, ids, valid, rope, use_reentrant=False, preserve_rng_state=False)
            else:
                proposal = x if bank is None else routed(bank, x, ids, valid, rope)
            h = torch.where(write, proposal, h)  # retain raw readout of sleeping slots
            logp = self.ends.logp(h, temperature)
            soft = logp.exp().to(x.dtype) @ self.ends.embed.weight
            x = torch.where(write, soft + pos, x)  # re-anchor the draft; consistency still uses bare E p
            return logp, soft

        def lights_at(gap):
            result = None
            if plan is not None:
                gaps, ids = plan
                for loc, block in zip(gaps, ids):
                    pick = block.masked_fill(~awake | (loc != gap), -1)
                    if (pick >= 0).any():
                        result = tick(self.lights, pick)
            return result

        prev = None
        prefix = 0 if bptt_last is None else max(0, passes - bptt_last)
        for level in range(passes):
            with torch.no_grad() if level < prefix else nullcontext():
                lights_at(level)
                ids = (next(draws).to(device) if pinned is None else
                       torch.full(shape, pinned[level], device=device, dtype=torch.long))
                readout = tick(None if bypass else self.blocks, ids.masked_fill(~awake, -1))
            if level < prefix:
                continue  # no prefix loss, graph or retained trace; x and h are now detached
            if level + 1 == passes:
                tail = lights_at(passes)  # gap after the last compressed block
                if tail is not None:
                    readout = tail
            logp, soft = readout
            sq_norm = (h - soft).square().sum(-1)
            consistency = (sq_norm * cons_mask).sum() / valid.sum().clamp_min(1)
            after = awake
            if not self.training:
                if prev is not None and epsilon > 0:
                    after = next_awake(awake, writable, prev, logp, epsilon, eta)
                prev = logp
            yield Pass(h, logp, consistency, awake, after)
            awake = after
            if not self.training and not awake.any():
                break


def target_at(target, level):
    """A static task target, or the post-state at this absolute tick (HALT is absorbing)."""
    if isinstance(target, Supervision):
        return target.at(level)
    return target if target.ndim == 2 else target[min(level, len(target)-1)]


def objective(trace, target, weight, *, first_level=0, final_only=False):
    """Mean CE on supervised ticks; consistency still covers the whole differentiable suffix."""
    if isinstance(target, Supervision):
        ce, consistency = target.reduce([pass_stats(s.logp, target.at(t), s.consistency)
                                         for t, s in enumerate(trace, first_level)], final_only)
        return ce + weight * consistency, ce, consistency
    supervised = trace[-1:] if final_only else trace
    start = first_level + len(trace) - len(supervised)
    ce = torch.stack([F.nll_loss(s.logp.transpose(1, 2), target_at(target, i), ignore_index=-100)
                      for i, s in enumerate(supervised, start)]).mean()
    consistency = torch.stack([s.consistency for s in trace]).mean()
    return ce + weight * consistency, ce, consistency
