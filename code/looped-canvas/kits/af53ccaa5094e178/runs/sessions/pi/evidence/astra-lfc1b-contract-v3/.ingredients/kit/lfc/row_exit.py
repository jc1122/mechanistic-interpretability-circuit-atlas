"""Opt-in per-example argmax exit. A run of k equal *transitions* needs k+1 model reads.

This is an empirical inference policy, not a proof of a fixed point: feedback is SOFT.
No target, task, pass_need, step index, or Python interpreter enters the decision.
"""
import torch

from .measure import SkillReadout as Unhalted
from .model import LFC, rotary_table, routed
from . import status_wire


def active_ticks(x, args, batched, step, writable, passes, k, emit, *, done=False):
    """Gather every batch-dependent input when the live set shrinks. Hold readouts, not compute.

    emit(offset, [chunk,B,L]) consumes a borrowed view before the next tick.
    Return first halt pass (1-based; passes+1 = no event). Never compare MASK init to pass 1.
    """
    b = len(x)
    rows = torch.arange(b, device=x.device)
    stops = torch.full_like(rows, passes+1)
    streak = torch.zeros_like(rows)
    prev = held = None
    for t in range(passes):
        x, ids = step(x, *args)
        if held is None:
            held = ids.clone()
        else:
            held.index_copy_(0, rows, ids)
        emit(t, held.unsqueeze(0))
        if done:
            fired = ids[:,0] == status_wire.DONE  # first packed writable column is STATUS
        else:
            if prev is None:
                prev = ids.clone()  # a graphed callable's output can be overwritten next time
                continue
            same = ((ids == prev) | ~writable).all(-1)
            streak = torch.where(same, streak+1, 0)
            fired = streak >= k
        keep = (~fired).nonzero().flatten()
        if len(keep) == len(rows):
            prev = ids.clone()
            continue
        stops[rows[fired]] = t+1
        if not len(keep):
            if t+1 < passes:
                emit(t+1, held.expand(passes-t-1, -1, -1))
            break
        x, rows, prev, streak, writable = (v.index_select(0, keep) for v in (x, rows, ids, streak, writable))
        args = tuple(v.index_select(0, keep) if take else v for take, v in zip(batched, args, strict=True))
    return stops


def eager_ids(probe, tokens, kind):
    m, c = probe.model, probe.model.config
    valid, wr = kind != 0, kind >= 2
    pos = m.ends.position(kind)
    x = m.ends.embed(tokens.masked_fill(wr, c.mask).masked_fill(~valid, c.pad)) + pos
    rope = rotary_table(x, c.width//c.heads, c.rope_base) if c.rope == 'on' else None

    def step(x, pos, valid, wr):
        route = torch.where(wr, 0, -1)
        h = x if probe.bypass else routed(m.blocks, x, route, valid, rope)
        lp = m.ends.logp(h, probe.route.temperature)
        soft = lp.exp().to(x.dtype) @ m.ends.embed.weight
        return torch.where(wr[..., None], soft + pos, x), lp.argmax(-1)

    out = tokens.new_empty((probe.passes, *tokens.shape))
    def emit(t, chunk):
        out[t:t+len(chunk)].copy_(chunk)
    probe.last_stop = active_ticks(x, (pos,valid,wr), (pos.ndim != 0,True,True), step,
                                   wr, probe.passes, probe.k, emit, done=probe.use_done)
    return out.cpu().numpy()


def early_engine(engine, probe):
    """Optional Neon v2 adapter. Keep its KV hoist, packing, kernels, scoring and shared caches.
    A row decision is per tick: graph mode replays *one* tick, never an eight-tick chunk.
    """
    from .fast_eval import FastBank1Engine

    class EarlyEngine(FastBank1Engine):
        def _prepare(self, tokens, kind, **kw):
            prep, base, meta = super()._prepare(tokens, kind, **kw)
            if prep is not None:
                self._live = meta.get('w_live')
                self._batch = len(tokens)  # Neon deduplicates uniform kind in bypass mode
            return prep, base, meta

        def _run_ticks(self, mode, xw, invariants, passes, on_chunk):
            raw = self._get_step(mode)
            def step(x, *inv):
                if self.eval_exec != 'graphs':
                    return raw(x, *inv)
                g, bufs = self._get_graph(mode, raw, 1, (x,*inv))
                for dst, src in zip(bufs, (x,*inv), strict=True):
                    dst.copy_(src)
                return g(*bufs)
            batched = [True]*len(invariants)
            if mode == 'contiguous':
                batched[3:] = [False]*(len(invariants)-3)  # shared RoPE [W,1,d/2], NOT [B,...]
            live = self._live if self._live is not None else torch.ones(xw.shape[:2], dtype=torch.bool, device=xw.device)
            probe.last_stop = active_ticks(xw, invariants, batched, step, live, passes, probe.k,
                                           on_chunk, done=probe.use_done).expand(self._batch)

    out = object.__new__(EarlyEngine)
    out.__dict__ = engine.__dict__.copy()
    return out


class SkillReadout(Unhalted):
    """Gate-only adapter: no change to trainer, route sampling, or the stock gate verdict."""
    def __init__(self, model, a, **kw):
        super().__init__(model, a, **kw)
        self.k = getattr(a, 'eval_stable_k', 0)
        self.use_done = getattr(a, 'eval_use_done', False)
        self.has_status = getattr(model.config, 'done_slot', False)
        if self.use_done and (not self.has_status or self.k):
            raise ValueError('--eval-use-done needs a status-slot model, without --eval-stable-k')
        if self.k or self.use_done:
            c = model.config
            if (self.k < 0 or not isinstance(model, LFC) or c.mode != 'language' or
                    c.bank_size != 1 or c.unshuffled or model.lights or 'forward' in vars(model)):
                raise ValueError('stable-k requires K>0 and stock deterministic bank-1 language forward; pass bypass explicitly')
            c.check_passes(self.passes, reuse=self.passes > c.depth)
            if getattr(self, '_fast_engine', None) is not None:
                self._fast_engine = early_engine(self._fast_engine, self)

    def _wire(self, data):
        x,k,y = data
        return (*status_wire.attach(x,k), torch.nn.functional.pad(y,(1,0),value=-100))

    @torch.inference_mode()
    def wire_predictions(self, data, seed):
        if self.has_status:
            data = self._wire(data)
        if not (self.k or self.use_done) or getattr(self, '_fast_engine', None) is not None:
            return super().predictions(data, seed)
        return eager_ids(self, *data[:2])

    def predictions(self, data, seed):
        ids = self.wire_predictions(data, seed)
        return ids[...,1:] if self.has_status else ids

    def score_batch(self, data, seed, **kw):
        # Neon optional: keep its device scoring. STATUS never becomes an answer or ISA register.
        if not self.has_status:
            return super().score_batch(data, seed, **kw)
        ok, trace = super().score_batch(self._wire(data), seed, **kw)
        if trace is not None:
            trace_map, ids, cols, ragged = trace
            if cols is None:
                ix, live = ragged
                if not (live.all() and (ix==ix[:1]).all()):
                    raise ValueError('sampled ISA state requires uniform columns')
                cols = ix[0]
            assert cols[0]==0
            trace = trace_map, ids[...,1:], cols[1:]-1, None
        return ok, trace
