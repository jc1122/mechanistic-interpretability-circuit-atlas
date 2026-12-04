"""Evaluation only. Independent wire interpreters for *every writable slot* of the parsers.
Two-hot table keys are sets of the top two IDs, not an arbitrary tie-broken argmax. No state,
phase, key or label from this file enters the LFC. Through 4x need, without halting.
"""
import numpy as np
import torch

from .general_chase import Schedule
from . import general_tables as table
from ... import gate, mixture, tasks as T, vocab as V
from ...trainer import tensors


def expected(name, p, k, gold, passes, sched):
    """[pass, writable column, 2]. The second label is -1 except at a two-hot write."""
    w = gold[k >= 2]
    ns = int((k == 2).sum())
    out = np.empty((passes, len(w), 2), dtype=int)
    out[:, :, 0], out[:, :, 1] = w, -1
    p = list(p[k == 1])
    if name in table.ALPHA:
        alphabet = table.ALPHA[name]
        arity = len(w) + 2
        qa, qb = p[-3:-1]
        record = next(i for i, j in enumerate(range(1, p.index(V.GET), arity)) if p[j:j+2] == [qa, qb])
        a, b = (table.A4, table.B4) if arity == 4 else (table.A3, table.B3)
        out[0] = [a[alphabet.index(qa)], b[alphabet.index(qb)]]
        out[1, :, 0] = [table.RHO[(1+j) if arity == 4 else 0][record] for j in range(len(w))]
    elif name == 'chase':
        field = (len(w)-ns)//4
        cut = p.index(V.GET)
        def pairs(xs):
            v = np.asarray(xs).reshape(-1, 2, field) - V.DIGITS.start
            return v @ (10**np.arange(field)[::-1])
        records = pairs(p[1:cut])
        index = {x:r for r, (x, y) in enumerate(records)}
        ids = dict(zip(sched.states, sched.ids))
        for t in range(passes):
            out[t, :ns, 0] = sched.clocks[min(t, len(sched.clocks)-1)]
        for q, (x, h) in enumerate(pairs(p[cut+1:-1])):
            slots = slice(ns+q*field, ns+(q+1)*field)
            out[0, slots, 0] = sched.starts[len(index), q]
            out[1, slots, 0] = ids[x, h]
            for i in range(h):
                r = index[x]
                out[2+2*i, slots, 0] = ids[r, h]
                x = records[r, 1]
                if i+1 < h:
                    out[3+2*i, slots, 0] = ids[x, h]
    elif name == 'count':
        out[0, :, 0] = V.THOUGHT[p[2:-3].count(p[-2])]
    elif name == 'bind':
        keys = p[2:p.index(V.GET):2]
        out[0, 0, 0] = V.THOUGHT[p[-2]-V.DIGITS.start]
        out[1, 0, 0] = V.THOUGHT[32+max(j for j, x in enumerate(keys) if x == p[-2])]
    elif name == 'dyck':
        states = dict(zip(((d, l, z) for d in (-1, 1) for l in range(1, 32) for z in range(2-l%2, 7, 2)), V.THOUGHT))
        signs = [1 if t in V.OPENS else -1 for t in p[2:-1]]
        for i, d in enumerate(signs):
            z, l = 1, 1
            while z:
                out[l-1, 2*i:2*i+2, 0] = states[d, l, z]
                z += d*signs[i+d*l]
                l += 1
    elif name not in ('copy', 'reverse', 'sort'):
        raise ValueError(f'no reference for {name}')
    return out


@torch.inference_mode()
def check(model, names, rows, batch_size=16):
    sched = Schedule(table.TAU_IDS)
    results = {}
    for name in names:
        if name == 'isa':
            continue
        for split in ('val', 'ood'):
            src = mixture.Source(V, T, None, split)
            for key, batch, _ in gate.val_bins(src, name, 256, rows):
                passes = 4*T.pass_need(name, key)
                valid = batch['kind'][0] >= 2
                ref = np.stack([expected(name, p, k, g, passes, sched) for p,k,g in
                                zip(*(batch[s] for s in ('tokens', 'kind', 'target')), strict=True)], 1)
                bad, min_gap, min_mass = 0, np.inf, 1.
                for i in range(0, rows, batch_size):
                    sl = slice(i,i+batch_size)
                    x, k, _ = tensors({s: batch[s][sl] for s in ('tokens', 'kind', 'target')}, model.config, 'cpu')
                    for t, st in enumerate(model(x, k, passes=passes, extrapolate=passes>model.config.depth,
                                                 epsilon=0., eta=0., temperature=1., stream=True)):
                        lp, ids = st.logp[:,valid].topk(3, dim=-1)
                        lp, ids, y = lp.numpy(), ids.numpy(), ref[t,sl]
                        pair = y[:,:,1] >= 0
                        ok = np.where(pair, (np.sort(ids[:,:,:2]) == np.sort(y)).all(-1), ids[:,:,0] == y[:,:,0])
                        bad += int((~ok).sum())
                        min_gap = min(min_gap, float(np.where(pair, lp[:,:,1]-lp[:,:,2], lp[:,:,0]-lp[:,:,1]).min()))
                        if pair.any():
                            min_mass = min(min_mass, float(np.exp(lp[:,:,1][pair]).min()))
                results[f'{name}/{split}/{key}'] = dict(bad=bad, slot_reads=rows*passes*int(valid.sum()),
                                                         min_gap=round(min_gap,3), min_top2_mass=min_mass if min_mass<1 else None)
    return results
