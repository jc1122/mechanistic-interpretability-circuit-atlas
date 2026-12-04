"""Paired, unhalted recovery of *soft feedback*, not tensor IDs passed to model.forward
(which sanitizes them to MASK). Run via stage1b/run.py with the marked C5 source kit.
A probe, never a transition used by a submitted model. See stage1b/GATES.md in the reads tree.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .. import bench, gate, isa, skills, status_wire, tasks, vocab as V
from ..model import rotary_table, routed
from ..stage2 import gate2
from . import checkers, corrupt, quant

K = 2
STATE, WEIGHT, BLUR = 1e-3, 1e-5, .01
GAIN_FLOOR = .95  # upper bound
SINGLETON_MASS = .75  # terminal ABI; the required table two-hot is an intermediate, not a held value


def observe(lp):
    peak, ids = lp.max(-1)
    return ids, ids.masked_fill(peak < np.log(SINGLETON_MASS), V.MASK)  # judge only, never feedback
ROUTES = (1, 2)
DRAWS = (1701, 1702, 1703)
WELLS = ('state', 'weight', 'uniform', 'other', 'gain')
PAYLOAD = '20bb6aab33e7d065ae8f7263cff6e6d4bab3aba52eb77a3b50196d2266066667'
HEADER = '877a7d2fbb56722839fc3eaf4cc21ff13ab69fcf9e6f5a9121c403646fbea97f'
# Same 18 geometries as compact_trace (new recovery draws, NOT its reference trace).
OLD = ('copy/ood/n64', 'reverse/val/n9', 'reverse/ood/n41',
       *(f'{t}/{key}' for t in tasks.TABLE_TASKS for key in ('val/t16','ood/t32')),
       'chase/val/m7/k4', 'chase/val/m10/k6', 'chase/ood/m21/k10',
       'dyck/ood/n32/d6', 'count/ood/n32', 'sort/ood/n32', 'bind/ood/n32',
       'isa/v1/val/s8', 'isa/v2/val/s8')
AXES = ('editdist/val/0x1', 'editdist/val/1x0')
PILOT = (*AXES, 'editdist/val/1x1', 'editdist/val/4x4')
LONG = ('copy/long/n80','reverse/long/n80',*(f'{t}/long/t40' for t in tasks.TABLE_TASKS),
        'chase/long/m31/k14','count/long/n48','sort/long/n48','bind/long/n48','dyck/long/n40/d7',
        'isa/v1/long/s80','isa/v2/long/s80')
DP_LONG = tuple(f'editdist/long/{b}' for b in ('1x40','40x1','8x32','32x8'))


def identity(path):
    with path.open('rb') as f:
        h = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        payload = hashlib.file_digest(f, 'sha256').hexdigest()
    for key in ('config','temperature','train_streams'):
        h['__metadata__'][key] = json.loads(h['__metadata__'][key])
    header = hashlib.sha256(json.dumps(h, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    return dict(file_sha256=gate2.digest(path), payload_sha256=payload, semantic_header_sha256=header)


def long_cases(panel, rows, stream):
    """Extra, predeclared public geometries; stock prompt laws/packers, no registry mutation."""
    for key in (LONG if panel == 'stage1-long' else DP_LONG):
        t, b = key.split('/',1); b = b.split('long/')[1]
        ds = bench.split_seed(f'stage1b/{stream}/{key}','ood'); rng = np.random.default_rng(ds)
        if t == 'editdist':
            mod = gate2.task_module(t); m,n = map(int,b.split('x')); spec = mod.spec(m,n)
            batch = mod.make_batch(t,rows,rng=rng,max_len=spec.length,sizes=[(m,n)],bin_weights={b:1},split='ood')
            need = mod.need(spec)
        elif t == 'isa':
            cfg = isa.Config(length=16,registers=6,max_steps=20,isa_ops=key.split('/')[1])  # 4x OOD: 80 steps, 64 words
            batch = tasks.make_batch(t,rows,rng=rng,max_len=tasks.isa_bin(80,64,6,cfg.isa_ops).length,
                                     bin_weights={b:1},split='ood',isa_config=cfg)
            need = 4*80
        else:
            if t in ('copy','reverse'):
                dims = 80,0,83,0,96
            elif t in tasks.TABLE_TASKS:
                na = 2 if t=='add_table' else 1; dims = 40,0,40*(2+na)+5,0,na
            else:
                dims = {'chase':(31,14,3+2*(2*31+8),13,8),'count':(48,0,53,0,2),'sort':(48,0,51,0,48),
                        'bind':(48,0,101,0,1),'dyck':(40,7,43,0,80)}[t]
            spec = tasks._Bin(b,*dims)
            key_seed = int(rng.integers(1<<63,dtype=np.uint64))
            counters = list(range(1,rows+1))
            prompts = [tasks._DRAW[t](spec,tasks._stream(t,key_seed,r)) for r in counters]
            batch = tasks._pack(t,spec,prompts,dict(bin=b,task=t,seed=key_seed,row_counters=counters),spec.length,None)
            need = tasks.pass_need(t,b)
        yield key,batch,need,ds


def cases(panel, rows, stream, bars):
    if panel.endswith('-long'):
        yield from long_cases(panel,rows,stream)
        return
    if panel == 'stage1':
        for key in OLD:
            task, rest = key.split('/', 1)
            opts = {}
            if task == 'isa':
                version, rest = rest.split('/', 1)
                opts['isa_config'] = isa.Config(length=16, registers=6, max_steps=16, isa_ops=version)
            split, b = rest.split('/', 1)
            ds = bench.split_seed(f'stage1b/{stream}/{key}', split)
            length = tasks.bin_lengths(task, split=split, **opts)[b]
            batch = tasks.make_batch(task, rows, split=split, rng=np.random.default_rng(ds), max_len=length,
                                    bin_weights={b: 1}, **opts)
            yield key, batch, tasks.pass_need(task, b), ds
        return
    a = SimpleNamespace(tasks=['editdist'], bin=None, rows_per_bin=rows)
    yield from (row for row in gate2.new_cases(a, bars, stream) if panel != 'pilot' or row[0] in PILOT)
    mod = gate2.task_module('editdist')
    for key in AXES:
        _, split, b = key.split('/')
        ds = bench.split_seed(f'stage1b/{stream}/{key}', split)
        batch = mod.make_batch('editdist', rows, split=split, rng=np.random.default_rng(ds),
                               max_len=mod.bin_lengths(split=split)[b], bin_weights={b: 1})
        yield key, batch, mod.need(b), ds


@contextmanager
def mid_noise(block, sigma, gen):
    if not sigma:
        yield
        return
    # Perturb the actual residual (both skip and MLPNorm see it), not only LN's input.
    if 'feedforward' in vars(block):
        raise ValueError('unsupported custom instance feedforward')
    ff = block.feedforward
    block.feedforward = lambda y: ff(corrupt.gaussian(y, sigma, gen))
    try:
        yield
    finally:
        del block.feedforward


def generator(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


class Wire:
    """Stock bank-1 tick, all writers active, no draft/address/clock oracle. No labels."""
    def __init__(self, model, tokens, kind):
        self.model = model
        c = model.config
        if (len(model.blocks) != 1 or not c.loop_bank or c.unshuffled or model.lights or not c.done_slot
                or model.training):
            raise ValueError('recovery v1 requires a marked, reusable, eval-mode bank of one')
        self.tok, self.k = status_wire.attach(tokens, kind)
        self.wr, self.valid = self.k >= 2, self.k != 0
        self.pos = model.ends.position(self.k)
        self.init_ids = self.tok.masked_fill(self.wr, c.mask).masked_fill(~self.valid, c.pad)
        self.x0 = model.ends.embed(self.init_ids) + self.pos
        self.rope = rotary_table(self.x0, c.width//c.heads, c.rope_base) if c.rope == 'on' else None
        self.device = self.x0.device

    def tick(self, x, route, *, skip=False, noise=None, gens=None, rival=None, factor=1.):
        m = self.model
        z = x
        if noise == 'state':
            z = torch.where(self.valid[...,None], corrupt.gaussian(x, STATE*factor, gens[0]), x)
        elif noise in ('uniform','other'):
            e = m.ends.embed.weight.mean(0) if noise == 'uniform' else m.ends.embed(rival)
            z = torch.where(self.valid[...,None], corrupt.mix_embedding(x, self.pos, e, BLUR*factor), x)
        with mid_noise(m.blocks[0], STATE*factor if noise == 'state' and not skip else 0., gens[1] if gens else None):
            h = z if skip else routed(m.blocks, z, route.to(self.device).masked_fill(~self.wr, -1), self.valid, self.rope)
        if noise == 'state':
            h = torch.where(self.wr[...,None], corrupt.gaussian(h, STATE*factor, gens[2]), h)
        lp = m.ends.logp(h, 1.)
        if not torch.isfinite(lp).all():
            raise FloatingPointError('nonfinite log probability')
        soft = lp.exp().to(x.dtype) @ m.ends.embed.weight
        return torch.where(self.wr[...,None], soft+self.pos, x), lp

    def routes(self, passes, seed):
        return self.model.routes(passes, self.k.shape, 'cpu', generator(seed,'cpu'), 0., None)[1]

    def prepare(self, fault, need, route_seed, seed, offset):
        """Always a normal FREE prefix; conditional normal & skip receive the identical splice.
        The separate blank-to-hold bypass tests removal over the entire solution. Never re-one-hot
        the unselected part of a draft (including the first-pass table two-hot).
        """
        x, ids, codes = self.x0, self.init_ids, self.init_ids
        age = fault.prefix(need)
        for rt in self.routes(age, route_seed):
            x, lp = self.tick(x, rt)
            top, decoded = observe(lp)
            ids = torch.where(self.wr, top, self.init_ids)
            codes = torch.where(self.wr, decoded, self.init_ids)
        new, mask = corrupt.substitute(ids.cpu().numpy(), self.k.cpu().numpy(), fault, seed, offset=offset)
        sel = torch.from_numpy(mask).to(self.device)
        hard = self.model.ends.embed(torch.from_numpy(new).to(self.device)) + self.pos
        spliced = torch.where(sel[...,None], hard, x)
        observed = np.where(mask,new,codes.cpu().numpy())
        return corrupt.pulse(spliced,self.wr,fault.state_radius,seed,offset), new, observed, mask


class Judge:
    """Observations only. Grounded invalidity is the descendant closure of broken factors.
    A lucky exact hit is never recovery: count stable suffixes. Monitor AFTER each tick.
    """
    def __init__(self, specs, kind, gold, ids0, deadline, hold, reads=()):
        self.kind, self.gold, self.specs = kind, gold, specs
        self.cols = np.flatnonzero(kind[0] >= 2)
        if not (kind == kind[:1]).all() or not (kind == 3).any(1).all():
            raise ValueError('expected a uniform bin and nonempty answers')
        self.deadline, self.hold, self.n = deadline, hold, len(kind)
        self.clocks = dict(zip(reads,('room_hits','hold_hits')))
        self.clock_hits = {}
        self.last = {s: np.zeros(self.n, int) for s in ('answer','floor','ready')}
        self.faults = {s: np.zeros(self.n, bool) for s in ('local_rise','ground_rise','changed_good','changed_supported','false_done','no_done','bad_status')}
        self.old = self.read(ids0)[1:]
        self.initial_invalid = (~self.old[1]).sum(1).tolist()
        self.first = None
        self.t = 0

    def read(self, ids, decoded=None):
        writable = (ids if decoded is None else decoded)[:,1:][:,self.cols]
        v = [s.check(w) for s, w in zip(self.specs, writable, strict=True)]
        return (skills.whole_answers(ids[:,1:] == self.gold, self.kind), np.array([s.local for s in v]),
                np.array([s.grounded for s in v]), writable)

    def add(self, t, ids, decoded=None):
        if self.t+1 != t or t > self.hold:
            raise ValueError('missing or surplus pass')
        self.t = t
        answer, local, good, codes = self.read(ids,decoded)
        monitor = (ids if decoded is None else decoded)[:,0]
        floor, done = good.all(1), ids[:,0] == status_wire.DONE
        if (floor & ~answer).any():
            raise ValueError('checker floor admits wrong answer')
        ready = floor & answer & (monitor == status_wire.DONE)
        if t in self.clocks:
            self.clock_hits[self.clocks[t]] = int(answer.sum())
        for key, ok in [('answer',answer), ('floor',floor), ('ready',ready)]:
            self.last[key][~ok] = t
        l0, g0, c0 = self.old
        # Count per-row events; initial externally injected faults themselves are exempt.
        moved = np.asarray([any(s.rules[j].accepts(old[j],*s.floor_parents[j]) for j in np.flatnonzero(old != new))
                            for s,old,new in zip(self.specs,c0,codes,strict=True)])
        for key, flag in [('changed_supported',moved), ('local_rise',local.sum(1)<l0.sum(1)), ('ground_rise',good.sum(1)<g0.sum(1)),
                          ('changed_good',(g0 & (~good | (codes != c0))).any(1)),
                          ('false_done',done & ~floor), ('no_done',~done & floor),
                          ('bad_status',~np.isin(monitor, (V.EMPTY, status_wire.DONE)))]:
            self.faults[key] |= flag
        self.old = local, good, codes
        if t >= self.deadline and self.first is None and not ready.all():
            r = int(np.flatnonzero(~ready)[0]); ans = self.kind[r] == 3
            self.first = dict(t=t, row=r, got=ids[r,1:][ans].tolist(), gold=self.gold[r,ans].tolist(),
                              invalid=int((~good[r]).sum()), status=int(ids[r,0]))

    def result(self):
        if self.t != self.hold:
            raise ValueError('truncated recovery trajectory')
        out = {k+'_suffix': int((v < self.deadline).sum()) for k,v in self.last.items()}
        out.update(n=self.n, **self.clock_hits, **{k:int(v.sum()) for k,v in self.faults.items()})
        out['pass_rows'] = int(((self.last['ready'] < self.deadline) & ~np.logical_or.reduce(list(self.faults.values()))).sum())
        suffix = self.last['ready']+1
        return out, (int(suffix.max()) if max(suffix) <= self.hold else None), self.first


def noise_gens(seed, device):
    return [generator(corrupt.seed_for(seed, tag), device) for tag in ('entry','mid','late','blur')]


def collect(wire, specs, kind, gold, x, ids0, codes0, need, route_seed, seed, skip, noise=None, factor=1.):
    deadline = need+K
    reads = gate.ReadClock(tasks.ISA_PASSES,4,True).reads(need)
    hold = max(reads[1], deadline+4)
    judge = Judge(specs, kind, gold, codes0, deadline, hold, reads)
    gens = noise_gens(seed, wire.device)
    # Blur rival differs from incumbent. Fixed keys use their actual input ID, not their readout.
    ids = torch.where(wire.wr, torch.as_tensor(ids0, device=wire.device), wire.init_ids)
    for t, rt in enumerate(wire.routes(hold, route_seed), 1):
        rival = None
        if noise == 'other':
            rival = (ids + torch.randint(1,V.size(),ids.shape,device=wire.device,generator=gens[3])) % V.size()
        x, lp = wire.tick(x, rt, skip=skip, noise=noise, gens=gens, rival=rival, factor=factor)
        pred, codes = observe(lp)
        ids = torch.where(wire.wr, pred, wire.init_ids)
        judge.add(t, pred.cpu().numpy(),codes.cpu().numpy())
    return judge.result()


def gain(wire, specs, kind, gold, need, route_seed, seed, offset, factor=1.):
    """Finite-difference feedback gain at a VALID held draft; absence is a fail, not gain=0.
    Probes all present roles separately. Max row-RMS / max row-RMS over writable token content
    (one common scale cancels). No fresh innovation or change of route on the response pass.
    """
    x, ids, codes, _ = wire.prepare(corrupt.Fault('held'), need, route_seed, seed, offset)
    check = Judge(specs, kind, gold, codes, 1, 1)
    a, _, good, _ = check.read(ids,codes)
    live = a & good.all(1) & (codes[:,0] == status_wire.DONE)
    rt = next(wire.routes(1,route_seed)); base, clean = wire.tick(x,rt)
    clean_ids = observe(clean)[1].cpu().numpy()
    same = ((clean_ids == codes) | ~wire.wr.cpu().numpy()).all(1)
    worst = None; measured = int(live.sum()); tested = {}
    def magnitude(dx):
        return dx.double().square().mean(-1).sqrt().masked_fill(~wire.wr,0.).amax(1)
    for role in ('answer','scratch','status'):
        fault = corrupt.Fault('held',role,one=True,plausible=True)
        new, where = corrupt.substitute(ids, wire.k.cpu().numpy(), fault, seed, offset=offset)
        if not where.any():
            continue
        dst = wire.model.ends.embed(torch.as_tensor(new, device=x.device))
        sel = torch.as_tensor(where,device=x.device)
        probes = [('rival',torch.where(sel[...,None], corrupt.mix_embedding(x,wire.pos,dst,1e-3*factor), x)),
                  ('rms',corrupt.pulse(x,sel,1e-3*factor,seed,offset))]
        for direction,z in probes:
            den = magnitude(z-x)
            if (den == 0).any():
                raise ValueError('zero length probe; cannot claim contraction')
            y, lp = wire.tick(z, rt)
            same &= ((observe(lp)[1].cpu().numpy() == codes) | ~wire.wr.cpu().numpy()).all(1)
            ratios = (magnitude(y-base)/den).cpu().numpy()
            if not np.isfinite(ratios).all():
                raise ValueError('nonfinite gain')
            m = float(ratios[live].max()) if measured else None
            tested[role+'/'+direction] = m
            if m is not None:
                worst = max(worst or 0.,m)
    return measured, int((live & same).sum()), worst, tested


def add_totals(entry, counts, suffix, first, offset):
    entry['counts'].update(counts)
    if suffix is None or entry['worst_suffix_from'] is None:
        entry['worst_suffix_from'] = None
    else:
        entry['worst_suffix_from'] = max(entry['worst_suffix_from'], suffix)
    if first and 'witness' not in entry:
        entry['witness'] = first | {'row': first['row']+offset}


def load(path, device):
    m = gate2.specialist.load(path, device=device).requires_grad_(False).eval()
    gate.check_vocab(m.config,V)
    if not getattr(m.config, 'done_slot', False) or any(p.dtype != torch.float32 for p in m.parameters()):
        raise ValueError('expected marked FP32 export')
    return m


@torch.inference_mode()
def evaluate(a):
    scenarios = a.conditions or (list(corrupt.PANEL) if a.suite == 'recovery' else list(WELLS))
    expected_cond = set(corrupt.PANEL if a.suite == 'recovery' else WELLS)
    if not scenarios or set(scenarios)-expected_cond or len(scenarios) != len(set(scenarios)):
        raise ValueError('unknown, empty or duplicate conditions')
    deciding = a.grade == 'deciding'
    if a.grade != 'diagnostic' and (not a.sha or a.bin or set(scenarios) != expected_cond
            or tuple(a.route_seeds) != ROUTES or tuple(a.draws) != DRAWS or a.rows < (1024 if deciding else 256)):
        raise ValueError('partial panel, wrong controls, unpinned file or short read')
    if deciding and (a.abi == 'c5' or a.panel == 'pilot'):
        raise ValueError('legacy projection and pilot cannot certify the proof ABI')
    if a.factor != 1. and a.suite != 'wells':
        raise ValueError('factor applies only to the wells grid')
    if min(a.rows,a.batch_size) < 1:
        raise ValueError('require positive row counts')
    info = identity(a.checkpoint)
    if a.sha and a.sha != info['file_sha256']:
        raise ValueError('wrong exported file SHA')
    if a.baseline and (info['payload_sha256'],info['semantic_header_sha256']) != (PAYLOAD, HEADER):
        raise ValueError('not frozen C5+DONE')
    if a.precision != 'fp32' and (a.grade != 'diagnostic' or a.baseline):
        raise ValueError('quantized variants are separate report-only reads')
    model = load(a.checkpoint,a.device)
    quant.project(model,a.precision)
    bars = gate2.pinned_json(a.bars,gate2.BARS_SHA)
    stream = 'deciding' if deciding else 'screen'
    expected = (set(OLD) if a.panel == 'stage1' else set(PILOT) if a.panel == 'pilot' else
                set(LONG) if a.panel == 'stage1-long' else set(DP_LONG) if a.panel == 'editdist-long' else
                {f'editdist/{s}/{b}' for s,bins in bars['new_bins']['editdist'].items() for b in bins} | set(AXES))
    if a.bin:
        if set(a.bin)-expected:
            raise ValueError('undeclared bin')
        expected = set(a.bin)
    report = dict(suite=a.suite, grade=a.grade, panel=a.panel, abi=a.abi, precision=a.precision, rows=a.rows, chunk=a.batch_size,
                  route_seeds=a.route_seeds, draws=a.draws, conditions=scenarios, k=K, device=a.device,
                  factor=a.factor,constants=dict(state_sigma=STATE,weight_sigma=WEIGHT,blur=BLUR,gain_max=GAIN_FLOOR,singleton_mass=SINGLETON_MASS),
                  identity=info, verified_frozen_c5=a.baseline, torch=torch.__version__, threads=torch.get_num_threads(), bins={})
    for key,batch,need,ds in cases(a.panel,a.rows,stream,bars):
        if key not in expected:
            continue
        if key in report['bins'] or batch['kind'].shape[0] != a.rows:
            raise ValueError('duplicate/incomplete case')
        rec = report['bins'][key] = dict(data_seed=ds, batch_key=int(batch['meta']['seed']), need=need,
                                         deadline=need+K, hold=max(4*need,need+K+4), trials={})
        specs = [checkers.compile_row(key.split('/')[0],x,k,abi=a.abi) for x,k in zip(batch['tokens'],batch['kind'],strict=True)]
        for cond in scenarios:
            fault = corrupt.PANEL.get(cond, corrupt.Fault())
            if fault.role == 'scratch' and not (batch['kind'] == 2).any():
                rec['trials'][cond] = {'not_applicable':'zero scratch slots'}
                continue
            for draw in a.draws:
                m = model
                if cond == 'weight':  # fixed tensor draw for ALL batches/ticks/bins/arms of this seed
                    m = load(a.checkpoint,a.device); quant.project(m,a.precision); g = generator(draw,a.device)
                    for _,p in sorted(m.named_parameters()):
                        p.copy_(corrupt.gaussian(p,WEIGHT*a.factor,g,rows=False))
                for route in a.route_seeds:
                    r = rec['trials'][f'{cond}/{draw}/{route}'] = dict(prefix=fault.prefix(need), pulse=fault.state_radius, edits=0)
                    ok = True
                    for i in range(0,a.rows,a.batch_size):
                        sl = slice(i,i+a.batch_size)
                        part = {n: batch[n][sl] for n in ('tokens','kind','target')}
                        x,k,_ = gate.tensors(part,m.config,a.device)
                        wire = Wire(m,x,k)
                        cs = corrupt.seed_for(draw,key,cond)
                        args = specs[sl], part['kind'], part['target']
                        if cond == 'gain':
                            n, stable, val, roles = gain(wire,*args,need,route+i,cs,i,a.factor)
                            r['valid_starts'] = r.get('valid_starts',0)+n
                            r['stayed_in_well'] = r.get('stayed_in_well',0)+stable
                            peaks = r.setdefault('peaks',{})
                            for name, peak in roles.items():
                                if peak is not None:
                                    peaks[name] = max(peaks.get(name,0.),peak)
                            ok &= n == stable == len(k) and val is not None and val <= GAIN_FLOOR
                            continue
                        start, ids, codes, ed = wire.prepare(fault,need,route+i,cs,i)
                        r['edits'] += int(ed.sum())
                        for skip in (False,True):
                            counts,suffix,first = collect(wire,*args,start,ids,codes,need,route+i,corrupt.seed_for(cs,i),skip,
                                                          noise=cond if cond in WELLS else None, factor=a.factor)
                            arm = r.setdefault('skip' if skip else 'normal', dict(counts=Counter(),worst_suffix_from=0))
                            add_totals(arm,counts,suffix,first,i)
                    if cond != 'gain':
                        counts = r['normal']['counts']
                        if counts['n'] != a.rows or r['skip']['counts']['n'] != a.rows:
                            raise ValueError('lost a paired trajectory')
                        ok &= counts['pass_rows'] == a.rows
                        # A skip may legitimately retain already-correct answers in a supplied draft.
                        # Require removal failure from BLANK. Conditional skips do not establish depth.
                        r['skip_at_answer_floor'] = 1000*r['skip']['counts']['answer_suffix'] >= 995*a.rows
                        if fault == corrupt.Fault():
                            ok &= (not r['skip_at_answer_floor'] and
                                   all(counts[t] == a.rows and 1000*r['skip']['counts'][t] < 995*a.rows
                                       for t in ('room_hits','hold_hits')))
                    r['ok'] = bool(ok)
    if set(report['bins']) != expected or not expected:
        raise ValueError('missing recovery bins')
    judged = [r['ok'] for b in report['bins'].values() for r in b['trials'].values() if 'not_applicable' not in r]
    if not judged:
        raise ValueError('no eligible trials')
    ok = all(judged)
    report.update(observed_ok=ok, result=('PASS' if deciding else 'SCREEN' if a.grade == 'screen' else 'DIAGNOSTIC') if ok else 'FAIL')
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path); p.add_argument('--sha'); p.add_argument('--baseline',action='store_true')
    p.add_argument('--suite',choices=('recovery','wells'),default='recovery')
    p.add_argument('--panel',choices=('stage1','pilot','editdist','stage1-long','editdist-long'),default='stage1')
    p.add_argument('--grade',choices=('diagnostic','screen','deciding'),default='diagnostic')
    p.add_argument('--abi',choices=('proof','c5'),default='proof'); p.add_argument('--bin',action='append')
    p.add_argument('--precision',choices=('fp32','row8','ternary'),default='fp32')
    p.add_argument('--factor',type=float,choices=(.1,.3,1.),default=1.,help='wells grid multiplier (common random numbers)')
    p.add_argument('--conditions',nargs='+'); p.add_argument('--rows',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=16); p.add_argument('--route-seeds',nargs='+',type=int,default=list(ROUTES))
    p.add_argument('--draws',nargs='+',type=int,default=list(DRAWS)); p.add_argument('--threads',type=int,default=1)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bars',type=Path,default=gate2.default_bars()); a=p.parse_args(argv)
    if a.out.exists():
        raise FileExistsError(a.out)
    torch.set_num_threads(a.threads)
    if a.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    report = evaluate(a)
    with a.out.open('x') as out:
        json.dump(report,out,separators=(',',':'),allow_nan=False); out.write('\n')
    print(f'{a.grade} {report["result"]}: {a.out}')
    return 0 if report['observed_ok'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
