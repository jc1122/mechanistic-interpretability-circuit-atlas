"""Guarded quantization canary v2, CPU FP32. Weights are fake-quantized on a fresh
reload; the tested export is never edited. Use `stage1b/run.py quant --help`.

Old two-hot microtrace = compatibility ONLY. Proof panels score whole answers,
grounded joint predicates and STATUS on real free drafts at EVERY commitment tick.
Readout planes are exhaustive over outsiders. QK/FC1 planes are named local
witnesses, not a certificate for every mux. Never interpret a grid test as a ball.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .. import gate, isa, status_wire, vocab as V
from ..handbuilt.single import compact_trace as ct
from ..model import rotate
from ..stage2 import gate2
from . import checkers, corrupt

SEEDS = (1701, 1702, 1703)
VARIANTS = ('nearest', 'shift', 'stochastic', 'jitter')
PANELS = ('old', 'stage1', 'stage1-long', 'pilot', 'editdist', 'editdist-long')
VERSION = 'lfc.quant/2'


def row_peak(w):
    """Lower p99 of the NONZERO magnitudes. One max cannot set the scale if n>=2.
    Integer rank = 1+floor(.99*(n-1)) in ascending order. Zeros/padding do
    not change this percentile. A singleton has only one possible scale.
    """
    a = w.abs(); n = (a != 0).sum(-1, keepdim=True)
    rank = ((n-1).clamp_min(0)+99)//100  # zero-indexed from the largest
    k = 1+(w.size(-1)-1+99)//100
    return a.topk(k, dim=-1).values.gather(-1, rank)


def rounded(w, qmax, variant='nearest', gen=None):
    if qmax not in (1, 127) or variant not in VARIANTS or not w.is_floating_point():
        raise ValueError('unsupported grid')
    v = w.reshape(1) if w.ndim == 0 else w
    s = row_peak(v)/qmax
    def rand(shape):
        return torch.rand(shape, dtype=v.dtype, device=v.device, generator=gen)
    if variant == 'jitter':
        s = s * (.9+.2*rand(s.shape))
    z = v/s.masked_fill(s == 0, 1.)
    if variant == 'shift':
        u = rand(v.shape)-.5  # independent for EACH coefficient, including zeros in live rows
        out = s*((z+u).round().clamp(-qmax, qmax)-u)
    elif variant == 'stochastic':
        z = z.clamp(-qmax,qmax); lo = z.floor()
        out = s*(lo+(rand(v.shape)<z-lo))
    else:
        out = s*z.round().clamp(-qmax,qmax)
    return out.reshape_as(w)


@torch.no_grad()
def project(model, mode, variant='nearest', seed=1701):
    if mode not in ('fp32','row8','ternary') or variant not in VARIANTS:
        raise ValueError('unknown quantizer')
    if mode=='fp32': return []
    names = []
    for name,p in sorted(model.named_parameters()):  # incl. ends, LNs, biases and serial rails
        if p.dtype!=torch.float32 or not p.isfinite().all(): raise ValueError('expected finite FP32: '+name)
        gen=torch.Generator(device=p.device).manual_seed(corrupt.seed_for(seed,'weight-grid',name))
        p.copy_(rounded(p,127 if mode=='row8' else 1,variant,gen)); names.append(name)
    if not names: raise ValueError('empty model')
    return names


@contextmanager
def activation8(model, enabled, variant='nearest', seed=1701):
    """Three real state seams incl. residual skips, not just the input to an LN.
    Same family as weight grid but independent named draws, new innovations each tick.
    """
    with ExitStack() as cleanup:
        if enabled:
            if len(model.blocks)!=1: raise ValueError('bank-1 probe')
            b=model.blocks[0]; ff=b.feedforward
            if 'feedforward' in vars(b): raise ValueError('already probing block')
            gs=[torch.Generator(device=next(model.parameters()).device).manual_seed(corrupt.seed_for(seed,'act8',s))
                for s in ('entry','mid','late')]
            def q(x,i): return rounded(x,127,variant,gs[i])
            b.feedforward=lambda y:q(ff(q(y,1)),2); cleanup.callback(delattr,b,'feedforward')
            h=b.register_forward_pre_hook(lambda _,args:(q(args[0],0),*args[1:])); cleanup.callback(h.remove)
        yield


def jobs(stress=True):
    yield 'fp32','nearest',1701,False
    for v in VARIANTS if stress else ('nearest',):
        for seed in SEEDS if v!='nearest' else SEEDS[:1]:
            if stress: yield 'fp32',v,seed,True  # isolate each activation grid
            for q in ('row8','ternary'):
                for act in (False,True) if stress else (False,):
                    yield q,v,seed,act


@dataclass
class Case:
    name: str
    key: int
    offset: int
    b: dict
    need: int
    hold: int
    labels: object             # CPU tensor: STATUS, old slots, 1 or 2 required IDs
    floors: object             # row-wise proof checkers, NOT inputs to the model


def old_labels(name, b, need):
    """Stock compact_trace's referee/recoding on explicitly keyed public prompts.
    In particular ISA has 4*steps need, 16*steps hold. No fixed RNG-42 fixture.
    """
    t=name.split('/')[0]; n=4*need
    rows=zip(b['tokens'],b['kind'],b['target'],strict=True)
    if t=='isa':
        tok=ct.S.Tok(); e=np.stack([ct.S.micro_trace(x,k,tok,n)[0][:,k>=2] for x,k,_ in rows],1)
        e=np.stack([e,np.full_like(e,-1)],-1)
    else:
        schedule=ct.Schedule(ct.TAU_IDS)
        e=np.stack([ct.expected(t,x,k,y,n,schedule) for x,k,y in rows],1)
        if t=='dyck':
            dy=np.array(ct.compact_reads.dyck_states()[0]); z=np.isin(e,V.THOUGHT[:len(dy)])
            e[z]=dy[e[z]-V.THOUGHT.start]
        if t=='count':
            e[1]=e[0].copy()
            for i,(x,k) in enumerate(zip(b['tokens'],b['kind'],strict=True)):
                e[0,i,:,0]=V.THOUGHT[100+int(x[k==1][-2])-V.LETTERS.start]
        if t in ('copy','reverse'):
            w=int(name.rsplit('/n',1)[1]); ids=ct.compact_string.PTR[:w]; e[0,:,:w,0]=ids if t=='copy' else ids[::-1]
    final=np.logical_and.accumulate((e==e[-1:]).all(axis=(-1,-2))[::-1],axis=0)[::-1]
    st=np.where(final,status_wire.DONE,V.EMPTY)
    return torch.from_numpy(np.concatenate([np.stack([st,st*0-1],axis=-1)[:,:,None],e],axis=2))


def cases(panel, rows, grade, chunk, bars, selected=None, draw_key=None):
    from . import recovery as R
    seen=set(); manifest='stage1' if panel=='old' else panel
    declared=(set(R.OLD) if manifest=='stage1' else set(R.LONG) if manifest=='stage1-long' else set(R.PILOT) if manifest=='pilot'
              else set(R.DP_LONG) if manifest=='editdist-long' else {f'editdist/{s}/{b}' for s,bs in bars['new_bins']['editdist'].items() for b in bs}|set(R.AXES))
    if selected and selected not in declared: raise ValueError('unknown bin')
    if grade=='deciding' and not draw_key:
        raise ValueError('supply a fresh post-freeze decision key; never recycle the screen key')
    stream='quant-v2/'+('deciding' if grade=='deciding' else 'screen')+('/'+draw_key if draw_key else '')
    for name,b,need,key in R.cases(manifest,rows,stream,bars):
        if selected and selected!=name: continue
        if name in seen or len(b['kind'])!=rows: raise ValueError('incomplete/duplicate bin')
        seen.add(name)
        for i in range(0,rows,chunk):
            part={k:b[k][i:i+chunk] for k in ('tokens','kind','target')}
            if panel=='old':
                labels=old_labels(name,part,need); floors=None; hold=len(labels)
            else:
                floors=[checkers.compile_row(name.split('/')[0],x,k) for x,k in zip(part['tokens'],part['kind'],strict=True)]
                labels=None; hold=max(4*need,need+R.K+4)
            yield Case(name,int(b['meta']['seed']),i,part,need,hold,labels,floors)
    if seen!=({selected} if selected else declared): raise ValueError('missing bins')


class Minimum:
    def __init__(self): self.fields={}

    def put(self, key, values, where):
        a=values.reshape(-1); value=float(a.min()); n=a.numel()
        if not math.isfinite(value): raise FloatingPointError('nonfinite margin at '+key)
        rec=self.fields.setdefault(key,dict(n=0,min=None,worst=None)); rec['n']+=n
        if rec['min'] is None or value<rec['min']:
            rec.update(min=value,worst=where(int(a.argmin())))


class Planes:
    """Signed RELATIVE L2 distance at the consuming normalized input. Read ALL outsiders,
    not just the second logit. Measure on the quantized reader as well as quantized state.
    A coincident plane or zero reader input has zero, never positive, clearance.
    """
    def __init__(self, m):
        self.u=m.ends.readout.weight.double()
        d=torch.cdist(self.u,self.u,compute_mode='donot_use_mm_for_euclid_dist'); self.inv=d.masked_fill(d==0,1).reciprocal().masked_fill(d==0,0.)

    def measure(self, rec, h, cols, loc, y=None, allow=None):
        z=h.double().reshape(-1,h.size(-1)); z=z/z.norm(dim=1,keepdim=True).clamp_min(1e-300)
        logits=z@self.u.T
        if y is not None:
            ids=y.reshape(-1,2)
            ok=torch.zeros_like(logits,dtype=torch.bool); ok.scatter_(1,ids[:,:1],True)
            pair=ids[:,1]>=0; ok[pair,ids[pair,1]]=True
        else:
            ok=allow; ids=logits.masked_fill(~ok,-torch.inf).argmax(1,keepdim=True)
            # No target is valid under an ungrounded parent. This is a counted
            # floor failure, not a silently perfect margin or a forced reference trace.
            ids=ids.masked_fill(~ok.any(1,keepdim=True),-1)
        for j in range(ids.size(1)):
            at=torch.where(ids[:,j]>=0)[0]
            if not len(at): continue
            g=ids[at,j]; delta=(logits[at,g,None]-logits[at])*self.inv[g]
            delta.masked_fill_(ok[at],torch.inf)
            mins,r=delta.min(1)
            def witness(i):
                row,c=divmod(int(at[i]),len(cols)); return dict(loc,row=loc['offset']+row,col=int(cols[c]),required=int(g[i]),outsider=int(r[i]))
            rec.put('readout',mins,witness)


@contextmanager
def tapped(m):
    """drift.Tap sites plus Q, packed KV and actual FC1 input (after affine LN).
    Hooks OBSERVE the executed eager projections. Never replay quantization with
    an extra RNG draw while measuring a margin.
    """
    b=m.blocks[0]; d={}
    with ExitStack() as s:
        def pre(mod,key): s.callback(mod.register_forward_pre_hook(lambda _,args:d.update({key:args})).remove)
        def post(mod,key): s.callback(mod.register_forward_hook(lambda _,args,v:d.update({key:v})).remove)
        pre(b,'args'); post(b.q,'q'); post(b.kv,'kv'); pre(b.out,'a'); pre(b.mlp[0],'u'); post(b.mlp[0],'z'); post(m.ends.norm,'end')
        yield d


def address(q,k,valid,required):
    """All required keys against all outsiders, in query-plane units after RoPE."""
    g=torch.where(required)[0]; r=torch.where(valid & ~required)[0]; diff=k[g,None]-k[r]
    denom=diff.norm(dim=-1)*q.norm(); val=(diff@q)/denom.masked_fill(denom==0,1.); val.masked_fill_(denom==0,0.)
    i,j=divmod(int(val.argmin()),len(r)); return val[i,j], int(g[i]),int(r[j])


def upstream(m,w,case,t,d,rec,plan,baseline):
    """Semantic table match and ISA digit-init on the C5 ABI. On the proof ABI
    pin a LIVE address and GELU to this compile's own FP32 path (not C5 units).
    The latter is a local drift canary, not a semantic oracle for internal states.
    """
    old=case.labels is not None; task=case.name.split('/')[0]
    if old and not ((task.endswith('_table') and t==2) or (task=='isa' and t==1)): return
    if not old and t not in (1,case.need+2): return
    _,valid,r,c,rope=d['args']; key=(case.name,case.offset,t); b=m.blocks[0]; H=m.config.heads
    if len(r)!=len(d['q']) or w.k.shape[0]!=len(valid) or rope is None: raise ValueError('not the probed eager block')
    co,si=rope; q=rotate(d['q'].view(-1,H,16),co[c],si[c]).double()
    k,v=d['kv'].reshape(*w.k.shape,2,H,16).unbind(2); k=rotate(k,co,si).double(); pool=d['a'][0].view(-1,H,16)
    def record_q(row,j,h,keep,tag):
        val,g,o=address(q[j,h],k[row,:,h],valid[row],keep)
        gap=float(q[j,h]@(k[row,g,h]-k[row,o,h]))/4
        rec.put(tag,val.reshape(1),lambda _:dict(bin=case.name,t=t,row=case.offset+row,col=int(c[j]),head=h,required_key=g,outsider_key=o,gap_nats=gap))
    def record_z(row,j,units,sign,tag):
        a=b.mlp[0].weight[units].double().norm(dim=-1)*d['u'][0][j].double().norm()
        z=d['z'][j,units].double()*sign
        # A dead feature carries no positive clearance. Include the sign of a
        # constant bias (no finite input-plane distance): report conservatively 0.
        z=(z/a.masked_fill(a==0,1.)).masked_fill(a==0,0.)
        rec.put(tag,z,lambda i:dict(bin=case.name,t=t,row=case.offset+row,col=int(c[j]),unit=int(units[i]),desired_sign=int(sign[i]),pre_gelu=float(d['z'][j,units[i]])))
    for row in range(len(valid)):
        if old and task=='isa':
            prog=isa.decode(case.b['tokens'][row,case.b['kind'][row]==1].tolist()); slots=torch.where((r==row)&(w.k[r,c]==2))[0]
            # First fourteen inherited init units: 0:4 control, 4:14 one-of-ten digits.
            u=torch.arange(4,14)
            for j,digit in zip(slots[:len(prog.regs)],prog.regs,strict=True):
                record_z(row,j,u,torch.where(u==4+digit,1,-1),'mlp/isa.init')
        elif old:
            cut=int(torch.where(w.tok[row]==V.GET)[0][0]); stride=4 if task=='add_table' else 3
            for j in torch.where((r==row)&(w.k[r,c]==3))[0]:
                for side in (0,1):
                    pos=torch.arange(2+side,cut,stride); keep=torch.zeros_like(valid[row]); keep[pos]=w.tok[row,pos]==w.tok[row,cut+1+side]
                    for h in (13+2*side,14+2*side): record_q(row,j,h,keep,'qk/'+task)
        else:
            # Predeclared probe row (first answer); select reference head by norm of
            # its non-uniform V write, not by its largest or smallest QK gap. Probe
            # the full clean high-score group (within 1 nat of best): avoid testing
            # arbitrary tie ordering inside a pooled class. Record non-comparable
            # cases explicitly via the coverage check in the report.
            j=int(torch.where((r==row)&(w.k[r,c]==3))[0][0]); pk=(*key,row)
            if baseline:
                z=d['z'][j]; effect=torch.nn.functional.gelu(z).abs()*b.mlp[2].weight.norm(dim=0)
                active=(z>0)&(b.mlp[0].weight.norm(dim=1)>0)&(effect>0)
                unit=int(effect.masked_fill(~active,-1).argmax()) if active.any() else None
                score=torch.einsum('hd,lhd->hl',q[j],k[row])/4
                keep=((score>=score[:,valid[row]].amax(1,keepdim=True)-1.) & valid[row]); viable=(valid[row] & ~keep).any(-1)
                values=pool[j]-v[row,valid[row]].mean(0)
                strength=torch.einsum('ohd,hd->ho',b.out.weight.view(-1,H,16),values).norm(dim=1)
                viable &= strength>0; head=int(strength.masked_fill(~viable,-1.).argmax()) if viable.any() else None
                plan[pk]=(unit,head,keep[head].clone() if head is not None else None)
            unit,head,keep=plan[pk]
            if unit is not None: record_z(row,j,[unit],torch.ones(1),'mlp/live')
            if head is not None: record_q(row,j,head,keep,'qk/live')


class ProofRead:
    def __init__(self, case, cols):
        self.fs=case.floors; self.na=self.fs[0].na; self.gold=torch.tensor(case.b['target'][case.b['kind']==3].reshape(len(self.fs),self.na))
        self.cols=cols; self.cache={}; self.last=[None]*len(self.fs); self.last_done=[False]*len(self.fs)

    def inspect(self, lp, margins):
        from .recovery import observe
        top,code=observe(lp); answer=(top[:,-self.na:]!=self.gold).any(1)
        counts=Counter(answer_bad=int(answer.sum()),row_reads=len(top),cells=code.numel(),
                       status_bad=int((code[:,0]!=status_wire.DONE).sum()),status=len(top))
        masks=[]
        for i,(f,p) in enumerate(zip(self.fs,code[:,1:].tolist(),strict=True)):
            # Reuse a verdict/allowed sets only on an identical candidate payload.
            last=self.last[i]
            # STATUS asserts a post-tick fixed point. Two different valid
            # witnesses are both legal; a DONE canvas cycling between them isn't.
            counts['unstable_done']+=int(self.last_done[i] and (p!=last[0] or int(code[i,0])!=status_wire.DONE))
            self.last_done[i]=int(code[i,0])==status_wire.DONE
            if last is None or p!=last[0]:
                v=f.check(p); opts=None
                if margins:
                    opts=torch.zeros(len(p)+1,V.size(),dtype=torch.bool); opts[0,status_wire.DONE]=True
                    for j,rule in enumerate(f.rules):
                        if j>=f.ns: opts[j+1,self.gold[i,j-f.ns]]=True; continue # unique point, even when certificate broken
                        if rule.literal is not None: opts[j+1,rule.literal]=True; continue
                        if not all(v.grounded[k] for k in rule.parents): continue # no floor certification by a local argmax
                        parents=tuple(p[k] for k in rule.parents); cache_key=(i,j,parents)
                        if cache_key not in self.cache:
                            self.cache[cache_key]=[x for x in range(V.size()) if rule.accepts(x,*parents)]
                        opts[j+1,self.cache[cache_key]]=True
                last=self.last[i]=(p,v,opts)
            _,v,opts=last
            counts['violations']+=v.violations; counts['floor_bad']+=int(v.violations>0)
            counts['false_done']+=int(top[i,0]==status_wire.DONE and v.violations>0)
            if not v.violations and answer[i]: raise ValueError('checker floor admits wrong answer')
            if margins:
                masks.append(opts); counts['unresolved_margin_sites']+=int((~opts.any(1)).sum())
        counts['bad']=counts['violations']+counts['status_bad']
        return counts, torch.cat(masks) if masks else None


def old_counts(lp,y):
    pair=y[...,1]>=0; ids=lp.topk(2,-1).indices
    ok=torch.where(pair,(ids.sort(-1).values==y.sort(-1).values).all(-1),ids[...,0]==y[...,0]); ok[:,0]=lp[:,0].argmax(-1)==y[:,0,0]; error=~ok
    return Counter(old=ok[:,1:].numel(),bad=int(error[:,1:].sum()),status=len(ok),status_bad=int(error[:,0].sum()))


@torch.inference_mode()
def evaluate(m, deck, *, variant='nearest', seed=1701, act=False, noise=None, scale=0.,
             early=False, plan=None, baseline=False, clean=None):
    from . import recovery as R
    bins={}; agg=Counter(); minima=Minimum(); planes=None if early else Planes(m)
    if plan is None: plan={}
    for case in deck():
        old=case.labels is not None; x,k,_=gate.tensors(case.b,m.config,'cpu'); w=R.Wire(m,x,k); cols=torch.where(w.wr[0])[0]
        if not (w.k==w.k[:1]).all(): raise ValueError('nonuniform geometry')
        p=None if old else ProofRead(case,cols); z=w.x0; trial=Counter(); local=Minimum()
        cs=corrupt.seed_for(seed,case.name,case.offset); gs=R.noise_gens(cs,'cpu') if noise=='state' else None
        with activation8(m,act,variant,cs), (tapped(m) if planes else nullcontext(None)) as tap:
            for t,rt in enumerate(w.routes(case.hold,1),1):  # one block => route seeds identical by construction
                z,lp=w.tick(z,rt,noise='state' if gs else None,gens=gs,factor=scale/R.STATE if gs else 1.)
                if planes: upstream(m,w,case,t,tap,local,plan,baseline)
                if not old and t<case.need+2: continue
                lp=lp[:,cols]; loc=dict(bin=case.name,t=t,offset=case.offset)
                if old: y=case.labels[t-1]; counts=old_counts(lp,y); allow=None
                else: counts,allow=p.inspect(lp,planes is not None); y=None
                if early and (counts['bad'] or counts['status_bad'] or counts['answer_bad'] or counts['unstable_done']):
                    return {'exact':False,'first_failure':dict(loc,**counts)}
                trial.update(counts)
                if planes: planes.measure(local,tap['end'][:,cols],cols,loc,y=y,allow=allow)
        if planes:
            # Matched-state causal seam from drift.compare: replay THIS block on the
            # clean residual, incl. fixed context, not on gold/teacher symbols. Run
            # after the free trace, on a separate RNG, so the observer cannot change
            # free feedback. Only brief named prefixes are needed on the legacy ABI.
            times=([2] if case.name.split('/')[0].endswith('_table') else [1] if case.name.startswith('isa/') else []) if old else [1,case.need+2]
            if baseline:
                match={k:v.copy() for k,v in local.fields.items() if k!='readout'}
            elif times:
                if clean is None: raise ValueError('matched-state reads need the FP32 block')
                matched=Minimum(); wc=R.Wire(clean,x,k); zc=wc.x0
                rows,columns=torch.where(wc.wr)
                for t,rt in enumerate(wc.routes(max(times),1),1):
                    if t in times:
                        with activation8(m,act,variant,corrupt.seed_for(cs,'matched',t)), tapped(m) as d:
                            m.blocks[0](zc,wc.valid,rows,columns,wc.rope)
                            upstream(m,wc,case,t,d,matched,plan,False)
                    if t<max(times): zc,_=wc.tick(zc,rt)
                match=matched.fields
            else: match={}
            local.fields.update({'matched/'+k:v for k,v in match.items()})
        agg.update(trial)
        row=bins.setdefault(case.name,dict(data_key=case.key,rows=0,need=case.need,hold=case.hold,counts=Counter(),margins={}))
        row['rows']+=len(k); row['counts'].update(trial)
        for dest in (row['margins'],minima.fields):
            for field,rec in local.fields.items():
                z=dest.setdefault(field,dict(n=0,min=None,worst=None)); z['n']+=rec['n']
                if z['min'] is None or rec['min']<z['min']: z.update(min=rec['min'],worst=rec['worst'])
    if not agg or not bins: raise ValueError('empty panel')
    exact=not (agg['bad'] or agg['status_bad'] or agg['answer_bad'] or agg['unstable_done'])
    if early: return dict(exact=exact,counts=agg)
    fs=minima.fields
    if 'readout' not in fs: raise ValueError('missing readout probe')
    worst=min(fs,key=lambda f:fs[f]['min'])
    return dict(**agg,exact=exact,min_readout_margin=fs['readout']['min'],min_margin=fs[worst]['min'],worst=dict(reader=worst,**fs[worst]['worst']),margins=fs,bins=bins)


def make_deck(panel='old', rows=4, grade='diagnostic', chunk=4, bars=None, selected=None, draw_key=None):
    bars=gate2.pinned_json(bars or gate2.default_bars(),gate2.BARS_SHA)
    def draw(): return cases(panel,rows,grade,chunk,bars,selected,draw_key)
    return list(draw()).__iter__ if rows<=16 else draw


def trace(m, rows=4):
    """Annealing-kit compatibility entry; no two-row shortcut."""
    return evaluate(m,make_deck(rows=rows),baseline=True)


def new_canary(m,panel,rows=4):
    if panel=='old' or panel not in PANELS: raise ValueError('expected proof panel')
    return evaluate(m,make_deck(panel,rows),baseline=True)


def digest(path): return gate2.digest(Path(path))


def file_identity(path):
    """Same payload/semantic-header convention as recovery.identity, including
    genuine hand compiles with NO training streams (ck.save omits that field).
    R.load/ck.load separately verify the tensor shapes, dtype and ends pin.
    """
    with Path(path).open('rb') as f:
        h=json.loads(f.read(int.from_bytes(f.read(8),'little'))); payload=hashlib.file_digest(f,'sha256').hexdigest()
    meta=h['__metadata__']; meta.setdefault('train_streams','[]')
    for key in ('config','temperature','train_streams'): meta[key]=json.loads(meta[key])
    header=hashlib.sha256(json.dumps(h,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(file_sha256=digest(path),payload_sha256=payload,semantic_header_sha256=header)


@torch.inference_mode()
def gaussian_brackets(clean,load,deck):
    """Every lower endpoint passes ALL 3 fixed directions on the same panel. A
    counterexample prefix suffices for the upper endpoint. Same row chunk/keys as Q.
    Test the requested floors explicitly even if a coarser scale bracket also fails.
    """
    origin=evaluate(clean,deck,early=True); trials=[]; out={'origin':origin,'trials':trials}
    for axis,floor in [('state',1e-3),('weight',1e-5)]:
        if not origin['exact']:
            out[axis]=dict(lo=None,hi=0.,floor_ok=False,reason='invalid FP32 origin'); continue
        def test(scale):
            for seed in SEEDS:
                m=clean
                if axis=='weight':
                    m=load()
                    for name,v in sorted(m.named_parameters()):
                        gen=torch.Generator().manual_seed(corrupt.seed_for(seed,'gaussian',name))
                        v.copy_(corrupt.gaussian(v,scale,gen,rows=False))
                result=evaluate(m,deck,early=True,noise=axis,seed=seed,scale=scale)
                trials.append(dict(axis=axis,scale=scale,seed=seed,**result))
                if not result['exact']: return False
            return True
        if test(floor): out[axis]=dict(lo=floor,hi=None,floor_ok=True); continue
        rail=getattr(clean.config,'port_skip',False)
        start=({'state':1e-6,'weight':1e-7} if rail else {'state':1e-11,'weight':1e-13})[axis]
        lo,hi=0.,floor; level=start
        for _ in range(14):
            if test(level):
                lo=level
                if hi<floor or level*4>=hi: break
                level*=4
            else:
                hi=level
                if lo: break
                level/=4
        out[axis]=dict(lo=lo,hi=hi,floor_ok=False)
    return out


def compare(r,ref):
    # Fixed denominators: report absolute distances, relative to this FP32
    # export per reader, AND the ratio of minima. No ratio from a lost origin.
    if set(ref['margins'])!=set(r['margins']): raise ValueError('different reader coverage')
    r['retained_by_reader']={k:(x['min']/ref['margins'][k]['min'] if ref['margins'][k]['min']>0 else None) for k,x in r['margins'].items()}
    r['retained']=r['min_margin']/ref['min_margin'] if ref['min_margin']>0 else None
    r['min_reader_retained']=min(r['retained_by_reader'].values()) if None not in r['retained_by_reader'].values() else None
    if r['bins'].keys()!=ref['bins'].keys(): raise ValueError('different FP32 bins')
    per_bin=[]
    for name,b in r['bins'].items():
        prior=ref['bins'][name]
        if b['data_key']!=prior['data_key'] or b['margins'].keys()!=prior['margins'].keys(): raise ValueError('unmatched FP32 bin')
        for k,v in b['margins'].items():
            denom=prior['margins'][k]['min']; ratio=v['min']/denom if denom>0 else None
            v['retained']=ratio; per_bin.append(ratio)
    r['min_bin_reader_retained']=min(per_bin) if None not in per_bin else None


def trend(prior, now, shrink=.01):
    """All cells, same keys/budget/grid and ABI. Compare ABSOLUTE margins against
    the pinned previous export, never two ratios with different FP32 denominators.
    A lone shrink holds promotion for an independent repeat; 2 matched seeds in
    one family corroborate it. An error increase always triggers rehearsal.
    """
    if not 0<=shrink<1: raise ValueError('relative shrink tolerance must be in [0,1)')
    def recipe(r): return {k:v for k,v in r['signature'].items() if k not in ('header','payload')}
    if recipe(prior)!=recipe(now) or prior['config']!=now['config'] or not all(r['complete_grid'] for r in (prior,now)):
        raise ValueError('need two complete matched grids at the same width, scorer, key and precision')
    if prior['results'].keys()!=now['results'].keys(): raise ValueError('mismatched grids')
    errors=[]; drops={}; counts=Counter()
    for key,r in now['results'].items():
        q,v,s,*act=key.split('/'); before=prior['results'][key]['bins']
        if r['bins'].keys()!=before.keys(): raise ValueError('unmatched bins')
        for name,new in r['bins'].items():
            old=before[name]
            if any(new[k]!=old[k] for k in ('rows','need','hold','data_key')) or new['margins'].keys()!=old['margins'].keys():
                raise ValueError('unmatched readers or fixture')
            for k in ('bad','status_bad','floor_bad','answer_bad','false_done','unstable_done','violations'):
                delta=new['counts'].get(k,0)-old['counts'].get(k,0)
                if delta>0: errors.append([key,name,k,delta])
            for k,z in new['margins'].items():
                a=old['margins'][k]['min']; b=z['min']
                if b < (a*(1-shrink) if a>0 else a):
                    event='/'.join([q,v,*act,name,k]); drops.setdefault(event,[]).append([s,a,b]); counts[event]+=1
    verdict='REHEARSE' if errors or any(n>=2 for n in counts.values()) else 'HOLD_AND_REPEAT' if drops else 'NO_ALARM'
    return dict(result=verdict,threshold=shrink,errors=errors,margin_drops=drops)


def main(argv=None):
    from . import recovery as R
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path); p.add_argument('--sha',required=True)
    p.add_argument('--panel',choices=PANELS,default='old'); p.add_argument('--rows',type=int,default=4)
    p.add_argument('--grade',choices=('diagnostic','screen','deciding'),default='diagnostic'); p.add_argument('--batch-size',type=int,default=4)
    grid=p.add_mutually_exclusive_group(); grid.add_argument('--stress',dest='stress',action='store_true',help='full 51 configurations (the default)')
    grid.add_argument('--nearest-only',dest='stress',action='store_false',help='diagnostic only; cannot pass the guarded metric'); p.set_defaults(stress=True)
    p.add_argument('--draw-key',help='public generator nonce. Deciding: generate fresh AFTER pinning export(s); record/replay on matched draws.')
    p.add_argument('--bin',help='diagnostic only'); p.add_argument('--bars',type=Path,default=gate2.default_bars()); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--part',choices=('all','radii','row8','ternary','act8'),default='all',help='partial receipts never qualify')
    p.add_argument('--radii-from',type=Path,help='diagnostic only: reuse a pinned identical-panel bracket receipt'); p.add_argument('--radii-sha')
    p.add_argument('--prior',type=Path,help='pinned accepted receipt for matched all-skill rehearsal alarm'); p.add_argument('--prior-sha')
    p.add_argument('--shrink',type=float,default=.01,help='one-sided alarm vs prior; never changes errors or promotes a failed grid')
    a=p.parse_args(argv); torch.set_num_threads(1)
    if digest(a.checkpoint)!=a.sha or a.out.exists() or a.out.with_suffix('.trials.jsonl').exists(): raise ValueError('wrong artifact or stale output')
    if a.prior and (not a.stress or a.part!='all' or digest(a.prior)!=a.prior_sha): raise ValueError('need --prior-sha and complete matched grid')
    if a.rows<4 or a.batch_size<1: raise ValueError('at least four rows per bin required')
    if a.grade!='diagnostic' and (not a.stress or a.bin or a.rows<(1024 if a.grade=='deciding' else 256) or a.panel=='pilot'):
        raise ValueError('incomplete screen/deciding manifest')
    def load(): return R.load(a.checkpoint,'cpu')
    base=load(); c=base.config
    if any(not p.isfinite().all() for p in base.parameters()) or any(v.is_floating_point() for v in base.buffers()):
        raise ValueError('nonfinite parameter or ungraded floating buffer')
    if not (c.done_slot and c.width==16*c.heads and c.bank_size==1 and not c.tied and c.rope=='on' and not base.lights):
        raise ValueError('unqualified reader/tick geometry')
    torch.set_flush_denormal(False); deck=make_deck(a.panel,a.rows,a.grade,a.batch_size,a.bars,a.bin,a.draw_key)
    # Scope the reusable radius to the tensor bytes, semantic header, all scorer
    # inputs and the numerical backend; a different width does NOT inherit a radius.
    ident=file_identity(a.checkpoint); signature=dict(version=VERSION,payload=ident['payload_sha256'],header=ident['semantic_header_sha256'],
        panel=a.panel,bin=a.bin,grade=a.grade,draw_key=a.draw_key,rows=a.rows,chunk=a.batch_size,torch=torch.__version__,bars=gate2.BARS_SHA,
        cpu_capability=torch.backends.cpu.get_cpu_capability(),threads=torch.get_num_threads(),torch_config=hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        src={mod.__name__:digest(mod.__file__) for mod in (sys.modules[__name__],R,ct,checkers,corrupt,sys.modules['lfc.model'],
              R.tasks,R.bench,isa,ct.S,sys.modules[ct.expected.__module__],gate2,gate2.task_module('editdist'))})
    if a.radii_from:
        if a.grade!='diagnostic' or digest(a.radii_from)!=a.radii_sha: raise ValueError('reuse only a SHA-pinned diagnostic Gaussian receipt')
        prior=json.loads(a.radii_from.read_text()); rad=prior['gaussian']
        if prior['signature']!=signature or not all(k in rad for k in ('origin','state','weight','trials')): raise ValueError('mismatched Gaussian receipt')
    else: rad=gaussian_brackets(base,load,deck)
    print('radii',rad['state'],rad['weight'],flush=True)
    report=dict(checkpoint_sha256=a.sha,old_abi_only=a.panel=='old',panel=a.panel,signature=signature,gaussian=rad,part=a.part,
                config=c.fields(),params=sum(p.numel() for p in base.parameters()),parameter_manifest={n:list(v.shape) for n,v in base.named_parameters()},results={})
    journal=a.out.with_suffix('.trials.jsonl')
    with journal.open('x') as out: out.write(json.dumps({k:v for k,v in report.items() if k!='results'},allow_nan=False)+'\n')
    plan={}; ref=None
    for q,v,s,act in jobs(a.stress):
        if a.part=='radii' or (a.part!='all' and (q!='fp32' or act) and (('act8' if q=='fp32' else q)!=a.part)): continue
        m=load(); project(m,q,v,s); start=time.monotonic(); key=f'{q}/{v}/{s}'+('/act8' if act else '')
        r=evaluate(m,deck,variant=v,seed=s,act=act,plan=plan,baseline=ref is None,clean=base)
        if a.panel=='old' and a.bin is None and (r['old'],r['status'])!=(20316*a.rows,932*a.rows):
            raise ValueError('incomplete old ABI compatibility trace')
        if ref is None: ref=r
        compare(r,ref); r['gaussian']={axis:rad[axis] for axis in ('state','weight')}; report['results'][key]=r
        with journal.open('a') as out: out.write(json.dumps({'grid':key,**r},separators=(',',':'),allow_nan=False)+'\n')
        print(key,'bad/status_bad',r['bad'],r['status_bad'],'min/retained',r['min_margin'],r['retained'],
              'state/weight brackets',[(rad[k]['lo'],rad[k]['hi']) for k in ('state','weight')],round(time.monotonic()-start,1),'s',flush=True)
    # No pass by partial/sharded/compatibility-only read. This command measures Q,
    # not the independent R/W/blank/long gates.
    complete=a.stress and a.part=='all' and len(report['results'])==len(list(jobs()))
    measures=list(report['results'].values()); together=(min((r['min_reader_retained'] for r in measures),default=None)
        if all(r['min_reader_retained'] is not None for r in measures) else None)
    def has_readers(margins): return all(any(k.startswith(prefix) for k in margins) for prefix in ('qk/','mlp/'))
    coverage=bool(ref and has_readers(ref['margins']) and (a.panel=='old' or all(has_readers(v['margins']) for v in ref['bins'].values())))
    by_bin=min((r['min_bin_reader_retained'] for r in measures),default=None) if all(r['min_bin_reader_retained'] is not None for r in measures) else None
    below_target=by_bin is None or by_bin<.5
    report.update(complete_grid=complete,reader_coverage=coverage,worst_reader_retention=together,worst_bin_reader_retention=by_bin,
                  provisional_retention_floor=.5, gaussian_floors=dict(state=1e-3,weight=1e-5),
                  result='FAIL' if not (rad['state']['floor_ok'] and rad['weight']['floor_ok']) or any(not r['exact'] or r['min_margin']<=0 for r in measures) or (complete and below_target)
                  else 'INCOMPLETE' if not (complete and coverage) else 'DIAGNOSTIC' if a.grade=='diagnostic' or a.panel=='old' else 'QUANT-PANEL')
    if a.prior:
        prev=json.loads(a.prior.read_text())
        if a.grade!='diagnostic' and prev['result']!='QUANT-PANEL': raise ValueError('prior did not clear the pinned proof panel')
        report['trend']=trend(prev,report,a.shrink)|dict(prior_sha256=a.prior_sha)
        if report['trend']['result']!='NO_ALARM' and report['result']!='FAIL': report['result']='HOLD'
    with a.out.open('x') as out: json.dump(report,out,separators=(',',':'),allow_nan=False); out.write('\n')
    print(a.grade,report['result'],a.out,flush=True)
    # Diagnostic rc0 means that a measurement landed, NOT that a model passed.
    # A screen/deciding gate can only clear the complete proof panel. The separate
    # R/W/blank/long gates still apply regardless of the rc here.
    return 0 if a.grade=='diagnostic' or report['result']=='QUANT-PANEL' else 2
