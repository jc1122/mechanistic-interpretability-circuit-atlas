"""One stock G1 read + its missing controls. Observe the unhalted IDs before
stripping STATUS. No reimplementation of the verdict, no fast path, no second
normal/ISA pass. Context/labels are for OFFLINE scoring AFTER inference only.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from . import checkpoint, gate, isa, isa_eval, mixture, tasks, vocab as V
from .handbuilt.single import compact_build, compact_done as D, core, general_chase, general_tables, isa_single as S
from .row_exit import SkillReadout
from .status_wire import DONE
from .trainer import tensors

BARS='22279dc20858fb5fbf75a9263240d7c587604ba0ca8ee5417d7679789f5115f6'
PARSERS=(*gate.LEGACY_PARSING,*tasks.LANG_TASKS)


def terminal(skill,x,k,gold):
    """Independent terminal code, not 'whatever token was last'. Never a model input."""
    y=gold.copy()
    if skill=='chase':
        y[k==2]=general_chase.Schedule(general_tables.TAU_IDS).clocks[-1]
    elif skill=='isa':  # includes multi-query recasts
        tk=S.Tok()
        for row in range(len(k)):
            lay=S.Layout2(k[row]); p=isa.decode(x[row,k[row]==1].tolist())
            posts=isa.execute(p,isa.BASE*len(p.code),workspace=lay.v2); z=posts[-1]
            # Scratch IP is latched at the *address* of HALT; IR itself is HL.
            pc=posts[-2].ip if len(posts)>1 else 0
            assert z.ip is None and p.code[pc].op=='HALT' and y[row,lay.ans]==V.DIGITS[z.regs[p.query]]
            y[row,lay.reg]=[tk.D[d] for d in z.regs]; y[row,lay.ip]=tk.I[pc]
            y[row,lay.ir]=tk.S['HL']; y[row,lay.f]=tk.FL[z.flag]
            if lay.v2:
                y[row,lay.mem]=[tk.D[d] for d in z.memory]; y[row,lay.stk]=V.EMPTY
                y[row,lay.stk[:2*len(z.stack):2]]=[tk.I[ip] for ip in z.stack]
    if (y[k>=2]<0).any(): raise ValueError(f'not all terminal cells defined for {skill}')
    return y


def compare(ids,k,target,end,room):
    p=ids[:,:,1:]; mark=ids[:,:,0]; fire=mark==DONE
    if p.shape[1:]!=target.shape or not 1<=room<=len(ids): raise ValueError('bad trajectory shape/clock')
    answer=((p==target)|(k!=3)).all(-1); exact=((p==end)|(k<2)).all(-1)
    settled=np.logical_and.accumulate(exact[::-1],axis=0)[::-1]
    past=np.logical_or.accumulate(fire,axis=0)
    early=(fire & ~settled); late=(~fire & settled); xor=early|late
    n=lambda a:int(a.sum())
    c=Counter(rows=len(k),row_ticks=fire.size,early_ticks=n(early),late_ticks=n(late),early_rows=n(early.any(0)),
        late_rows=n(late.any(0)),xor_rows=n(xor.any(0)),illegal_rows=n(((mark!=V.EMPTY)&~fire).any(0)),
        retracted_rows=n((past&~fire).any(0)),answer_early_rows=n((past&~answer).any(0)),
        fired=n(past[-1]),fired_by_room=n(past[room-1]),wrong_final_canvas=n(~exact[-1]))
    for key,j in [('room',room-1),('hold',-1)]:
        c.update({f'set_{key}':n(fire[j]),f'settled_{key}':n(settled[j]),f'xor_{key}':n(xor[j])})
    return c,np.stack([answer[room-1],answer[-1]],1),xor.any(0)


class Ledger:
    def __init__(self): self.bins={}; self.active=None

    @contextmanager
    def on(self,key,skill,b,reads,q=1):
        if self.active is not None: raise RuntimeError('nested scoring scope')
        self.active=(key,skill,b,tuple(reads),q)
        try: yield
        finally: self.active=None

    def consume(self,ids,data,seed,skip):
        if self.active is None: return # non-judged stock s5/z60 diagnostics
        key,skill,b,reads,q=self.active
        rec=self.bins.setdefault(key,dict(reads=list(reads),queries=q))
        if (len(ids),list(reads),q)!=(reads[1],rec['reads'],rec['queries']): raise ValueError('unpaired clock')
        cell=rec.setdefault('bypass' if skip else 'normal',dict(metrics=Counter(),hits=[],hash=hashlib.sha256(),examples=[]))
        i=cell['metrics']['rows']; x,k,g=(t.detach().cpu().numpy() for t in data)
        sig=cell['hash']; sig.update(np.array([seed,len(x),*reads],dtype='<i8').tobytes())
        for a,name in ((x,'tokens'),(k,'kind'),(g,'target')):
            expected=b[name][i:i+len(x)]
            if not np.array_equal(a,expected): raise ValueError('case attribution failed')
            sig.update(np.ascontiguousarray(a).tobytes())
        c,hits,bad=compare(ids,k,g,terminal(skill,x,k,g),reads[0])
        cell['metrics'].update(c); cell['hits'].append(hits)
        if not skip: cell['examples']+=(i+np.flatnonzero(bad)[:max(0,4-len(cell['examples']))]).tolist()

    def finish(self,n,expected):
        if set(self.bins)!=expected: raise ValueError(f'bin coverage differs: {sorted(set(self.bins)^expected)}')
        ok=True; sums=Counter(); mis=Counter()
        for rec in self.bins.values():
            q=rec['queries']; sha=[]
            for mode in ('normal','bypass'):
                r=rec[mode]; sha.append(r.pop('hash').hexdigest()); c=r.pop('metrics'); r.update(c)
                hits=np.concatenate(r.pop('hits')).reshape(n,q,2).all(1).sum(0)
                if r['rows']!=n*q: raise ValueError('incomplete batch')
                r['problems']=n; r['correct_room'],r['correct_hold']=map(int,hits)
                if mode=='normal':
                    sums.update(c); ok &= not any(r[k] for k in ('early_rows','late_rows','illegal_rows','retracted_rows','wrong_final_canvas','answer_early_rows'))
                    mis['normal_misses_at_room']+=n-r['correct_room']; mis['normal_misses_at_hold']+=n-r['correct_hold']
                    ok &= min(hits)==n
                else:
                    mis['bypass_hits_at_room']+=r['correct_room']; mis['bypass_hits_at_hold']+=r['correct_hold']
                    ok &= max(hits)/n<.995 and r['fired']==0
            if sha[0]!=sha[1]: raise ValueError('different examples, draws or budgets across bypass')
            rec['paired_rows_seed_clock_sha256']=sha[0]
        return bool(ok),dict(sums),dict(mis)


def expected_keys(cfg):
    return ({f'{t}/{s}/{b}' for t in PARSERS for s in ('val','ood') for b in tasks.bin_lengths(t,split=s)} |
            {f'isa/{tag}/{s}/s{n}' for tag in ('v1','v2') for s in ('val','ood') for n,_ in cfg.sizes(s)} |
            {f'recast/{t}' for t in isa_eval.RECAST})


@torch.inference_mode()
def audit(m,a,out):
    cfg=isa.trained_config(m.train_streams); expect=expected_keys(cfg); ledger=Ledger()
    clock=gate.ReadClock.resolve(a,m.train_streams)
    if (clock.margin,clock.isa_clock)!=(4,4) or a.eval_stable_k or a.eval_use_done: raise ValueError('requires full v4 unhalted trajectory')
    if not m.config.done_slot or len(expect)!=204: raise ValueError('wrong model/panel')
    out.mkdir(exist_ok=False,parents=True)
    dump=lambda name,x:(out/name).write_text(json.dumps(x,allow_nan=False)+'\n')
    # Transparent observer: the IDs fed to the real scorer are exactly
    # SkillReadout.predictions on a marked checkpoint, with only STATUS removed.
    class Observe(SkillReadout):
        def predictions(self,data,seed):
            ids=self.wire_predictions(data,seed); ledger.consume(ids,data,seed,self.bypass); return ids[:,:,1:]
    bins,isa_score=gate.val_bins,isa_eval.score
    def watched_bins(src,t,*args,**kw):
        for key,b,info in bins(src,t,*args,**kw):
            if t not in PARSERS: yield key,b,info; continue
            with ledger.on(f'{t}/{src.split}/{key}',t,b,clock.reads(tasks.pass_need(t,key))): yield key,b,info
    def watched_isa(model,opts,b,passes,**kw):
        name=b['meta']['bin']; q=kw.get('queries',1)
        if name in isa_eval.RECAST: key=f'recast/{name}'
        else:
            steps=int(name.removeprefix('s')); split='val' if steps<=cfg.max_steps else 'ood'
            tag='v2' if S.Layout2(b['kind'][0]).v2 else 'v1'; key=f'isa/{tag}/{split}/{name}'
        with ledger.on(key,'isa',b,kw['reads'],q): return isa_score(model,opts,b,passes,**kw)
    with patch.object(gate,'SkillReadout',Observe),patch.object(isa_eval,'SkillReadout',Observe),patch.object(gate,'val_bins',watched_bins),patch.object(isa_eval,'score',watched_isa):
        rep=gate.g1_skills(m,a)
    dump('gate.json',rep); print('stock',rep['status'],len(ledger.bins),'bins',flush=True)
    if len(ledger.bins)!=135: raise ValueError('incomplete stock panel')
    for t in PARSERS:
        for split in ('val','ood'):
            src=mixture.Source(V,tasks,None,split); n=a.rows_per_bin
            # The stock loop numbers langops bins across val + OOD together.
            offset=len(tasks.bin_lengths(t))*n if t in tasks.LANG_TASKS and split=='ood' else 0
            for bi,(key,b,_) in enumerate(bins(src,t,a.max_len,n)):
                name=f'{t}/{split}/{key}'; reads=clock.reads(tasks.pass_need(t,key))
                modes=(True,) if name in ledger.bins else (False,True)
                with ledger.on(name,t,b,reads):
                    for skip in modes:
                        probe=Observe(m,a,passes=reads[-1],compact=True,bypass=skip)
                        for i in range(0,n,a.batch_size):
                            part={k:b[k][i:i+a.batch_size] for k in ('tokens','kind','target')}
                            probe.predictions(tensors(part,m.config,a.device),a.seed+offset+bi*n+i)
    ok,counts,paired=ledger.finish(a.rows_per_bin,expect)
    return dict(ok=ok and rep['status']=='PASS',stock=rep['status'],rows_per_bin=a.rows_per_bin,route_seed=a.seed,
                official_bins=135,supplementary_bins=69,counts=counts,paired=paired,bins=ledger.bins,
                precision=(counts['fired']-counts['early_rows'])/counts['fired'] if counts['fired'] else None,
                recall_by_room=counts['fired_by_room']/counts['rows'])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('net',type=Path); p.add_argument('sha')
    p.add_argument('bars',type=Path); p.add_argument('out',type=Path);p.add_argument('--seed',type=int,required=True,choices=(1,2))
    p.add_argument('--rows',type=int,default=1024,choices=(256,1024));p.add_argument('--batch',type=int,default=32)
    p.add_argument('--device',default='cuda',choices=('cuda','cpu')); arg=p.parse_args(); start=time.monotonic()
    if compact_build.digest(arg.net)!=arg.sha or compact_build.digest(arg.bars)!=BARS: raise ValueError('wrong checkpoint or bars')
    m=checkpoint.load(arg.net,arg.device); a=core.g1_args(['--checkpoint',str(arg.net),'--g1-skills','--g1-bars',str(arg.bars),
              '--rows-per-bin',str(arg.rows),'--seed',str(arg.seed),'--batch-size',str(arg.batch),'--device',arg.device])
    report=audit(m,a,arg.out); report.update(sha256=arg.sha,parent_sha256=D.PARENT,bars_sha256=BARS,wall_s=time.monotonic()-start)
    (arg.out/'done.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n');print({k:v for k,v in report.items() if k!='bins'},flush=True)
    if not report['ok']: raise SystemExit(2)


if __name__=='__main__': main()
