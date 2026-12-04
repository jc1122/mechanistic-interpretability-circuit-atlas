"""Independent microtrace, evaluation only. Never used by the compiled block or the gate.
Compare every writable slot at every pass. A first-pass two-hot draft is a set, not an argmax.
Complements (does not replace) stock G1 and its paired bypass. One row's failures are correlated.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import isa_single as S, compact_reads, compact_string
from .general_chase import Schedule
from .general_parse_trace import expected
from .general_tables import TAU_IDS
from ... import checkpoint as ck, isa, tasks as T, vocab as V
from ...trainer import tensors


def fixtures(rows, long=False, *, share_scan=False,latch_query=False,merge_string=False):
    sched = Schedule(TAU_IDS)
    for t, split, key in [('copy','ood','n64'),('reverse','val','n9'),('reverse','ood','n41'),
                          *((t,s,k) for t in T.TABLE_TASKS for s,k in [('val','t16'),('ood','t32')]),
                          ('chase','val','m7/k4'),('chase','val','m10/k6'),('chase','ood','m21/k10'),
                          ('dyck','ood','n32/d6'),('count','ood','n32'),('sort','ood','n32'),('bind','ood','n32')]:
        b=T.make_batch(t,rows,rng=np.random.default_rng(42),split=split,max_len=256,bin_weights={key:1.})
        p=4*T.pass_need(t,key)
        e=np.stack([expected(t,x,k,g,p,sched) for x,k,g in zip(*(b[s] for s in ('tokens','kind','target')),strict=True)],1)
        if share_scan and t=='dyck':
            dy=np.array(compact_reads.dyck_states()[0]); pick=np.isin(e,V.THOUGHT[:len(dy)])
            e[pick]=dy[e[pick]-V.THOUGHT.start]   # explicit recoding of the SAME (d,l,z) reference
        if latch_query and t=='count':
            e[1]=e[0].copy()
            for i,(x,k) in enumerate(zip(b['tokens'],b['kind'],strict=True)):
                q=int(x[k==1][-2])-V.LETTERS.start
                e[0,i,:,0]=V.THOUGHT[100+q]
        if merge_string and t in ('copy','reverse'):
            w=int(key[1:]); ids=np.array(compact_string.PTR[:w]); e[0,:,:w,0]=ids if t=='copy' else ids[::-1]
        yield f'{t}/{split}/{key}',b,e
    for ops in ('v1','v2'):
        for steps,length in ([(1,16),(8,16),(32,32),(48,48),(64,64)] if long else [(8,16)]):
            if steps<=16: b=S.isa_batch(rows,steps,length,ops,split='val',seed=42)
            else:
                # OOD scales the TRAIN recipe once. Supplying the already-scaled
                # length/step count as a new recipe would scale it a second time.
                cfg=isa.Config(length=16,registers=6,min_steps=1,max_steps=16,isa_ops=ops)
                spec=T.isa_bin(steps,length,6,ops)
                b=T.make_batch('isa',rows,rng=np.random.default_rng(42),split='ood',max_len=spec.length,
                               bin_weights={spec.name:1},isa_config=cfg,isa_trace=True)
            p=16*steps
            w=b['kind'][0]>=2
            ids=np.stack([S.micro_trace(x,k,S.Tok(),p)[0][:,w] for x,k in zip(b['tokens'],b['kind'],strict=True)],1)
            yield f'isa/{ops}/s{steps}',b,np.stack([ids,np.full_like(ids,-1)],-1)


@torch.inference_mode()
def trace(m,device,rows,long=False,**encoding):
    out={}
    for name,b,ref in fixtures(rows,long,**encoding):
        tok,k,_=tensors(b,m.config,device); w=b['kind'][0]>=2
        mask=torch.as_tensor(w,device=device)
        marked=getattr(m.config,'done_slot',False)
        if marked:
            from ...status_wire import attach, DONE
            tok,k=attach(tok,k); mask=torch.cat((mask.new_zeros(1),mask))
            # Independent reference, including all scratch, EMPTY padding and the two-hot ABI.
            # A lucky temporary match does not begin a stable suffix.
            same=(ref==ref[-1:]).all(axis=(-1,-2))
            final=np.logical_and.accumulate(same[::-1],axis=0)[::-1]
            status_errors=[]; first_status=None; marks=[]
        count=[]; first=None; min_mass=None
        # Number of bad writable cells and bad example trajectories in each microstep.
        for t,st in enumerate(m(tok,k,passes=len(ref),temperature=1.,epsilon=0.,eta=0.,
                                stream=True,extrapolate=len(ref)>m.config.depth)):
            vals,ids=st.logp[:,mask].topk(2,-1); ids=ids.cpu().numpy(); y=ref[t]; pair=y[:,:,1]>=0
            ok=np.where(pair,(np.sort(ids,axis=-1)==np.sort(y,axis=-1)).all(-1),ids[:,:,0]==y[:,:,0])
            count.append([int((~ok).sum()),int((~ok).any(axis=1).sum())])
            if marked:
                got=st.logp[:,0].argmax(-1).cpu().numpy(); marks.append(got)
                want=np.where(final[t],DONE,V.EMPTY); err=got!=want
                status_errors.append(int(err.sum()))
                if first_status is None and err.any():
                    r=int(np.flatnonzero(err)[0]); first_status=dict(pass1=t+1,row=r,got=int(got[r]),expected=int(want[r]))
            if first is None and not ok.all():
                i,j=np.argwhere(~ok)[0]; first=dict(pass1=t+1,row=int(i),writable_index=int(j),
                            got=ids[i,j].tolist(),expected=y[i,j].tolist())
            if pair.any():
                mass=float(np.exp(vals.cpu().numpy()[:,:,1][pair]).min())
                min_mass=mass if min_mass is None else min(min_mass,mass)
        assert len(count)==len(ref)
        out[name]=dict(rows=rows,slots=int(w.sum()),passes=len(ref),errors_by_pass=count,
                       bad_cells=sum(x[0] for x in count),slot_reads=rows*len(ref)*int(w.sum()),
                       first=first,min_second_mass=min_mass)
        if marked:
            fired=np.stack(marks)==DONE
            out[name].update(status_reads=rows*len(ref),status_bad=sum(status_errors),status_first_error=first_status,
                status_early_rows=int((fired & ~final).any(0).sum()),status_late_rows=int((~fired & final).any(0).sum()),
                first_done=[next((int(i)+1 for i in np.flatnonzero(f)),None) for f in fired.T],
                first_canvas_final=(1+final.argmax(0)).tolist())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('checkpoint',type=Path)
    p.add_argument('--rows',type=int,default=3);p.add_argument('--device',choices=('cuda','cpu','xpu'),default='cpu')
    p.add_argument('--long',action='store_true'); p.add_argument('--share-scan',action='store_true')
    p.add_argument('--latch-query',action='store_true'); p.add_argument('--merge-string',action='store_true'); a=p.parse_args();torch.set_num_threads(1)
    out=trace(ck.load(a.checkpoint,a.device),a.device,a.rows,a.long,share_scan=a.share_scan,latch_query=a.latch_query,merge_string=a.merge_string)
    print(json.dumps(out)); raise SystemExit(2 if any(v['bad_cells'] or v.get('status_bad',0) for v in out.values()) else 0)


if __name__=='__main__': main()
