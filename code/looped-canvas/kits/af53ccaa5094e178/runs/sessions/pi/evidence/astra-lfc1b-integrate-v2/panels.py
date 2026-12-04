"""Partition only enumeration. A journal row is ONE completed paired observation.
The stock verdict is applied only to a complete join; a wall limit/rc alone never passes.
"""
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from lfc import gate,isa,isa_eval,mixture,skills,tasks,vocab as V,bench
from lfc.compact_done_gate import expected_keys
from lfc.handbuilt.single import core
from lfc.stage1b import recovery as R,corrupt as F,quant as Q
from linear_cache import affine_cache,parity
from worker import G,G2,sha

def assign(cost,parts,idx):
    loads=[0.]*parts; rows=[[] for _ in loads]
    for key,w in sorted(cost.items(),key=lambda z:(-z[1],z[0])):
        i=min(range(parts),key=lambda j:(loads[j],j));loads[i]+=w;rows[i].append(key)
    return sorted(rows[idx],key=lambda k:(k!='s5_table/val/t4',cost[k],k))

def gmanifest(m):
    cfg=isa.trained_config(m.train_streams); cost={}
    for t in (*gate.LEGACY_PARSING,*tasks.LANG_TASKS):
        for sp in ('val','ood'):
            for k,L in tasks.bin_lengths(t,split=sp).items():cost[f'{t}/{sp}/{k}']=L*max(2,tasks.pass_need(t,k))**.8
    for v in ('v1','v2'):
        c=replace(cfg,isa_ops=v)
        for sp in ('val','ood'):
            for s,z in c.sizes(sp):cost[f'isa/{v}/{sp}/s{s}']=tasks.isa_bin(s,z,c.registers,v).length*(4*s)**.8
    for k,(s,regs) in isa_eval.RECAST.items():cost['recast/'+k]=len(regs)*(4*s)**.8*55
    if set(cost)!=expected_keys(cfg) or len(cost)!=204:raise ValueError('incomplete stock manifest')
    return cost

@lru_cache(maxsize=1)
def gcase(k,n,cfg):
    t,sp,rest=(k.split('/',2)+[None])[:3]
    if t=='recast':
        steps,regs=isa_eval.RECAST[sp];return isa_eval.recast_batch(sp,n,replace(cfg,isa_ops='v1'),256),0,4*steps,len(regs)
    if t=='isa':
        tag=sp;sp,b=rest.split('/');cfg=replace(cfg,isa_ops=tag);s=int(b[1:]);sz=dict(cfg.sizes(sp))[s]
        spec=tasks.isa_bin(s,sz,cfg.registers,tag);ds=bench.split_seed(('isa/v2/' if tag=='v2' else 'isa/')+str(s),sp)
        return tasks.make_batch('isa',n,rng=np.random.default_rng(ds),split=sp,max_len=spec.length,bin_weights={b:1},isa_config=cfg,isa_trace=True),0,4*s,1
    source=mixture.Source(V,tasks,None,sp)
    for j,(b,batch,_) in enumerate(gate.val_bins(source,t,256,n)):
        if rest==b:
            off=len(tasks.bin_lengths(t))*n if t in tasks.LANG_TASKS and sp=='ood' else 0
            return batch,off+j*n,tasks.pass_need(t,b),1
    raise ValueError(k)

@torch.inference_mode()
def blank_one(m,a,key,seed,n,chunk,lo=0,hi=None):
    cfg=isa.trained_config(m.train_streams);whole,off,need,q=gcase(key,n,cfg);reads=gate.ReadClock(4,4,True).reads(need)
    hi=n if hi is None else hi
    if not (0<=lo<hi<=n and lo*q%chunk==0):raise ValueError('partition changes official minibatch boundaries')
    sl=slice(lo*q,hi*q);batch={k:whole[k][sl] for k in ('tokens','kind','target')};batch['meta']=whole['meta']
    if key.startswith('isa/'):batch['trace_target']=whole['trace_target'][:,sl]
    opts=core.g1_args(['--checkpoint',str(a.net),'--g1-skills','--g1-bars',str(G),'--seed',str(seed),'--rows-per-bin',str(n),'--batch-size',str(chunk),'--device','cpu','--isa-clock','4','--depth-margin','4','--isa-extra-passes','0','--answer-from','feasible'])
    r=dict(n=hi-lo,span=[lo,hi],reads=reads,queries=q,route_seed=seed,batch_key=int(batch['meta']['seed']),batch=chunk)
    opts.seed=seed+lo*q
    if key.startswith(('isa/','recast/')):
        errs=room=None
        if key.startswith('isa/'):
            errs=isa_eval.InstructionErrors(isa.OPS if key.startswith('isa/v2/') else isa.V1_OPS);room=isa_eval.InstructionErrors(errs.ops)
        curve=isa_eval.score(m,opts,batch,reads[-1],queries=q,errors=errs,room_errors=room,stride=16,room_stride=8,reads=reads)
        if errs:r.update(op=errs.report(),op_room=room.report())
        curves={'skip':curve.pop('bypass'),'normal':curve}
    else:
        curves={}
        for skip in (False,True):
            mode='skip' if skip else 'normal';probe=gate.SkillReadout(m,opts,compact=True,passes=reads[-1],bypass=skip)
            hits=np.zeros(reads[-1],np.int64);hops=skills.HopCounts(lambda h:4*tasks.PASS_NEED['chase'](h)) if key.startswith('chase/') else None
            bad=[[],[]]
            for i in range(0,hi-lo,chunk):
                b={k:batch[k][i:i+chunk] for k in ('tokens','kind','target')};pred=probe.predictions(gate.tensors(b,m.config,'cpu'),opts.seed+off+i)
                ok=pred==b['target'];wh=skills.whole_answers(ok,b['kind']);hits+=wh.sum(-1)
                if hops is not None:hops.add(b['tokens'],b['kind'],ok)
                if key=='s5_table/val/t4' and not skip:
                    for j,t in enumerate(reads):bad[j].extend((lo+i+np.flatnonzero(~wh[t-1])).tolist())
                    if lo+i<=30<lo+i+chunk:r['row30']=pred[np.array(reads)-1,30-i-lo][:,b['kind'][30-i-lo]==3].tolist()
            if key=='s5_table/val/t4' and not skip:r['bad_rows']=bad
            if hops is not None:r[mode+'_hops']={h:dict(n=hops.n[h],hits=v.tolist()) for h,v in hops.hits.items()}
            curves[mode]=skills.mark_reads(skills.exact_curve(hits,hi-lo),reads)
    for mode,c in curves.items():
        if c['n']!=hi-lo or len(c['exact_by_pass'])!=reads[-1] or [c['room']['exact_pass'],c['exact_pass']]!=list(reads):raise ValueError('truncated clock')
        r[mode]=[round(c['room']['exact']*(hi-lo)),c['exact_count']];r[mode+'_first']=round(c['exact_by_pass'][0]*(hi-lo))
    return r

@torch.inference_mode()
def record_witness(a,out,receipt):
    m=R.load(a.net,'cpu');b,_,_,_=gcase('s5_table/val/t4',256,isa.trained_config(m.train_streams));batch={k:b[k][24:32] for k in ('tokens','kind','target')};x,k,_=gate.tensors(batch,m.config,'cpu');w=R.Wire(m,x,k);z=w.x0
    ids=receipt['usage']['shared']['bounded_ff_per_record'];units=np.array([ids[str(i)] if str(i) in ids else ids[i] for i in range(40)])
    ans=int(torch.nonzero(w.k[6]==3)[0,0]); j=int((torch.nonzero(w.wr.flatten()).flatten()==6*w.k.size(1)+ans).nonzero()[0]);block=m.blocks[0];tape=[]
    def capture(_,args,act):
        u=act[j,units];tape.append((u[:,::2]-u[:,1::2]).tolist())
    hook=block.mlp[1].register_forward_hook(capture);result=[]
    try:
        for t,rt in enumerate(w.routes(12,1),1):
            z,lp=w.tick(z,rt);top,decoded=R.observe(lp[6]);pair=np.array(tape[-1]);contrast=pair-pair[:,2:3]
            result.append(dict(t=t,status=int(decoded[0]),answer=int(top[ans]),active=[int(v) for v in np.flatnonzero(abs(contrast).max(-1)>.01)],true=pair[0].tolist(),partial=pair[2].tolist()))
    finally:hook.remove()
    r=dict(sha=a.sha,bin='s5_table/val/t4',batch_key=int(b['meta']['seed']),row=30,gold=int(batch['target'][6][batch['kind'][6]==3][0]),definition='GELU(lower)-GELU(upper), two value axes then the common canceler; active if either axis differs from canceler by >.01 activation units',ticks=result)
    with (out/'witness.json').open('x') as f:json.dump(r,f,indent=1,allow_nan=False)


def run(a,out,opt):
    rows=opt.get('rows',256 if a.action in ('g1','witness') else 4);chunk=opt.get('batch',8 if a.action in ('g1','witness') else 4)
    info=R.identity(a.net);m=R.load(a.net,'cpu');receipt=dict(action=a.action,part=a.part,parts=a.parts,identity=info,src={n:sha(p) for n,p in [('gate',gate.__file__),('isa_eval',isa_eval.__file__),('recovery',R.__file__),('quant',Q.__file__),('partition',__file__),('cache',Path(__file__).with_name('linear_cache.py'))]},torch=torch.__version__,backend=torch.backends.cpu.get_cpu_capability(),threads=torch.get_num_threads(),g1bars=sha(G),bars=sha(G2))
    def save(name,data):
        with (out/(name+'.json')).open('x') as f:json.dump(data,f,allow_nan=False);f.write('\n')
    if a.action in ('g1','witness','recovery','wells'):receipt['affine_parity']=parity(m)
    def journal(key,row):
        with (out/'cells.jsonl').open('a') as f:f.write(json.dumps({'key':key,'row':row},separators=(',',':'),allow_nan=False)+'\n')
        print('landed',key,flush=True)
    if a.action in ('g1','witness'):
        if rows!=256:raise ValueError('this partition is the 256-row stock screen')
        cost=gmanifest(m); deck={}
        for k,v in cost.items():
            width=32 if k.startswith('isa/') and '/ood/' in k else 64 if k.startswith(('isa/','recast/')) else 256
            for i in range(0,rows,width):deck[k,i,i+width]=v*width/rows
        keys=assign(deck,a.parts,a.part) if a.action=='g1' else [('s5_table/val/t4',0,rows)]
        save('receipt',receipt|dict(manifest=keys,rows=rows));good=True
        for k,lo,hi in keys:
            for seed in (1,2):
                with affine_cache(m) as s:r=blank_one(m,a,k,seed,rows,chunk,lo,hi)
                journal([k,lo,hi,seed],r|{'kernel_cache':dict(s)});good &= min(r['normal'])==hi-lo and max(r['skip'])<.995*(hi-lo)
        save('complete',dict(keys=len(keys),routes=2,exact_bins_only=good));return 0 if good else 2
    if a.action in ('recovery','wells'):
        old=R.load
        def load(p,d):
            if (Path(p),'cpu')!=(Path(a.net),d):raise ValueError('not the pinned CPU artifact')
            return old(p,d) if a.action=='wells' else m
        panels=opt.get('panels',['stage1']);conditions=list(F.PANEL) if a.action=='recovery' else list(R.WELLS);cost={};keys={}
        bars=json.loads(G2.read_text())
        for panel in panels:
            for k,b,need,ds in R.cases(panel,rows,'screen',bars):
                if 'bins' in opt and k not in opt['bins']:continue
                for cond in conditions:
                    for fac in (opt.get('factors',[.1,.3,1]) if a.action=='wells' else [1.]):
                        key='|'.join(map(str,(panel,k,cond,fac)));keys[key]=(panel,k,cond,fac);L=b['kind'].shape[1]
                        cost[key]=(1. if cond=='scratch1' and not (b['kind']==2).any() else (need+1)*L*(1.7 if cond in ('weight','state','other','gain') else 1.))
        selected=assign(cost,a.parts,a.part);save('receipt',receipt|dict(manifest=[keys[k] for k in selected],rows=rows))
        ok=True;oldid=R.identity
        def checked(p):return info if Path(p)==a.net else oldid(p)
        for key in selected:
            panel,k,cond,fac=keys[key];args=SimpleNamespace(checkpoint=a.net,sha=a.sha,device='cpu',threads=1,grade='diagnostic',panel=panel,rows=rows,batch_size=chunk,draws=list(R.DRAWS),route_seeds=list(R.ROUTES),suite=a.action,abi='proof',baseline=False,precision='fp32',bin=[k],factor=fac,conditions=[cond],bars=G2)
            # evaluate() refuses an all-N/A standalone partition. This is a
            # nominated zero-scratch case verified on the actual generated kind.
            if cost[key]==1.:journal(keys[key],dict(not_applicable='zero scratch slots'));continue
            with patch.object(R,'identity',checked),patch.object(R,'load',load),affine_cache(m) if a.action=='recovery' else nullcontext({}) as stats:
                r=R.evaluate(args)
            b=r['bins'][k];journal(keys[key],dict(rows=rows,chunk=chunk,ok=r['observed_ok'],kernel_cache=dict(stats),**b));ok &=r['observed_ok']
        save('complete',dict(cells=len(selected),observed_ok=ok));return 0 if ok else 2
    if a.action=='quant':
        save('receipt',receipt);del m
        args=['--checkpoint',str(a.net),'--sha',a.sha,'--bars',str(G2),'--panel',opt.get('panel','stage1'),'--rows',str(rows),'--batch-size',str(chunk),'--out',str(out/'quant.json')]
        if opt.get('bin'):args+=['--bin',opt['bin']]
        part=opt.get('part','all');grp=['--nearest-only'] if opt.get('nearest') else ['--stress','--part',part]
        if a.parts==1:return Q.main(args+grp)
        if part not in ('row8','ternary','act8') or opt.get('nearest'):raise ValueError('only guarded enumeration may be partitioned')
        official=list(Q.jobs());ref=official[0];sub=[j for j in official[1:] if j[0]==part or (part=='act8' and j[0]=='fp32' and j[3])][a.part::a.parts]
        with patch.object(Q,'jobs',lambda stress=True:iter([ref,*sub])):rc=Q.main(args+grp)
        r=json.loads((out/'quant.json').read_text());names=[f'{q}/{v}/{s}'+('/act8' if act else '') for q,v,s,act in [ref,*sub]]
        if list(r['results'])!=names or r['complete_grid']:raise ValueError('invalid partial quant receipt')
        return rc
    raise ValueError(a.action)
