"""One actual W responder: matched-state cuts of the frozen bank, not another export."""
from contextlib import ExitStack
import numpy as np
import torch
from lfc import gate
from lfc.stage1b import corrupt as F,recovery as R

@torch.inference_mode()
def histogram(path,src):
    """Probe a foreign-writer hypothesis on an actual free state. Never feed an oracle into a candidate."""
    from lfc import skills
    m=R.load(path,'cpu');b=m.blocks[0];lo,hi=src['modules']['dyck']['gelus'];mp=src['usage']['shared']['logical_to_physical_units'];us=sorted({j for i in range(lo,hi) for j in mp[str(i)]});obs={}
    for key,batch,need,ds in R.cases('stage1',4,'screen',{}):
        if key.split('/')[0] not in ('dyck','sort','count'):continue
        w=R.Wire(m,*gate.tensors(batch,m.config,'cpu')[:2]);rt=next(w.routes(1,1));z=w.x0
        for _ in range(2):z,_=w.tick(z,rt)
        result={}
        for name,cut in [('free',False),('zero_dyck_ff',True)]:
            acts=[]
            def record(_,args,v):
                acts.append(v[:,us].clone())
                if cut:v=v.clone();v[:,us]=0
                return v
            h=b.mlp[1].register_forward_hook(record)
            try:_,lp=w.tick(z,rt)
            finally:h.remove()
            ids,decoded=R.observe(lp);raw=acts[0].reshape(len(z),-1,len(us));end=ids[:,1:].numpy();wrong=~skills.whole_answers(end==batch['target'],batch['kind']);r=int(np.flatnonzero(wrong)[0]) if wrong.any() else 0
            result[name]=dict(correct=int((~wrong).sum()),status=decoded[:,0].tolist(),dyck_acts_at_status_max=float(raw[:,0].abs().max()),row=r,answer=end[r,batch['kind'][r]==3].tolist(),gold=batch['target'][r,batch['kind'][r]==3].tolist())
        obs[key]=dict(seed=ds,key=int(batch['meta']['seed']),tick=3,rows=4,**result)
    return dict(sha=src['sha256'],read='same actual two-tick normal draft, change only named Dyck parallel GELUs on response',units=us,cases=obs)


@torch.inference_mode()
def read(path,src):
    m=R.load(path,'cpu');b=m.blocks[0];key='reverse/val/n9';seed=1703;cs=F.seed_for(seed,key,'gain');n=4
    _,batch,need,_=next(x for x in R.cases('stage1',n,'screen',{}) if x[0]==key);x,k,_=gate.tensors(batch,m.config,'cpu');w=R.Wire(m,x,k);rt=next(w.routes(1,1));x,ids,codes,_=w.prepare(F.Fault('held'),need,1,cs,0)
    _,pick=F.substitute(ids,w.k.numpy(),F.Fault('held','status',one=True,plausible=True),cs);z=F.pulse(x,torch.as_tensor(pick),1e-4,cs);rms=lambda v:v.double().square().mean(-1).sqrt().masked_fill(~w.wr,0.)
    def visit(x,*,ref=None,ind=(),heads=False):
        obs={}
        def ff(_,args,y):
            obs['act']=y.clone()
            if ref is not None and len(ind):y=y.clone();y[:,ind]=ref['act'][:,ind]
            return y
        def att(_,args,y):
            obs['att']=y.clone();return ref['att'] if heads else y
        with ExitStack() as st:
            st.callback(b.mlp[1].register_forward_hook(ff).remove);st.callback(b.out.register_forward_hook(att).remove);y,lp=w.tick(x,rt)
        return y,lp,obs
    y0,lp0,a0=visit(x);y,lp,a=visit(z);den=rms(z-x).amax(1);ratio=rms(y-y0)/den[:,None];r,c=divmod(int(ratio.argmax()),ratio.size(1));u=int(lp0[r,c].argmax());v=int(lp[r,c].argmax());
    if u==v:v=int((lp0[r,c].exp()-lp[r,c].exp()).abs().scatter(0,torch.tensor([u]),-1).argmax())
    j=int((torch.nonzero(w.wr.flatten()).flatten()==r*w.k.size(1)+c).nonzero()[0]);plane=(m.ends.readout.weight[u].double()-m.ends.readout.weight[v].double())*m.ends.norm.weight.double();plane-=plane.mean();change=(a['act'][j]-a0['act'][j]).double()*(plane@b.mlp[2].weight.double());top=change.abs().topk(8).indices.tolist();mapping=src['usage']['shared']['logical_to_physical_units'];owner={}
    for name,p in src['modules'].items():
        for orig in range(*p['gelus']):
            for k in mapping.get(str(orig),[]):owner.setdefault(k,[]).append(name)
    label=lambda i:'+'.join(sorted(set(owner.get(i,[])))) or ('inherited' if i<465 else 'lowered')
    family=label(top[0]);grp=[i for i in range(len(change)) if label(i)==family];obs={}
    for tag,inp,ref,selection,heads in [('restore H',z,a0,[],True),('restore largest FF',z,a0,[top[0]],False),('restore family',z,a0,grp,False),('insert family',x,a,grp,False),('restore all FF',z,a0,list(range(len(change))),False)]:
        yy,p,_=visit(inp,ref=ref,ind=selection,heads=heads);obs[tag]=dict(id=int(p[r,c].argmax()),signed_logit_gap=float(p[r,c,u]-p[r,c,v]),gain_at_witness=float((rms(yy-y0)/den[:,None])[r,c]))
    return dict(bin=key,draw=seed,route_seed=1,axis='held STATUS RMS at 1e-4',bin_key=int(batch['meta']['seed']),row=r,col=c,kind=int(w.k[r,c]),gain=float(ratio[r,c]),denominator=float(den[r]),clean=u,pulse=int(lp[r,c].argmax()),rival=v,top=[dict(unit=i,owner=label(i),change=float(change[i])) for i in top],family=family,cuts=obs)
