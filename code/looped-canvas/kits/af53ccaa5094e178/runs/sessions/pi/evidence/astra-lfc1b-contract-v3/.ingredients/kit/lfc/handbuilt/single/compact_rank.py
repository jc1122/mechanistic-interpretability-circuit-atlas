"""Compile three nonoverlapping lifetimes into one port register file (ordinary dense LFC).

Before attention, only *fixed* prompt positions have an auxiliary code in the ports.
At a writable row the MLP needs W1·O·a, not every coordinate of every head's write.
After that the ends need the span of the logit writes, not the former port code. Store
those three row spaces in the SAME columns. No runtime rank factors / extra matmuls.
"""
import numpy as np
from . import core


def basis(rows, reference=None):
    mag=np.linalg.norm(rows if reference is None else reference,axis=1,keepdims=True)
    normalized=rows / np.where(mag>0,mag,1.)
    _,s,v=np.linalg.svd(normalized, full_matrices=False)
    return v[s>1e-10*max(1.,s[0])]  # analytic numerical nulls, never fit to validation


def relerr(a,b):
    err=np.linalg.norm(a-b,axis=1); mag=np.linalg.norm(a,axis=1)
    return float((err/np.maximum(mag,1.)).max(initial=0))


def realize(n, target, heads, units, old_units, outs, *, out_scale, port_basis, status_overlay=False, robust_ports=False, observe=None, retire=False, wide_wire=False):
    all_out=np.stack([y for _,y,_ in outs]); ids=[i for _,_,i in outs]
    if len(set(ids))!=len(ids): raise ValueError('duplicate logit source')
    legacy=np.vstack([n.W2[:,:old_units].T,n.b2[None]])
    # STATUS is a writable row. Its entire position must live in slow registers;
    # a fixed-prompt alias there would masquerade as an enormous attention port at fc1.
    X=(np.vstack([n.E,n.P[:1],n.P[2*core.SEG:]]) if status_overlay else
       np.vstack([n.E,n.P[2*core.SEG:],legacy]))
    tok=np.any(n.E!=0,axis=0); I=[]
    # Token vs segment: exact split. Avoid rotating a large position carrier into token identity.
    before=[getattr(n,k)[:heads].reshape(-1,n.width-2) for k in ('Q','K','Vv')]
    readers=np.vstack([*before,n.W1[:units],n.R,legacy])
    for group,mask in enumerate((tok,~tok)):
        base=basis(X[:,mask])
        if status_overlay and group==1:
            # Segment rows are never mixed. Directions unread by every consumer
            # (including the old residual writes in the LN cross term) only
            # contribute a scalar to ||P||. Do NOT quotient any token directions:
            # the full metric of arbitrary soft E[token] mixtures is preserved.
            read=readers[:,mask]; base=basis(read@base.T,read)@base
        z=np.zeros((len(base),n.width-2)); z[:,mask]=base; I.append(z)
    I=np.concatenate(I); i=len(I); offset=i+int(status_overlay)
    resid=n.P-(n.P@I.T)@I
    fixed=np.arange(1,2*core.SEG) if status_overlay else np.arange(len(n.P))
    F=basis(resid[fixed],n.P[fixed]); f=len(F)
    A=n.O[:,:heads].reshape(n.width-2,heads*16)
    if np.max(abs(n.R@A))>1.e-7: raise ValueError('readout needs a direct unscaled attention input')
    command=n.W1[:units]@A
    bank_gain=np.ones(heads*16)
    if wide_wire:
        bank_gain[11*16]=128.;command=command/bank_gain
    T=basis(command); t=len(T); Y=basis(all_out); y=len(Y)
    # The part of an old ISA write perpendicular to all writable *inputs* is also
    # an output-only register. Preserve its metric and readout, place it NEXT to
    # Y in the late lifetime (never in the input lifetime). No norm filler/fit.
    L=basis(legacy-(legacy@I.T)@I,legacy) if status_overlay else np.empty((0,n.width-2))
    ell=len(L); p=max(f,t,y+ell)
    layout=dict(input=i,pos_norm_fillers=offset-i,fixed_prompt=f,mlp_ports=t,logit_ports=y,legacy_tail=ell,overlaid=p,
                logical=offset+p,min_width=offset+p+3,heads=heads,gelus=units)
    if offset+p+3>target or heads*16>target or units>target*n.mult:
        raise ValueError(f'D{target} x{n.mult} does not fit: {layout}')
    if retire:
        if not (robust_ports and status_overlay):raise ValueError('retirement needs the marked port compiler')
        # Put the late code at the other end of the register file. A true
        # disjoint file would need offset+t+y+ell+3 physical dimensions.
        p=min(t+y+ell,target-offset-3); overlap=t+y+ell-p
        if p<max(f,t,y+ell) or units+overlap>target*n.mult:raise ValueError(f'{overlap} retiring slots + {units} live units exceed D{target}')
        layout.update(overlaid=p,logical=offset+p,mlp_erase=overlap,gelus=units+overlap,
                      allocation='retire-overlap',disjoint_width=16*((offset+t+y+ell+3+15)//16),min_width=offset+p+3)
    dst=core.Net(n.mult,n.depth,target); geo=port_basis(target,range(offset,offset+p))
    # 1/16 is the dyadic rail nearest the original ISA's .05 writable code.
    # Unit gain would pay 16x as much late-state RMS for the same decisions.
    factor=2.**13 if robust_ports else 1.
    if robust_ports and not retire:
        if not status_overlay or offset+p+4>target:
            raise ValueError('need two physically empty last rows at the coda (one is CONST)')
        # Do not lay a Helmert column across the norm anchor: even a mathematically
        # orthogonal large bias would round away small overlapping physical writes.
        geo.fill(0.); row=0
        for a,b in ((0,offset),(offset,offset+p)):
            geo[row:row+b-a+1,a:b]=core.basis(b-a+2)[:-1];row+=b-a+1
        layout.update(command_gain=2.**-17*factor,late_gain=factor,allocation='shared-dual-gauge',min_width=offset+p+4)
    base=offset+p-y-ell if retire else offset
    ef=slice(offset,offset+f); out=slice(base,base+y); tail=slice(base+y,base+y+ell); att=slice(offset,offset+t)
    dst.E[:,:i]=n.E@I.T; dst.P[:,:i]=n.P@I.T; dst.P[:2*core.SEG,ef]=resid[:2*core.SEG]@F.T
    if status_overlay:
        dst.P[0,ef]=0.; wr=np.r_[0,2*core.SEG:4*core.SEG]
        dst.P[wr,i]=np.linalg.norm(resid[wr],axis=1)
    dst.R[:,:i]=n.R@I.T; dst.R[:,out]=out_scale*Y.T; dst.R[:,tail]=n.R@L.T; dst.Rb=n.Rb.copy()
    dst.W1[:units,:i]=n.W1[:units]@I.T; dst.W1c[:units]=n.W1c[:units]; dst.b1[:units]=n.b1[:units]
    gain=2.**-17*factor
    dst.W1[:units,att]=(command@T.T)/gain
    dst.O[att,:heads]=gain*(T*bank_gain).reshape(t,heads,16)
    dst.W2[:i,:old_units]=I@n.W2[:,:old_units]; dst.b2[:i]=I@n.b2
    dst.W2[out,ids]=Y@all_out.T/out_scale
    dst.W2[tail,:old_units]=L@n.W2[:,:old_units]; dst.b2[tail]=L@n.b2
    if retire:
        # Signed linear erase, one positively biased GELU per overlap. Only
        # cancels the command at *writeback*. FC1 still reads the true command.
        # Nominal LN coefficient core.SC; norm deviations are intentionally tested.
        for u,d in enumerate(range(base,offset+t),units):
            dst.W1[u,d]=-16/core.SC; dst.b1[u]=128.; dst.W2[d,u]=1/16; dst.b2[d]-=8.
        layout.update(command_gain=gain,late_gain=1.)
    elif robust_ports:
        # Scale the *late* code by the same factor as the commands. Direct
        # readout of O*a thus stays small, rather than picking a new table key.
        late=slice(out.start,tail.stop)
        dst.R[:,late]/=factor; dst.W2[late]*=factor; dst.b2[late]*=factor
    for k in ('Q','K','Vv'):
        a=getattr(n,k)[:heads]; d=getattr(dst,k)
        d[:heads,:,:i]=a@I.T; d[:heads,:,ef]=a@F.T
    for k in ('Qc','Kc','Vc'): getattr(dst,k)[:heads]=getattr(n,k)[:heads]
    layout['max_row_relerr']={
        'input':relerr(n.E,(n.E@I.T)@I) if status_overlay else relerr(X,(X@I.T)@I),
        'prompt':relerr(n.P[fixed],(n.P[fixed]@I.T)@I+(resid[fixed]@F.T)@F),
        'command':relerr(command,(command@T.T)@T),'logits':relerr(all_out,(all_out@Y.T)@Y)}
    if status_overlay:
        layout['max_row_relerr'].update(legacy=relerr(legacy,(legacy@I.T)@I+(legacy@L.T)@L),
            position_reads=relerr(readers@n.P[wr].T,(readers@I.T)@(n.P[wr]@I.T).T),
            position_norm=relerr(np.linalg.norm(n.P,axis=1,keepdims=True),np.linalg.norm(dst.P,axis=1,keepdims=True)))
    # Multi-column norm of the near-zero position reads can suffer cancellation
    # (large fc1 coefficients against two separately assembled position bases).
    # Record that number too; even this bound is below one fp32 epsilon.
    if any(v>(1e-7 if k=='position_reads' else 2e-8) for k,v in layout['max_row_relerr'].items()):
        raise ValueError(f'not a static rank factorization: {layout}')
    if observe is not None:  # CPU diagnostic duals, no inference hooks
        observe(geo,I,T,Y/factor,L/factor,att,out,tail,gain,A)
    return dst,geo,layout
