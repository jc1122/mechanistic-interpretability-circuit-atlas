"""Opt-in C5-DONE basin compiler, incremental to robust-ports. No data fit or inference hints."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import hashlib

import numpy as np
import torch
from ... import checkpoint, vocab as V, model
from . import compact_build as CB, compact_done as D, core, general_tables as T, isa_single as S
from .general_compiler import J, ONE, ANS, MASK, NT, NP, zero, token, pos, logit


def payload(path):
    with Path(path).open('rb') as f:
        f.seek(int.from_bytes(f.read(8), 'little'), 1)
        return hashlib.file_digest(f, 'sha256').hexdigest()


def protected_copy(c,group='reg copy'):
    # u0 = B*(g+1), u1 = B*(g+1+y), where g = 32*(enable-3).
    # Do NOT use u0 as an analogue denominator multiplying d^2.
    n=c.old; gate,src,*reuse=[u for u,k in enumerate(n.unit_owner) if k==group];assert len(reuse)==(2 if group=='reg add' else 0)
    base, full=n.W1[[gate,src]].copy(); one=np.zeros_like(base); one[S.POS]=S.BETA/S.CR
    inhibit=[f for u,f in c.damp if u==src]; assert len(inhibit)==1
    assert all(not n.W2[:,u].any() for u in (gate,src))
    c.digit_writes=[(u,y) for u,y in c.digit_writes if u not in (gate,src,*reuse)]
    # Gate >= 6 on enabled integers and <= -24 on disabled ones. A unit
    # output is proportional to the same positive LN scale as the thresholds.
    M=640.; L=V.DIGITS
    for sign,u in [(1,gate),(-1,src)]:
        n.W1[u]=base+(6 if sign==1 else 5)*one
        c.digit_writes.append((u,logit([L[0]], sign*M/S.BETA)))
    # Sum adjacent differences, not a huge quadratic bias. Off-task both ramps
    # shut. Between t1,t2 the TWO adjacent logits cross at exactly k-.5.
    for k in range(1,19 if group=='reg add' else 10):
        for sign,t in [(1,k-.625),(-1,k-.375)]:
            if reuse:u=reuse.pop(0)  # old overflow hinges already have the wire inhibitor
            else:
                u=n.unit(group+' threshold');c.inhibit([u],inhibit[0])
            n.W1[u]=full-(1+t)*one
            c.digit_writes.append((u,logit([L[k%10],L[(k-1)%10]], np.array([1.,-1.])*sign*M/(S.BETA*.25))))


def suffix(c):
    # An A/B query after GET can also look like a record field. Strike its
    # position only for the corresponding declared table length. On larger
    # tables that same position is an admissible record. Three free rotary pairs
    # specify a bounded notch across the actual grammar lengths, not observed IDs.
    sizes=(4,8,16,32); lengths=np.asarray(sizes)
    for h in c.heads:
        if not h.name.startswith('field 1, records '):continue
        assert not h.q[[0,1,2,8,9,10]].any() and not h.k[[0,1,2,8,9,10]].any()
        for j in range(3): h.q[j]=token([*T.A4,*T.B4])
        for n in sizes:
            # first query after EQ = 4*m+5; suffix A is 4*n+2 (both unmarked).
            delta=(4*(lengths[lengths>=n]-n)[:,None]+np.array([3,4])).ravel()
            theta=delta[:,None]*core.THETA[:3]; basis=np.c_[np.cos(theta),np.sin(theta)]
            v=np.linalg.lstsq(basis, np.where(delta<=4,-4.,0.),rcond=None)[0]
            assert max(abs((basis@v)-np.where(delta<=4,-4.,0.))) < .12
            for j in range(3):
                h.k[j]+=v[j]*pos(1,J==4*n+2); h.k[j+8]+=v[j+3]*pos(1,J==4*n+2)


def chase(c):
    # Temperature only on chase's query fibres; retain the field/role scores.
    from .general_chase import Schedule
    ids=Schedule(T.TAU_IDS).ids
    for h in c.heads:
        if h.name.startswith('field '):
            h.q[np.ix_([6,14,7,15],ids)]*=.3


def chase_rom(c):
    # Replace the chase-only scalar ROM address (two large parabolas) by two
    # unit-circle keys. A start/node TOKEN specifies the entire address; this
    # trick does not work unchanged for Dyck's token+query-slot sum.
    from .general_chase import Schedule
    s=Schedule(T.TAU_IDS); x=np.array([v for v,_ in s.states]); starts=list(s.starts)
    for i,name in enumerate(('units / small successor','hops / large units','tens / large tens')):
        h=next(h for h in c.heads if h.name==name);loc=[]
        for m,q in starts:
            cg=1+2*m*(2 if m==21 else 1);loc.append(cg+4*q+(2,4,1)[i] if m==21 else cg+2*q+1+i if i<2 else 0)
        codes=[*s.starts.values(),*s.ids];target=np.r_[loc,(2*x+2,4*x+4,4*x+3)[i]]
        # Shared start and node IDs are disjoint by construction. If an ID
        # aliases one, it must have the same location on every live read.
        assert len(set(codes))==len(codes)
        for f,period in ((6,11),(7,13)):
            w=2*np.pi/period; th=core.THETA[f];a=w*target-th*72
            h.q[f]=220*token(codes,np.cos(a));h.q[f+8]=220*token(codes,np.sin(a))
            h.k[f]=pos(1,np.cos((w-th)*J));h.k[f+8]=pos(1,np.sin((w-th)*J))


def bounded_rom(c):
    # No pointed read beyond the last (32nd) four-column record. MASK / rho /
    # Dyck walkers address 0..128. Far outside that range and every non-prompt
    # key is a reject, not a +/-100,000 operand. Retain the same nearest-square
    # test at all eligible fixed columns and halve neither RoPE frequency.
    h=next(h for h in c.heads if h.name=='table/bind/dyck address'); eligible=(J<=128);center=32.; t=core.THETA
    from .general_compiler import PROMPT
    for f,field,reject in [(7,(J-center),0.),(6,(J-center)**2,4.)]:
        a=t[f]*J; h.k[f]=pos(1,eligible*field*np.cos(a))+reject*(ONE-pos(1,eligible));h.k[f+8]=pos(1,-eligible.astype(float)*field*np.sin(a))
        h.q[f]*=.25;h.q[f+8]*=.25


def flat_issue(c, *, reject=False, floor=False):
    # The *issue* code need not be the downstream match code: feedback is over
    # the original two tau IDs. 5*4*3*2=120. Ten thermometer cuts suffice
    # for the whole alphabet, on the four EXISTING operand-fetch values.
    hs=[next(h for h in c.heads if h.name==f'query {s}') for s in 'AB']; hdr=c.heads[1]
    def port(h,i):
        x=zero();x[NT+NP+c.port[h,i]]=1.;return x
    def flag(i):return port(hdr,i)
    common=-ONE-4*flag(0)+ANS-ONE+MASK-ONE
    formats=[flag(7)+flag(8)+common,flag(9)+common]; any_table=sum(flag(i) for i in (7,8,9))+common
    assert all(o=='tables' for o,_,_ in c.units[:18])
    # Old two sets of eight code lanes + one bias each, no other consumers.
    tail=c.units[18:];c.units=[]; c.owner='flat table issue'; K=12. if floor else 6.; M=5.
    codes=[(np.arange(120)//stride)%r for stride,r in zip((1,5,20,60),(5,4,3,2),strict=True)]
    def rail(z,lo,hi,gate,col):
        c.ramp(z-lo*ONE+4*gate,col/(hi-lo),sharp=96.)
        c.ramp(z-hi*ONE+4*gate,-col/(hi-lo),sharp=96.)
    families=[(T.A3,T.A4),(T.B3,T.B4)]
    bias=[logit([],0),logit([],0)]
    for h,fams in zip(hs,families,strict=True):
        for j,(r,v) in enumerate(zip((5,4,3,2),codes,strict=True)):
            h.v[j]=sum(token(ids,2*v[:len(ids)]/(r-1)-1) for ids in T.ALPHA.values()); x=port(h,j)
            for k in range(1,r):
                bit=v>=k; col=sum(logit(ids,M*(2*bit[:len(ids)].astype(float)-1)) for ids in fams)
                t=2*(k-.5)/(r-1)-1; w=.45/(r-1)
                if reject:
                    # No cancellation in a winner: both true IDs see ONLY the
                    # common family enable. Penalize the wrong side of each cut.
                    for sign in (-1,1):
                        wrong=sum(logit(ids, -12.*(bit[:len(ids)] if sign<0 else ~bit[:len(ids)])) for ids in fams)
                        c.ramp(sign*(x-t*ONE)+4*any_table,wrong,sharp=96.)
                else:
                    rail(x,t-w,t+w,any_table,col)
                    for g,ids in enumerate(fams):bias[g]+=logit(ids,M*(~bit[:len(ids)]))
        for g,ids in enumerate(fams):bias[g]+=logit(ids,M*K)
    for gate,y in zip(formats,bias,strict=True):rail(4*gate,-2.,-1.,zero(),y)
    shift=len(c.units)-18; c.legacy_fc1=[(u+shift,d,v) for u,d,v in c.legacy_fc1];c.units.extend(tail)


def issue_copy(c):
    # COPY emits absolute slot j on its first tick. Do not recover a public
    # integer from a 1/256 analogue slope and a k^2 bias. Each wrong binary
    # bit casts one negative vote; the true pointer gets only the common enable.
    from . import block,compact_string
    seq=c.units;start=next(i for i,(owner,_,_) in enumerate(seq) if owner=='common string/ISA ROM read')
    a=seq[start+1][1]/(64*6)-.5*ONE  # original canceler, add the same DXR condition below
    assert c.legacy_fc1[0][0]==start and c.legacy_fc1[1][0]==start+1
    c.units=[];c.owner='constant COPY pointer';p=np.arange(len(compact_string.PTR)); ids=compact_string.PTR
    c.ramp(ONE+2*a,logit(ids,80.),sharp=32.)
    for i in range(6):
        x=pos(3, 2*((J.clip(0,63)>>i)&1)-1);b=(p>>i)&1
        for s in (-1,1):c.ramp(s*x+2*a,logit(ids,-24.*(b!=(s>0))),sharp=32.)
    k=len(c.units);c.legacy_fc1=[(start+i,block.TCOPY,64./S.CW) for i in range(k)]+[(u+k-2,t,z) for u,t,z in c.legacy_fc1 if u>=start+2]
    c.units=seq[:start]+c.units+seq[start+2:]


def quiet_endpoint(c):
    # Veto large negative spans only after subtracting the *same* legal-gate
    # offset. While live, its derivative w.r.t. fractional header mass is zero.
    hdr=c.heads[1];flag=zero();flag[NT+NP+c.port[hdr,3]]=1.;flag[NT+NP+c.port[hdr,0]]=-4.
    legal=pos(0,J==0)-2*ONE+flag; j=next(i for i,u in enumerate(c.units) if u[0]=='whole-canvas DONE')+7
    owner,f,y=c.units[j]; C=1600.;B=.25
    c.units[j]=(owner,f+512*(B+800/C-800/60000)*ONE, y*(C/60000))
    c.owner='endpoint cancel';c.ramp(B*ONE+256*legal,logit([c.tk.S['HL']],-C),sharp=512.)


def build(profiles, flags, width):
    c=D.c5(profiles)
    if 'copy' in flags: protected_copy(c)
    if 'add' in flags: protected_copy(c,'reg add')
    if 'suffix' in flags: suffix(c)
    if 'chase' in flags: chase(c)
    if 'rom' in flags: chase_rom(c)
    if 'bound' in flags: bounded_rom(c)
    if 'flat' in flags: flat_issue(c,reject='reject' in flags,floor='floor' in flags)
    if 'reject' in flags and 'flat' not in flags:raise ValueError('rejection uses the mixed-radix issue code')
    if 'string' in flags: issue_copy(c)
    D.install(c)
    if 'dyck' in flags:
        # 0 versus slack >= 2/16 slots. Offset includes the WAIT competitor,
        # not just the zero of the endpoint ramp. (800 / 60000) is in slots.
        j=[i for i,(owner,_,_) in enumerate(c.units) if owner=='whole-canvas DONE'][7]
        o,f,y=c.units[j]; c.units[j]=(o, f+512*(1/16+800/60000-1/24)*ONE,y)
    if 'quiet' in flags:
        if 'dyck' not in flags:raise ValueError('quiet endpoint needs centred threshold')
        quiet_endpoint(c)
    c.retire='retire' in flags; c.hist_units='hist' in flags;c.wide_wire='wire128' in flags;c.status_tag='status' in flags
    if c.retire and 'skip' in flags:raise ValueError('choose one retirement rule')
    net,_=c.compile(width=512,factor_target=width,status_overlay=True,robust_ports=True)
    rail='rail' in flags
    E=net.ends.embed.weight.detach().numpy();n_tok=int(np.flatnonzero(E.any(0))[-1])+1 if 'mask' in flags else 0
    m=model.LFC(replace(net.config,done_slot=True,wire_rail=rail,port_skip='skip' in flags,mask_skip=n_tok)).eval()
    sd=m.state_dict(); sd.update(net.state_dict()); m.load_state_dict(sd)
    if rail:
        # Literal GELU difference before the high-fanout O / FC1 consumer. No
        # token tests. 0 and 2/9 are outside the transition by >7 sigmoidal units.
        pin=m.blocks[0].out.rail
        with torch.no_grad():
            pin[0].weight.fill_(128.); pin[0].bias.copy_(torch.tensor([-128/18,-128/6])); pin[2].weight.copy_(torch.tensor([[1/64,-1/64]]))
    layout=net.usage['port_layout']; lb=layout['input']+layout['pos_norm_fillers']+1
    fast=slice(lb,lb+1+layout['overlaid']); r=layout['late_gain']; b=m.blocks[0]
    if 'skip' in flags:
        # Release only the physical temporary file AFTER its FC1 read. Writable
        # E+P has no component here. This replaces both huge coda rescalings,
        # NOT a hook that removes the noise: all three residual seams still get noise.
        with torch.no_grad():
            b.skip_gain[fast]=0.;m.ends.readout.weight[:,fast]*=r
            b.mlp[2].weight[fast]/=r; b.mlp[2].bias[fast]/=r
            b.mlp[2].bias[-2:]=0.;m.ends.norm.weight/=r
        layout.update(late_gain=1.,coda_anchor=0.,allocation='diagonal-skip-retirement')
    if 'sparse' in flags:
        if 'floor' not in flags or c.retire:raise ValueError('sparse penalties need the mutually exclusive issue decoder')
        # A winner only reads zero penalties. Keep a single sparse physical
        # carrier per penalty and per common family bias (with opposite signs
        # on the two enable hinges). No SVD cancellation through the winner.
        units=[(c.old.units+i,y) for i,(owner,_,y) in enumerate(c.units) if owner=='flat table issue']; assert len(units)==44
        z=layout['logical']+2; bal=z+42; ref=bal+1; g=layout['late_gain']
        if ref>=width-2:raise ValueError('sparse issue does not fit')
        with torch.no_grad():
            assert not b.mlp[2].weight[z:ref+1].any() and not m.ends.readout.weight[:,z:ref+1].any()
            for i,(u,y) in enumerate(units):
                slot=z+(i if i<40 else 40+(i-40)//2); sign=-1. if i in (41,43) else 1.
                v=abs(y).max(); amp=v*g/256.;b.mlp[2].weight[:,u]=0.; b.mlp[2].weight[slot,u]=amp*sign;b.mlp[2].weight[bal,u]=-amp*sign
                m.ends.readout.weight[:,slot]=torch.from_numpy(y)/(amp*sign)
            m.ends.readout.weight[:,ref]=-m.ends.readout.weight[:,z:bal].sum(1)
    if n_tok:
        # Compile from the alphabet, not from cases. All higher Helmert columns
        # are constant on the token prefix; subtract that constant exactly.
        z=E[:,:n_tok].astype('float64');z-=z.mean(1,keepdims=True);y=(np.arange(len(z))==V.MASK).astype(float)
        read=np.linalg.lstsq(z,y,rcond=1e-7)[0];assert abs(z@read-y).max()<2e-6
        p=m.ends.pos.weight.detach()[:,:n_tok];assert (p-p.mean(-1,True)).abs().max()<1e-5 and not b.out.weight[:n_tok].detach().any()
        guard=b.mask_rest
        with torch.no_grad():
            guard.anchor.copy_(torch.from_numpy(z[V.MASK]));guard.rail[0].weight.copy_(torch.from_numpy(np.stack([32*read]*2)));guard.rail[0].bias.copy_(torch.tensor([-8.,-24.]));guard.rail[2].weight.copy_(torch.tensor([[1/16,-1/16]]))
    m.usage=dict(net.usage,front_rail_gelus=2*rail,skip_rail_gelus=2*bool(n_tok))
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('dst',type=Path);p.add_argument('--width',type=int,default=384);p.add_argument('--flags',nargs='*',choices=('rail','copy','suffix','chase','dyck','flat','retire','reject','floor','skip','hist','sparse','rom','add','wire128','bound','status','quiet','string','mask'),default=[]); a=p.parse_args()
    if a.dst.exists() or a.dst.suffix!='.safetensors' or CB.digest(a.parent) not in (D.PARENT,'5760d78ba42036af58e4b43da82988d5c4cdb298f53f87761c164bc95bb27cc7') or payload(a.parent)!='162febdfaf0516b1789f00d73d34ad21d70b8c76a976f5695c4598e00e52dd3c': raise ValueError('wrong C5 source or unsafe destination')
    torch.set_num_threads(1); torch.manual_seed(0); src=checkpoint.load(a.parent); profiles=D.inherit_c5(src); m=build(profiles,set(a.flags),a.width)
    info=CB.save_checked(m,src,a.dst); info.update(usage=m.usage,flags=a.flags,parent_sha256=CB.digest(a.parent),payload=payload(a.dst)); print(json.dumps(info))

if __name__=='__main__':main()
