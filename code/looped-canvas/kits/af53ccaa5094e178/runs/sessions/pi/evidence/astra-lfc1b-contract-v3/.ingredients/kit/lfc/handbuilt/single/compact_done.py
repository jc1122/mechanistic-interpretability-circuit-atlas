"""C5 + a single H2 status slot. Hand assembly only, never a forward hook.

STATUS reads the draft being consumed. To signal the *same* pass that first
finishes (not one pass late), also recognize certified last transitions. The
chase clock is writable and is not quietly dropped from 'canvas'. No labels,
external time, task argument, optimizer, profile fitting or extra vocabulary.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from . import compact_alu, compact_build, compact_reads, compact_string, core, general, general_chase, general_tables, isa_single as S
from .general_compiler import ANS, SCR, J, NP, NT, ONE, logit, pos, token, zero
from ... import checkpoint, vocab as V
from ...model import LFC
from ...status_wire import DONE

PARENT = 'dd4aa2eb113725d236a79e749899ccdcdf148bc0f7b7fd95d04047c0f82d90d1'


def inherit_c5(m):
    """The only non-hand constants. Evaluate C5's existing token contribution,
    *not* the Q for a full prompt. The ISA token features have LN scale SC;
    at Q there is neither an attention output nor a position-dependent term in E.
    PTR(y) and I(0) activate exactly the respective relative profiles in pairs 0:5.
    """
    c=m.config
    if (c.width,c.heads,c.mlp_mult,c.bank_size,c.done_slot)!=(384,24,1,1,False):
        raise ValueError('not the certified compact ABI')
    emb=m.ends.embed.weight.detach().double().numpy()
    q=m.blocks[0].q.weight.detach().double().numpy().reshape(24,16,384)
    def read(h,t):
        v=q[h]@emb[t]*(core.SC/4)
        return np.r_[v[:5],-v[8:13]]
    tk=S.Tok(); qp=read(9,tk.I[0]); pp=np.stack([read(7,t) for t in tk.PTR])
    a=np.outer(np.arange(S.DMAX+1),core.THETA[:5]); phase=np.c_[np.cos(a),np.sin(a)]
    def margin(x,cases):
        s=np.r_[phase@x,0.]; gaps=[]
        for k,b in cases:
            y=s+b; gaps.append(y[k]-np.delete(y,k).max())
        return float(min(gaps))
    gaps=dict(qread=margin(qp,S.qread_cases()),ptr=min(margin(p,S.ptr_cases(j)) for j,p in enumerate(pp)))
    if gaps['qread']<19.5 or gaps['ptr']<35.2: raise ValueError(f'not C5 ISA profiles: {gaps}')
    return dict(qread=qp,ptr=pp,margins=gaps)


def c5(profiles):
    c=general.assemble(fixed_profiles=profiles,share_wire=True,share_key=True,hop_residue=True,
                       share_scan=True,latch_query=True,share_hist=True,merge_string=True)
    compact_reads.wire_entry(c); compact_reads.query_on_inc(c); compact_reads.query_on_inc(c,second=True)
    compact_alu.fold(c,jump=True,digits=True)
    return c


def install(c):
    mon=pos(0,J==0); c.owner='whole-canvas DONE'
    assert c.tk.S['HL']==DONE
    # C5's three scalar chase field readers use only pairs 6,7. At STATUS
    # the old query has a constant positional offset but none of the three
    # possible status tokens (MASK/EMPTY/HL) is a chase field address.
    def head(name): return next(h for h in c.heads if h.name==name)
    def pool(name,penalty):
        h=head(name); assert not h.q[[5,13]].any() and not h.k[[5,13]].any()
        for row in h.q:
            assert row[V.MASK]==row[V.EMPTY]==row[DONE]
            row-=(row[V.MASK]+row[NT])*mon
        h.q[5],h.k[5]=-160*mon,penalty
        return h
    avg=pool('units / small successor',ONE-ANS) # every answer key scores ZERO, all distances
    hdr=head('header or scratch[0]'); wire=head('BOS/GET multiplicity')
    def port(h,j):
        x=zero(); x[NT+NP+c.port[h,j]]=1.; return x
    scratch=port(hdr,0); multi_get=4.5*port(wire,0) # 0 on ISA, 1 chase, >= 1 on parsers
    copy,reverse,dyck,count,sort,bind,s5,z60,add=(port(hdr,j) for j in range(1,10))
    assert np.array_equal(hdr.v[0],SCR) and np.array_equal(hdr.v[3],token([V.DYCK]))
    assert np.array_equal(wire.v[0],token([V.BOS,V.GET],[1,-1/3]))
    legal=lambda flag: flag-ONE-4*scratch
    # Disable all *previous* transitions on the new role. Leave layers and all
    # nonstatus gates untouched. No default-off status bias on an old row.
    c.inhibit(range(c.old.units+len(c.units)), -1e5*mon)
    c.ramp(mon-.5*ONE,logit([V.EMPTY],1600.))
    def ready(mass,g):
        c.ramp(mass-(1-1/128)*ONE+4*(mon-ONE+g),logit([DONE],3e5),sharp=1024.)
    def mass(*parts): return avg.read(token(set().union(*parts)))
    digits=mass(V.DIGITS)
    # Pointer/EMPTY -> final letter/EMPTY on this pass; no accidental early
    # release on the table two-hot or the remapped S5 Dyck walker.
    ready(mass(V.LETTERS,[V.EMPTY],compact_string.PTR),legal(copy+reverse))
    ready(mass(*general_tables.RHO,V.S5,V.Z60,V.DIGITS),legal(s5+z60+add))
    ready(mass(V.DIGITS,V.THOUGHT[:33]),legal(count))
    ready(mass(V.DIGITS,V.THOUGHT[32:64]),legal(bind))
    # Sort always emits every order statistic on the first pass, without a pointer.
    ready(ONE,legal(sort))
    ready(digits,legal(dyck))

    # Nonfinal Dyck pairs enter and leave together at both endpoints. All
    # live walks have age l, actual span >= l. ALL return on this tick iff
    # E[close_index] - E[open_index + l] = 0. If one is longer, the gap is
    # >= 2/16 for n<=32. Repeating each endpoint for its two decimal digits
    # does not change either mean. Missing groups must fail closed (BOS fallback).
    states,d,age,_=compact_reads.dyck_states(); states=np.array(states)
    def endpoints(name,direction):
        ids=states[d==direction]; reject=2*ONE-ANS-token(ids)-1.8*token([V.BOS])
        h=pool(name,reject)
        value=pos(3,(J//2).clip(0,31))-direction*64*token([V.BOS])
        if direction==1: value+=token(ids,age[d==1])
        return h.read(value)
    left=endpoints('hops / large units',1); right=endpoints('tens / large tens',-1)
    c.ramp(left-right+ONE/24+256*(mon-ONE+legal(dyck)),logit([DONE],6e4),sharp=512.)

    # At ISA Q(r) ANS and a real HL in the IR position, this very tick reads
    # register r as a digit. An HL elsewhere or Q alone is not a certificate.
    # Preserve NB's old positional queries and use its previously unused pair 7.
    nb=c.head('IR completion on NB'); idx=c.old.heads.index('NB'); nb.over=(idx,c.w.chans[idx])
    cols=pos(2,(J==7)|(J==21))
    nb.q[7],nb.k[7]=-160*mon,2*ONE-cols-token([DONE])-1.8*token([V.BOS])
    ir=nb.read(cols); isa=scratch-ONE-multi_get
    ready(digits,isa); ready(mass(c.tk.Q),isa+ir-ONE)
    # Chase's answer can be correct while scratch[0] continues to change.
    # VALUE(10)->END is its last tick. This deliberately does not report a
    # fictitious whole-canvas halt by 2x when that read precedes tick 22.
    clock=general_chase.Schedule(general_tables.TAU_IDS).clocks
    ready(hdr.read(token(clock[-2:])),4*(scratch-ONE)+multi_get-ONE)
    return c


def build(profiles,width=384,*,robust_ports=False):
    c=install(c5(profiles)); m,_=c.compile(width=512,factor_target=width,status_overlay=True,robust_ports=robust_ports)
    marked=LFC(replace(m.config,done_slot=True)).eval(); marked.load_state_dict(m.state_dict()); marked.usage=m.usage
    return marked


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('parent',type=Path); p.add_argument('dst',type=Path)
    p.add_argument('--robust-ports',action='store_true',help='1/16 command writes and matched late code at D384')
    a=p.parse_args()
    if compact_build.digest(a.parent)!=PARENT or a.dst.suffix!='.safetensors' or a.dst.exists():
        raise ValueError('wrong C5 source or unsafe destination')
    torch.set_num_threads(1); src=checkpoint.load(a.parent); profiles=inherit_c5(src); m=build(profiles,robust_ports=a.robust_ports)
    receipt=compact_build.save_checked(m,src,a.dst)
    receipt.update(parent_sha256=PARENT,usage=m.usage,inherited_margins=profiles['margins'])
    print(json.dumps(receipt,indent=1))

if __name__=='__main__': main()
