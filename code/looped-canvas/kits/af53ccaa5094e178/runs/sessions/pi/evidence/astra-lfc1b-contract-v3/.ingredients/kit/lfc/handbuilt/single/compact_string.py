"""One common absolute read for copy, reverse and the interpreter's ROM field 0.
Adapted from compress-v1's two-tick string-address proposal: here ROMOP (not ROMB)
shares the read, and only the old token-based comparator at DXR is retained.
"""
import numpy as np
from . import block, core, isa_single as S
from .general_compiler import J, MASK, ONE, logit, pos, token
from ... import vocab as V

PTR=V.S5[:64]


def install(c,gates,end):
    n=c.old; cp=n.heads.index('COPYSRC'); dest=n.heads.index('DEST')
    if cp!=len(n.heads)-1 or c.w.chans[dest]!=15: raise ValueError('unexpected legacy layout')
    n.heads.pop(); c.w.chans.pop(cp)
    n.Q[dest,:,block.RVQ]=0.; n.Kc[dest,:5]=0.; n.K[dest,:5,S.BOSF]=0.
    n.Vv[dest,5:]=0.; n.O[:,dest,5:]=0.; c.w.chans[dest]=5
    P=n.P[3*core.SEG:]; P[:,block.CPQ]=0.; P[:,block.RVQ]=0.; P[:,S.NR1]=np.hypot(block.A_CP,block.A_RV)/2
    keep=[i for i,g in enumerate(n.unit_owner) if g not in ('copy','reverse')]; remap={k:i for i,k in enumerate(keep)}
    u=len(keep); n.W1[:u]=n.W1[keep].copy(); n.W2[:,:u]=n.W2[:,keep].copy(); n.W1[u:]=0.; n.W2[:,u:]=0.
    n.units=u; n.unit_owner=[n.unit_owner[i] for i in keep]; c.damp=[(remap[k],f) for k,f in c.damp if k in remap]
    c.owner='common string/ISA ROM read'; c.legacy_fc1=[]
    # Pointer(x) reads fixed column x+2. Its token query is disjoint from I(ip).
    h=c.head('letter lane on ROMOP'); old=n.heads.index('ROMOP'); h.over=(old,c.w.chans[old])
    k=np.arange(64); letters=np.arange(10)
    for f,w,om in zip(S.ROM_PAIRS,S.ROM_W,S.ROM_OMEGA,strict=True):
        a=(k+1)*om-67*core.THETA[f]; z=.25*S.ROM_AMP*w
        h.q[f]=token(PTR,z*np.cos(a)); h.q[f+8]=token(PTR,z*np.sin(a))
    letter=h.read(token(V.LETTERS,letters)); j=pos(3,J.clip(0,63))
    for name,flag,address in [('copy',block.TCOPY,j),('reverse',block.TREV,end-3*ONE-j)]:
        idx=len(c.units)
        c.mux(2*gates[name]+MASK-2*ONE,[(address/256,logit(PTR,2*k*256*35.))],logit(PTR,(6-k*k)*35.))
        for i in range(idx,len(c.units)):
            c.legacy_fc1.append((i,flag,64*6/S.CW))  # require old DXR in-range bit as well as MASK
    both=gates['copy']+gates['reverse']+ONE      # 0 on either string header
    c.mux(both+token(PTR)-ONE, [(letter/10,logit(V.LETTERS,2*letters*10*180.))],logit(V.LETTERS,(4-letters**2)*180.))
