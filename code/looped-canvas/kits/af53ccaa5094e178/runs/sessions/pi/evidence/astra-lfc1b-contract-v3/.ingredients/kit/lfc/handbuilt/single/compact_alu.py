"""Share IR/ANS target mux and replace per-digit triangle banks by a ruler.
Operate on instructions, never sample logits. Return raw per-unit logit columns
for the rank allocator; the stock softmax, not Python, picks the digit.
"""
import numpy as np
from .general_compiler import logit
from . import isa_single as S
from ... import vocab as V


def fold(c,*,jump=False,digits=False):
    n=c.old; drop=set(); writes={}
    group=lambda k:[i for i,g in enumerate(n.unit_owner) if g==k]
    if jump:
        ir,an=group('IR jump'),group('ANS jump')
        for a,b in zip(an,ir,strict=True):
            if not np.array_equal(n.W2[:,a],n.W2[:,b]): raise ValueError('incompatible jump writes')
            n.W1[a,S.IRROW]+=S.BETA*2/S.CR
        cn=next(i for i in group('IR fetch') if n.W2[S.SOLO['CN'],i]!=0)
        n.W2[:,cn]*=8            # IR of CALL still emits CN, not the speculative target
        drop.update(ir)
    if digits:
        d=np.arange(10); C=140.; factor=C/S.BETA
        for g in ('reg copy','mem','reg add'):
            # mem has a separate family gate before its 12 threshold ramps.
            idx=group(g)[1:] if g=='mem' else group(g)
            if len(idx)!=(21 if g=='reg add' else 12): raise ValueError(g)
            # m=0 input encodes x+M(G-needed). Build a paired gate-only lane at G=needed.
            u0,u1=idx[:2]; n.W1[u1,S.POS]+=S.BETA/S.CR
            n.W1[u0]=n.W1[u1].copy(); n.W1[u0,S.SY]-=S.BETA/S.CW
            if g=='reg add': n.W1[u0,S.VAL]-=S.BETA*np.arange(10)/S.C2
            writes[u1]=logit(V.DIGITS,2*d*factor); writes[u0]=logit(V.DIGITS,(4-d*d-2*d)*factor)
            keep={u0,u1}
            if g=='reg add':
                # s %= 10: two more ramps represent 1[s >= 10] on integer sums 0..18.
                for i,sign in ((idx[10],-1),(idx[11],1)):
                    writes[i]=logit(V.DIGITS,sign*20*d*factor); keep.add(i)
            n.W2[:,idx]=0.; drop.update(set(idx)-keep)
    keep=[i for i in range(n.units) if i not in drop]; num=len(keep); remap={u:i for i,u in enumerate(keep)}
    n.W1[:num]=n.W1[keep].copy(); n.W2[:,:num]=n.W2[:,keep].copy(); n.W1[num:]=0.; n.W2[:,num:]=0.
    n.units=num; n.unit_owner=[n.unit_owner[i] for i in keep]
    c.damp=[(remap[u],f) for u,f in c.damp if u in remap]
    c.digit_writes=[(remap[i],v) for i,v in writes.items()]
