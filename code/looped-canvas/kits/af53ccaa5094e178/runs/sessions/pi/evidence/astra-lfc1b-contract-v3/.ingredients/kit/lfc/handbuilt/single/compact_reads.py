"""More physical head sharing without a new pass, state token or readout. Build-time only."""
import numpy as np
from . import core, isa_single as S
from .general_compiler import J, pos
from ... import vocab as V


def copy_on_rom(c):
    n=c.old; h=n.heads.index('ROMOP'); cp=n.heads.index('COPYSRC')
    if cp!=len(n.heads)-1 or not np.array_equal(n.K[h],n.K[cp]):
        raise ValueError('copy and ROM do not share absolute key geometry')
    if not np.array_equal(n.Vv[h,:8],n.Vv[cp,:8]): raise ValueError('letter lanes changed')
    # When I(i) is present it wins over the absolute j+2 letter query. On the
    # string wire writable inputs are MASK, letters or EMPTY, none writes IPA.
    n.Q[h]=512.*n.Q[h]+n.Q[cp]
    for i in range(10):
        ch=i if i<8 else i+3  # ROMOP lanes 8:11 are numeric opcodes
        n.Vv[h,ch]=n.Vv[cp,i]
        n.O[:,h,ch]+=n.O[:,cp,i]
    c.w.chans[h]=13
    n.heads.pop(); c.w.chans.pop(cp)


def wire_entry(c):
    # The joint block has an independent ISA/strings wire discriminator, so the
    # old predecessor probe is redundant: on an ISA answer it is always scratch,
    # on the valid or padding slots of a string it is never scratch.
    n=c.old; rows=np.flatnonzero(n.W1[:n.units,S.KPREV]); kinds=[n.unit_owner[i] for i in rows]
    if sorted(kinds)!=['empty','init']: raise ValueError(f'KPREV users changed: {kinds}')
    for i,group in zip(rows,kinds,strict=True):
        if group=='init': n.W1[i,S.POS]+=n.W1[i,S.KPREV]*S.CW/S.CR
        n.W1[i,S.KPREV]=0.


def dyck_states():
    d,l,z=np.array([(d,l,z) for d in (-1,1) for l in range(1,32) for z in range(2-l%2,7,2)]).T
    forbidden=set(V.THOUGHT[32:64])|set(V.THOUGHT[140:236])
    ids=[t for t in (*V.THOUGHT,*V.S5) if t not in forbidden][:len(d)]
    return ids,d,l,z


def query_on_inc(c,*,second=False):
    name,slot,d0=('query B','XCH',2) if second else ('query A','INC',3)
    h=next(h for h in c.heads if h.name==name)
    # INC's ISA answer already reads relative position 3. Extend the same query
    # to d=3+j on the multi-answer parser wire. ISA always has j=0. The value
    # lanes are distinct (7 old + 4 table codes); there is one QK softmax.
    dst=c.old.heads.index(slot); h.over=(dst,c.w.chans[dst]); h.q[:]=0; h.k[:]=0
    if h.over[1]+len(h.v)>16: raise ValueError(f'{name} does not fit {slot}: latch the count query first')
    for f,w in enumerate(S.REL_W):
        a=core.THETA[f]*d0; b=core.THETA[f]*(d0+J)
        h.q[f]=pos(3,20*w*(np.cos(b)-np.cos(a)))
        h.q[f+8]=pos(3,-20*w*(np.sin(b)-np.sin(a)))
