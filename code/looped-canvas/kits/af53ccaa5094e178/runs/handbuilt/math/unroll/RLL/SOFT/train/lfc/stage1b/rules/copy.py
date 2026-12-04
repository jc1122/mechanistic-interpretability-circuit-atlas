"""One-tick point repairs: COPY, REVERSE (through n=80, 96 answer slots), BIND (48 records).

Only fixed tokens, public segment positions and RoPE supply operands. Stock wires have
no scratch. No incumbent-dependent issue, pointer token, extra pass or Python halt test.
Each valid input has a constant *decoded* postimage, so all supported output IDs are fixed.

Ledger (additional to the D480 Route-A core; one ordinary rank-pack):
* One scope head, four V lanes: winning fixed header POSITION, three header IDs. BOS
  wins on another header; scratch[0] and oversized geometry veto. Only the position
  bit inhibits base transitions; a forged ID in a writable cell cannot seize the bank.
* Two source heads, 10 letter V's/10 GELUs each. COPY: absolute 7-bit index + parity
  in four slow rotary planes (transposed per segment, anchor n=42). REVERSE: relative
  peak at distance 2j+2 (pairs 0..4). No threshold on absolute peak height, no pointer
  and no boundary decoder with 63 slopes. Spent padding reads need not name a source.
* Two EQ-position heads, 12+8 V's. Compare floor(j/8) then j mod 8 to the immutable
  length in the same coordinates; grouped signs have weights 2 and 1. 40 gated hinges
  (two per sign), only an EMPTY write. No changing query token can manufacture EQ.
* BIND: ten heads (one per possible query digit), seven V's each: six signed record
  bits and key presence. A MISMATCH at relative distance 2 (the query digit) wins;
  all OTHER mismatches lose. The nine inactive heads read the odd query (zero bits),
  the tenth reads the LAST matching even key by recency. Four bank heads read twelve
  column masses + a BOS mass each. Mass ratio to BOS codes the value digit. Three
  mux GELUs per record (144 total) join the selected index with the value on THIS
  tick. Each pointer mismatch costs a nonpositive bit-distance, even off wire.
* Three monitor receipts (no private STATUS write): active=scope+header[skill]-1,
  post violations=unstable=0 from the input-only projection, not from an incoming
  alphabet/clock. +19 heads, +166 V lanes, +204 payload GELUs; monitor charges one
  WAIT + four GELUs/reporter, retires 12 old writes. No change to old Q/K/V rows.

Value gains below are dual changes of units BEFORE the rank pack, not new runtime
rails: increase the issued V and divide its private logical FC1 reader. This puts
real amplitude on the command file so a 1% shock there needn't impersonate an operand.
"""

import numpy as np

SKILLS = ('copy', 'reverse', 'bind')


def compile(ctx):
    from lfc import vocab as V
    from lfc.handbuilt.single import core
    from lfc.handbuilt.single.general_compiler import ANS, J, ONE, logit, pos, token, zero
    from .monitor import ports

    th = core.THETA
    mon = pos(0, J == 0)

    def read(h, source, gain):
        a = h.read(source)
        h.v[-1] *= gain
        return a/gain

    # Defensive scope on the public schema, not token-family membership at a writer.
    wire = ctx.head('scratchless header')
    wire.q[7] = 100 * ONE
    wire.k[7] = (pos(1, J == 1) + 1.5 * pos(1, J == 0) + 3 * pos(2, J == 0)
                 + 4*pos(1,J==101) + 6*pos(3,J==96) - 2*(ANS+mon)
                 + token([V.COPY, V.REVERSE, V.BIND]))
    ours = read(wire,pos(1,J==1),32.)
    tags = {s: read(wire,token([tid]),32.) for s,tid in zip(SKILLS,(V.COPY,V.REVERSE,V.BIND),strict=True)}
    ctx.gate_base(-1e5*ours)
    gates = {s: ours+flag-2*ONE-mon for s,flag in tags.items()}

    def letters(h, gate):
        for t in V.LETTERS:
            x=read(h,token([t]),16.)
            ctx.ramp(x-.5*ONE+gate,logit([t],600.))

    # Four complex planes carry an 8-sign distance-2 code. Common STATUS
    # translation cancels; residual phase = theta*(n-42), not theta*column.
    def bits(a):
        u=[2*((a>>b)&1)-1 for b in range(7)]
        return [*u, np.prod(u,axis=0)]

    cp=ctx.head('absolute letter parity frame')
    a,b=bits(J),bits((J-2).clip(0,127)); eligible=(J>=2)&(J<130); live=(J<96)
    for t,f in enumerate(range(4,8)):
        q=(a[2*t]+1j*a[2*t+1])*np.exp(-1j*th[f]*(45+J))
        k=(b[2*t]+1j*b[2*t+1])*np.exp(-1j*th[f]*J)
        cp.q[f],cp.q[f+8]=pos(3,40*live*q.real),pos(3,40*live*q.imag)
        cp.k[f],cp.k[f+8]=pos(1,eligible*k.real),pos(1,eligible*k.imag)
    letters(cp,gates['copy'])
    rv=ctx.head('reflected letter')
    rel=(3,2,1,1,1)
    for f,weight in enumerate(rel):
        q=64*weight*np.exp(-1j*th[f]*(2*J+2))
        rv.q[f],rv.q[f+8]=pos(3,live*q.real),pos(3,live*q.imag)
        rv.k[f]=pos(1,J>=2)
    letters(rv,gates['reverse'])

    key_col = (J>=2)&(J<98)&(J%2==0)
    rec = (J-2)//2
    signs = [2*((rec>>b)&1)-1 for b in range(6)]
    selected=[]; present=zero()
    for d,t in enumerate(V.DIGITS):
        h=ctx.head(f'last key {d} or query sink')
        mismatch = ONE - token([t])
        for f,weight in [*enumerate(rel),(7,-7.4)]:
            phase=900*weight*np.exp(-2j*th[f]); h.q[f],h.q[f+8]=phase.real*ONE,phase.imag*ONE
            h.k[f]=mismatch
        h.q[6],h.k[6]=ONE,pos(1,key_col*(14+8*rec))
        # Don't leave large V codes in the old ISA's normalization cross-term.
        h.q[5],h.k[5]=ONE,3e4*(pos(1,J==1)-token([V.BIND])+2*pos(2,J==0)-2*(ANS+mon))
        bits_d=[read(h,pos(1,key_col*s),48.) for s in signs]
        selected=bits_d if not selected else [u+v for u,v in zip(selected,bits_d,strict=True)]
        present+=read(h,pos(1,key_col),48.)

    k=np.arange(10)-4.5; col=logit(V.DIGITS,16000.*2*k); bias=logit(V.DIGITS,16000.*(8-k*k-11*k))
    for g in range(4):
        h=ctx.head(f'value masses {g}'); odd=(J>=3)&(J%2==1); record=(J-3)//2
        use=odd&(record//12==g); bos=pos(1,J==0)
        h.q[7]=ONE
        h.k[7]=(-64.*(ONE-bos-pos(1,use))+np.log(8.)*bos+token(V.DIGITS,np.log(1.+np.arange(10)))
                +160*(pos(1,J==1)-token([V.BIND])+2*pos(2,J==0)))
        mass=[read(h,pos(1,odd&(record%12==j)),1024.) for j in range(12)]
        b=read(h,bos,1024.)/8
        for j,x in enumerate(mass):
            r=12*g+j; agree=sum((1 if (r>>bit)&1 else -1)*z for bit,z in enumerate(selected))
            # Never positive in the logical code, even when multiple even keys
            # were selected off-task. No 64x amplification of an analog enable.
            gate=agree-6*present+2*gates['bind']
            ctx.mux(gate,[(x,col),(b,bias)],bound=1.)

    length=(J-2).clip(0,255); string_gate=ours+tags['copy']+tags['reverse']-2*ONE-mon
    for div,rad,w in ((8,12,2),(1,8,1)):
        h=ctx.head(f'fixed length / {div}')
        h.q[7],h.k[7]=100*ONE,pos(1,1.)+token([V.EQ])
        for v in range(rad):
            # If n=96, the group is 12, above every admitted slot. No wrap.
            rhs=(np.sign(v-length//div) if div==8 else np.where(v>=length%8,1,-1))
            a=read(h,pos(1,rhs),32.); row=pos(3,live&((J//div)%rad==v))
            for s in (-1,1):
                ctx.ramp(s*a+row+2*string_gate-1.5*ONE,logit([V.EMPTY],s*w*2200.))

    lanes={'scratchless_scope':ours, **{f'last_bit_{i}':x for i,x in enumerate(selected)}}
    for s,flag in tags.items():
        lanes.update(ports(s,active=ours+flag-ONE,violations=zero(),unstable=zero()))
    return {'skills':list(SKILLS),'lanes':lanes}


def check(canvas):
    """Independent judge; never imported by the exported network."""
    from lfc.stage1b.checkers import compile_row
    s=canvas['skill']
    if s not in SKILLS: raise ValueError(f'not a string/bind skill: {s}')
    return compile_row(s,canvas['tokens'],canvas['kind'],abi='proof').check(canvas['writable']).violations
