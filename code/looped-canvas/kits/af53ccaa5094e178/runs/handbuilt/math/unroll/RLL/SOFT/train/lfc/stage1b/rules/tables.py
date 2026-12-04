"""Hand-built ordered-pair lookup on the stock zero-scratch table wire (<=40 records).

The immutable operands are fetched each pass. Neither a rho's ordinal nor a
terminal value is an address on commit. MASK still issues the historical soft
unordered A/B pair, and an A-tag draft still issues rho. All other incoming
codes, including a forged rho, are overwritten from the two fixed fields.
The different implementations of the 3- and 4-stride address run together;
there is no task/length switch, arithmetic teacher, checker or hook in tick.

Unpacked ledger (16 lanes/head; D480 Route-A core with 24 assigned heads,
465 parallel GELUs and four serial rail GELUs):
* Five immutable-GET extent heads (70 V), two header/BOS/scratch switches
  (2 V each) for the committing slot, one pending-slot/BOS switch (1 V)
  for STATUS. Header classes and scratch presence reuse parent V lanes.
* For each stride, operand and coordinate, three <=16-colour banks. Read
  qmass - M*rmass per record, and subtract the SAME mass contrast on an
  address with no content score. A shared shift of log-odds then cancels on
  a hit. For stride 3, 4 integer coordinates with fixed sum, plus reference
  (30 heads, 400 V); for stride 4, 3 plus reference (24 heads, 320 V).
  On clean fixed records any mismatch has a positive exponential cost
  across the coordinates. GET and the opposite alphabet are NOT records.
* Value reads: 15 heads / 200 V for 5-D sum-zero 600-cell, 9 heads / 120 V
  for 3-D sum-zero digit circle. Each is a soft value-vs-BOS odds contrast
  on one value coordinate per record. The two ADD slots select different
  physical columns. Five or three GELUs per record pass the winning vector
  through; a common active intercept drops out against every codeword.
  320 GELUs plus 3 family offsets; 15 obsolete value muxes retired. A
  64x value on the commit switch inhibits the original program at commit,
  including its wrong-ISA/other-table emissions under residual shocks.
* No change to public need=3, blank reads at 6 and 12; no extra scratch,
  hidden memory or halted feedback. Only monitor.py writes HL or WAIT.

At commit the per-record hinge opens at score + .065, modulated by .060
of a signed value lane. The smallest measured clean lead over a wrong
record was .2992 on the four-row old/long deck. The separate tick-2 ADD
field-B QK witness retains 4.0034 nats (seed-42 t16, H15, column 71).
These are sampled consumer margins, not certified Gaussian radii. See
runs/analysis/reads/lfc_stage1b/tables.md for the noise/quant limits.
"""
from itertools import product
import numpy as np

SKILLS=('s5_table','z60_table','add_table')
N=40


def codes(s):
    n,hi,total=(4,5,10) if s==3 else (3,3,4)
    pts=sorted((p for p in product(range(hi+1),repeat=n) if sum(p)==total),
               key=lambda u:(max(abs(i-total/n) for i in u),u))
    return np.array(pts)-total/n


def compile(ctx):
    from lfc import vocab as V
    from lfc.handbuilt.single import core, general_tables as T
    from lfc.handbuilt.single.general_compiler import ANS, J, MASK, ONE, PROMPT, SCR, logit, pos, token, zero
    from lfc.handbuilt.common import code4
    from . import monitor

    def read(h,form,gain):
        # Signed difference at V, BEFORE the command file; its reciprocal at
        # the consumer. In particular a true hit writes ~zero on each compare.
        norm=max(1.,abs(form).max())
        x=h.read(form); h.v[-1]*=norm*gain
        return x/(norm*gain)

    def flat(h,form):
        # Flatten the content gain vs RoPE distance to fourth order.
        for f,coef in ((6,-1/9),(7,10/9)):
            h.q[f]=coef*ONE; h.k[f]=form

    header=next(h for h in ctx.heads if h.name=='header or scratch[0]')
    hdr={s:ctx.read_at(header,token(ids)) for s,ids in T.ALPHA.items()}
    scratch=ctx.read_at(header,SCR); prep=MASK+token([*T.A3,*T.A4])
    labels={3:(V.S5,V.Z60),4:(V.DIGITS,)}; bos=pos(1,J==0); first=pos(1,J==1)
    # Never let the original value read copy an unchecked in-family rho.
    retired=0
    for i,(owner,x,y) in enumerate(ctx.units):
        if owner=='tables' and np.any(y) and set(np.flatnonzero(y))<=set((*V.S5,*V.Z60,*V.DIGITS)):
            ctx.units[i]=owner,x,np.zeros_like(y);retired+=1
    if retired!=15:raise ValueError(f'not the three dedicated value muxes: {retired}')

    # Predicate used solely to suppress records NOT preceding the immutable
    # separator. Values are 0 (not 1 minus a noisy written unit) on valid rows.
    get=ctx.head('pre-GET extent'); get.q[7],get.k[7]=96*ONE,PROMPT+token([V.GET])+2*SCR
    ext={}
    for i,k in enumerate(sorted(set(s*r+1 for s in (3,4) for r in range(N)))):
        if i and i%16==0:
            other=ctx.head(f'pre-GET extent {i}'); other.q[:],other.k[:]=get.q,get.k;get=other
        ext[k]=read(get,pos(1,J<=k),32.)
    theta=core.THETA
    for stride,alph in labels.items():
        alphabet=list(t for a in alph for t in a); book=codes(stride); n=book.shape[1]
        # AND of exact header class, no scratch, answer role, not an incoming
        # MASK/tau-A. The selected fixed header has veto value *zero*. The
        # other legal answer fields are NOT checked for their value family.
        sw=ctx.head(f'commit {stride}');sw.q[7],sw.k[7]=100*ONE,first+token(alphabet)+5*SCR
        sw.q[6],sw.k[6]=160*ONE+160*(prep+ONE-ANS),bos
        veto=read(sw,ONE-first,64.)
        # Same control as veto, opposite polarity. Use its own zero-baseline
        # read so that on other wires no large force depends on 1 - a mass.
        ctx.gate_base(-2e5*read(sw,first,64.))
        d=[zero() for _ in range(N)]; prior=512. if stride==3 else 256.; rad=.6 if stride==3 else .8
        for side in range(2):
            qcol=pos(1,(J>=2)&((J-2-side)%stride==0)); dist=3-side
            for lo in range(0,N,16):
                nums=np.arange(lo,min(lo+16,N)); loc=1+stride*nums+side; use=pos(1,np.isin(J,loc))
                for j in range(-1,n):
                    # j=-1 is a normalization reference on THE SAME address:
                    # removes a common shift of query-vs-record odds under
                    # normalization of a perturbed writable input.
                    h=ctx.head(f's{stride} k{side} coord{j} bank{lo}'); f=4;th=theta[f]
                    form=zero() if j<0 else sum(token(a,rad*book[:len(a),j]) for a in alph)
                    valid=token([*alphabet,V.BOS]); flat(h,form-100*(ONE-valid)-80*(ONE-use-qcol-bos)+np.log(prior/32)*bos+200*SCR)
                    # Only the query residue has a recency slope. At the two
                    # query offsets the score is log(prior); earlier slots
                    # on that residue lose at least 3*5 nats. Legitimate
                    # record scores have NO distance slope or suffix notch.
                    h.q[f]=np.cos(th*dist)*ONE+pos(3,(J==1)*(np.cos(th*(dist+1))-np.cos(th*dist)))
                    h.q[f+8]=-np.sin(th*dist)*ONE+pos(3,(J==1)*(np.sin(th*dist)-np.sin(th*(dist+1))))
                    h.k[f]=np.log(prior)*qcol; h.k[f+8]=-5/th*qcol
                    for r,i in zip(nums,loc,strict=True):
                        x=read(h,qcol-prior*pos(1,J==i),16.)
                        d[r]+=(1 if j>=0 else -n)*x
        # Encode the matched VALUE, not either operand. Separate per-axis
        # normalizers; BOS odds 128 constrain their ratio. A common shift to
        # all coordinates vanishes against the sum-zero readout code.
        if stride==3: values=code4(120)@core.basis(6)[:-1].T
        else:
            a=np.arange(10)*2*np.pi/10
            values=np.stack([np.cos(a),np.sin(a)],axis=1)@core.basis(4)[:-1].T
        for lo in range(0,N,16):
            nums=np.arange(lo,min(lo+16,N)); ids=3+stride*nums
            for j in range(values.shape[1]):
                h=ctx.head(f's{stride} value coord{j} bank{lo}'); slot1=pos(3,J==1) if stride==4 else zero()
                content=sum(token(a,np.log(1.+.8*values[:len(a),j])) for a in alph)
                flat(h,content-80*(ONE-token([*alphabet,V.BOS]))+np.log(128.)*bos+200*SCR)
                for f,slot,columns in ((4,ONE-slot1,ids),(5,slot1,ids+1)):
                    # Pre-rotate a negative other-column score, so out-of-
                    # range and nonprompt keys stay excluded at the long read.
                    miss=ONE-bos-pos(1,np.isin(J,columns));th=theta[f]
                    h.q[f],h.q[f+8]=np.cos(80*th)*slot,-np.sin(80*th)*slot
                    h.k[f]=-120*miss
                for r,i in zip(nums,ids,strict=True):
                    vcol=pos(1,(J==i)|((J==i+1) if stride==4 else False))
                    # A zero baseline is at the key with 1x odds, not EOS.
                    x=read(h,128*vcol-bos,16.)
                    g=d[r]+.065*ONE-20*veto-20*ext[stride*r+1]
                    ctx.ramp(g+.060*x,sum(logit(a,32000*values[:len(a),j]) for a in alph),sharp=1024.)
        for skill in SKILLS:
            if T.ALPHA[skill] in alph:
                ctx.ramp(hdr[skill]-4*scratch+.5*ONE-ONE-veto,logit(T.ALPHA[skill],1200.))
    # An existential OR over the actually pending incoming slots (not their
    # argmax). Any genuine scalar is overwritten this tick. A mixture with
    # a tau-A is not prematurely treated as a scalar S5 symbol.
    h=ctx.head('pending payload or BOS'); h.q[7],h.k[7]=100*ONE,2*ANS+prep+2.25*bos
    pending=read(h,ANS,32.)
    lanes={}
    for s in SKILLS:lanes.update(monitor.ports(s,active=hdr[s]-4*scratch,violations=2*pending,unstable=2*pending))
    return {'skills':list(SKILLS),'lanes':lanes}


def check(canvas):
    from ..checkers import compile_row
    s=canvas['skill']
    if s not in SKILLS:raise ValueError('not a table wire')
    return compile_row(s,canvas['tokens'],canvas['kind'],abi='proof').check(canvas['writable']).violations
