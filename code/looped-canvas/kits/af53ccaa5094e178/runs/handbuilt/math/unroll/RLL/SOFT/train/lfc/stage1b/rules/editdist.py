"""Transactional Levenshtein wave on the stock row-major interior (no extra slots).

Diagnostic two-pass verifier; NOT an arbitrary-soft-state DONE certificate.
Only soft tokens cross a tick. Scratch fields: stride, row, edge bit, column
letter, candidate distance/erasure, A/B equality. Two minority octal limbs
in scratch AND answer encode local verification of a common commitment. No
extra residual registers, position, change of model, clock or ABI. Both coordinates are
reissued from the FIXED EQ and GET and the public slot index on EVERY tick.
A parallel thermometer decoder computes the exact min, not three competing
predecessor logits. A simultaneous publish protects a supported primary while
the replacement grid is in flight. See the run note for scope/failed gates.

Private 16-wide addresses: fixed header -> wire; header/BOS -> scratch veto;
fixed GET, EQ -> indices and axis decimal bits; 3 min-presence/BOS reads
(stride, row, candidate); last interior/BOS -> answer bits and has-interior;
fixed A[r], same-letter-on-prompt B -> ordinals and erasure. Physical up,
left and diagonal each read 60 candidate masses plus pending. Up also reads
10 B masses (PROMPT keys translated one rotary step); only it transports B.
Two virtual diagonal reads supply 60 public index indicators, self on the
top, fixed A position on the left. Wide reads spill every 16 V. No table of
shapes or words. All new ports are temporary; no change to the ends ABI.

GELUs: 2 one-sided cuts per stride and row, 4 per divisibility test. Test
p/k after integer division of the FIXED position table, not a k-fold noisy
stride read. Header/stride/row presences and small wave Vs have explicit
read gains with inverse FC1 scales. 2 per
letter copy, 4 for operand equality. For each of 60 min thresholds: 2 flat
hinges on bad-parent mass, and (k>0) 4 to veto diag==k-1 AND match. Hold
and decimal commit use signed bit penalties (2 signs per bit); script
retention tests the 2 gap arms and both diagonal prices, inhibiting plain Z
only on the attaining preferred arm, with separate wrong-cost bit penalties.
1 gated linear term per nonzero inherited token-hold SVD axis + canceler.

Verification reuses the actual up/left/diag addresses: 60 *public* (Z or
script) indicator reads at each, 2 virtual axes; additional EQ and corner
digit/limb reads. One pair of singleton-mass hinges per admitted primary;
bitwise shadow agreement, rooted B and A/B equality; for each observed d,
lower-bound and attainment vetoes, plus bit checks on the cited edge. ANS
compares the public corner/axis against BOTH decimal fields including EMPTY.
No distances from a reference implementation. A passing slot issues the low
corner limb. High needs another local pass AND low in every slot. On the
separated word, consecutive grounded tables have identical distances and the
preferred attaining representation is retained. Two worst-slot reads for
limb presence, two per limb bit for agreement, two for live public-family
mass. Only monitor writes HL/WAIT; it rejects any absent or inconsistent
limb, unfinished wave or public erasure. It doesn't consume old STATUS.

Crucial limit: local comparisons are formed in the same parallel MLP as the
writes. STATUS consumes them via feedback, not via a free intra-pass scan.
A corner digest is NOT a digest of every input predicate. An equal-corner
whole-soft-cell transplant can counterfeit BOTH old receipts and produce
one false DONE while the new checks are in flight. See challenge.json.

Private allocation on Route A: 63 physical addresses incl. spills (604 V),
2,208 coalesced FFs; shared monitor +1 head/+2 V/+5 FFs. Port names: stride,
left_letter/right_letter, address_loss, unfinished_shadow, unarmed/unsealed,
limb_disagreement plus the three monitor ports. Core D384 -> D480 parent ->
D2688, 1176 logical/1223 touched dims; 88 of 168 heads, 2678 assigned/2666
nonzero parallel and 4 serial GELUs. No hard reserve. Exact source, per-site
allocation, experiments: runs/sessions/pi/evidence/astra-lfc1b-editdist-v3/.
"""
import numpy as np


def compile(ctx):
    from lfc import vocab as V
    from lfc.handbuilt.single import core
    from lfc.handbuilt.single.general_compiler import J, NT, ONE, SCR, PROMPT, ANS, pos, token, logit, zero
    from .monitor import ports

    Z=list(V.Z60); cap=len(Z)-1
    ns=list(V.S5[:cap]); rs=list(V.S5[cap:2*cap]); edges=[V.REVERSE,V.COPY] # interior/left
    work=list(V.THOUGHT[3*len(Z):4*len(Z)]); wp=V.THOUGHT[4*len(Z)]; bp=V.PLUS
    yes,no=V.THOUGHT[4*len(Z)+1:4*len(Z)+3] # last rechecked letter comparison
    chars=list(V.LETTERS); pen=10.; premium=.32
    bos=pos(1,J==0); idx=pos(2,J)
    # Boost a private V BEFORE its O write; divide the consumer by the
    # same gain. Scaling the logical source alone is undone by Head.read.
    cache={}
    def read(h,x,gain=1.):
        key=id(h),x.tobytes()
        if key not in cache:
            count=ctx.channels; f=ctx.read_at(h,x)
            if gain!=1.:
                if count==ctx.channels:raise ValueError('scaled read aliases an existing port')
                owner,i=next(k for k,v in ctx.port.items() if v==count)
                owner.v[i]*=gain
            cache[key]=f/gain
        return cache[key]
    def pinned(name,key):
        h=ctx.head(name); h.q[7],h.k[7]=192*ONE,key
        return h
    hdr=pinned('header',pos(1,J==1)); tag=read(hdr,token([chars[-1]]),2); ctx.gate_base(-1e5*tag)
    guard=ctx.head('immutable payload role');guard.q[7],guard.k[7]=144*(2*SCR-ONE),pos(1,J==1)-bos
    banned=read(guard,ONE-token([chars[-1]]),4)
    eq=pinned('fixed EQ',PROMPT+token([V.EQ])); get=pinned('fixed GET',PROMPT+token([V.GET]))
    loc=pos(1,J.clip(0,2*cap+3)); n=read(eq,loc,8)-read(get,loc,8)-ONE
    axis_len=(J-3).clip(0,cap)
    def digits(i):return (i if i<10 else i//10, -1 if i<10 else i%10)
    def missing(name,ids,role=SCR,monitor_only=False):
        # On an admitted proof word the field must have real positive mass;
        # a single hard symbol cannot carry the disjoint stride and row.
        h=pinned(name,64*role+32*bos-8192*token(ids))
        if monitor_only:h.q[6],h.k[6]=24000*(ONE-pos(0,J==0)),bos
        return read(h,role,8 if monitor_only else 2)
    reset=missing('missing issued stride',ns)+missing('missing issued row',rs)
    incomplete=missing('unvalued wave cell',work); veto=reset+incomplete
    corner=pinned('corner or axis',pos(2,2+J/8)+bos)
    has=read(corner,SCR)
    top=token(rs[:1]); first=token(edges[1:]); inner=token(edges[:1])
    ords=token(chars,np.arange(len(chars))-4.5)

    def relative(h,amps,delta,keys):
        # delta is q_position - k_position, not a row stride inferred from a Z.
        ids,scale=amps
        for f,w in enumerate((3.,2.,1.,1.,1.)):
            h.q[f]=scale*w*token(ids,np.cos(core.THETA[f]*delta)); h.q[f+8]=-scale*w*token(ids,np.sin(core.THETA[f]*delta));h.k[f]=keys
    def at_row(h):
        # Pre-rotate fixed keys. The unknown absolute query position only
        # contributes a bounded common phase (<.18 and <.06 radians).
        for f,period in ((6,8),(7,9)):
            w=2*np.pi/period; th=core.THETA[f];p=(w-th)*J-th
            q=w*(2+np.arange(cap))-th*155
            h.q[f]=10000*token(rs,np.cos(q));h.q[f+8]=10000*token(rs,np.sin(q))
            h.k[f]=pos(1,np.cos(p));h.k[f+8]=pos(1,np.sin(p))
    a=ctx.head('A row letter');at_row(a); leftchar=read(a,ords,2)
    b=ctx.head('snap transported B to fixed letter');phase=2*np.pi*np.arange(10)/10;th=core.THETA[7];ang=phase-135*th
    b.q[7]=8000*token(chars,np.cos(ang));b.q[15]=8000*token(chars,np.sin(ang))
    b.k[7]=token(chars,np.cos(phase));b.k[15]=token(chars,np.sin(phase))
    b.q[6],b.k[6]=1000*ONE,PROMPT-ONE+.012*bos
    rightchar=read(b,ords,2); bmiss=read(b,bos,2)
    up=ctx.head('up or immutable B');relative(up,(ns,2200.),np.arange(1,cap+1),SCR)
    for f in range(5):
        # A fixed B key represents the virtual row immediately above scratch:
        # B[0] at q0-n-1 acts as if at q0-n. Exclude the following EQ alias.
        up.k[f]+=np.cos(core.THETA[f])*PROMPT; up.k[f+8]=np.sin(core.THETA[f])*PROMPT
    up.q[7],up.k[7]=2000*ONE,-token([V.EQ])
    left=ctx.head('left or virtual axis');relative(left,(ns,2200.),np.ones(cap),SCR)
    left.q[7],left.k[7]=500000*first,bos
    diag=ctx.head('diagonal or axis sink');relative(diag,(ns,2200.),np.arange(2,cap+2),SCR)
    diag.q[7],diag.k[7]=500000*(first+top),bos
    tp=ctx.head('virtual diagonal on top');relative(tp,(rs[:1],2200.),np.array([0]),SCR)
    tp.q[7],tp.k[7]=12*ONE,bos
    le=ctx.head('virtual diagonal on left');at_row(le);le.q[5],le.k[5]=500000*(inner+top),bos
    # The complete candidate mass vector (including 'not issued'). Virtual
    # gaps are +infinity; the virtual diagonal is sufficient at either edge.
    # Bands use only *wrong* masses. In-family correct fields contribute
    # exactly zero irrespective of their share of the soft word.
    upb=[read(up,token([t])) for t in chars]
    def vals(h):return [read(h,token([t]),32) for t in work], read(h,token([wp]),8)
    ud,ue=vals(up);ld,lf=vals(left);gd,gf=vals(diag)
    gd=[x+.04*(read(tp,pos(2,J==i))+read(le,pos(1,J==i+2))) for i,x in enumerate(gd)]
    valid_diag=sum(gd)
    # A border read to BOS must not count a missing gap. The virtual diagonal
    # heads above never read a mutable distance value.
    cs=ONE-SCR+ONE-tag; ca=ONE-ANS+ONE-tag
    units={}
    def hinge(x,y):
        k=x.tobytes()
        if k not in units: units[k]=[x,y.copy()]
        else:units[k][1]+=y
    def step(x,y):
        # unit for x>=.75, zero for x<=.25.
        hinge(x-.25*ONE,2*y);hinge(x-.75*ONE,-2*y)
    def put(ids,vs=1.): return logit(ids,vs)
    def pair(t,u,v=pen):return put([t,u],[v,-v])
    def flag(t,v=pen):return put([t],v)
    def triangle(z,y):
        for off,sgn in ((.75,2),(.25,-2),(-.25,-2),(-.75,2)):hinge(z+off*ONE,sgn*y)

    # Remove the known old identity leg on this wire only. Every incoming
    # token is allowed here, not just ones which the wave itself can emit.
    # Rows are token functions; no trace fitting, changes to ends or extra
    # pass. Position is orthogonal to the inherited token hold for this ABI.
    skip=ctx.old.E@ctx.old.R.T
    for _,x,y in ctx.hold:
        if np.any(x[NT:]):raise ValueError('non-token hold: need a new cancellation')
        skip+=np.outer(x[:NT],y)
    if np.max(abs(ctx.old.P@ctx.old.R.T))>1.e-6:raise ValueError('nonzero positional skip')
    uu,ss,vv=np.linalg.svd(skip,full_matrices=False)
    g=ONE-.5*ONE-2*(ONE-tag+ONE-SCR-ANS)
    for u,s,v in zip(uu.T,ss,vv,strict=True):
        if s<ss[0]*1.e-10:break
        u=u/np.abs(u).max();z=token(range(NT),u)
        y=-(u@skip)/(u@u); # exact coefficient along this SVD column
        hinge(3*g+z,y);hinge(3*g,-y)

    # Constant-height issue words (softmax fields, not external extra slots).
    # Arithmetic cuts on p-k*n compute Euclidean quotient and first column
    # for every stride, including strides absent from the deciding panels.
    s=ONE-8*banned
    step(s,flag(ns)+flag(rs)+flag(edges[0])+flag(bp)+flag(wp)+flag(no))
    triangle(leftchar-rightchar-32*(banned+bmiss+reset),pair(yes,no))
    # Losing candidates pay, no far-apart hinges must cancel in a winning
    # address. n is bounded by the fixed position cap even off-wire. On
    # scratch, first(p)=sum_k [p=k*n], one separated integer trench.
    for k,t in enumerate(ns,1):
        for sign in (-1,1):hinge(sign*(n-k*ONE)-.35*ONE-256*banned,flag(t,-4.))
    # Integer identities: p >= k*n iff n <= floor(p/k), and
    # p == k*n additionally needs p%k == 0. No uncertain V read is
    # multiplied by k. In particular at p=0 only the k=0 arm exists.
    step(pos(2,J==0)-4*banned,pair(edges[1],edges[0]))
    for k in range(cap):
        y=flag(rs[k],-4.)
        if k:
            hinge(n-pos(2,(J//k).clip(0,cap))-.35*ONE-128*banned,y)
            quot=J//k
            eligible=(J>0)&(J%k==0)&(quot<=cap)
            z=pos(2,np.where(eligible,quot,-128))-n
            triangle(z-128*banned,pair(edges[1],edges[0]))
        hinge(pos(2,(J//(k+1)).clip(0,cap))-n+.65*ONE-128*banned,y)
    for t,p in zip(chars,upb,strict=True):step(240*p-300*(cs+reset),pair(t,bp))
    # A corrupt hard word has lost at least one of its two independent
    # address fields. Discard the whole shadow/B generation on that tick,
    # *not* the primary certificate or answer. No epoch clock or HL latch.
    block=64*(cs+reset+bmiss)
    du,dl,dg=ue,lf,gf
    for k,t in enumerate(work):
        if k>1:du=du+ud[k-2];dl=dl+ld[k-2];dg=dg+gd[k-2]
        err=du+dl+dg
        col=pair(t,wp if not k else work[k-1])
        step(ONE-320*err-block,col)
        if k:
            # min>=k, except when the gaps pass, diag=k-1 AND letters match.
            # Four flat hinges, independent of how many predecessors attain.
            err=du+dl+gf+valid_diag-gd[k-1]
            triangle(leftchar-rightchar-4096*err-block,-col)

    # Before the joint commit, retain a legal main literal. No primary can
    # masquerade as a shadow because the vocabularies are disjoint. Invalid
    # scratch projects to GROW rather than being used as a parent. At commit
    # the complete incoming shadow supplies the now-grounded primary table.
    # Hold a full representation in binary (zero is the pending projection).
    # Negative votes ONLY: the winner of every bit pays zero, so metadata
    # does not have to compete against a variable number of positive votes.
    for is_ans,ts,scope in ((False,[V.GROW,*Z,*V.THOUGHT[:3*len(Z)]],cs),
                            (True,[V.GROW,V.EMPTY,*V.DIGITS],ca)):
        step(ONE-8*scope,put(ts,pen+premium)); tt=np.asarray(ts); ind=np.arange(len(ts))
        if not is_ans:
            # Plain Z and a witnessed distance have the SAME distance bits.
            ind=np.r_[0,1+np.arange(len(Z)),1+np.arange(3*len(Z))//3]
        for bit in range(int(ind.max()).bit_length()):
            one=((ind>>bit)&1).astype(bool); inc=token(tt[one])-.5*ONE
            for sign in (-1,1):
                miss=put(tt[one!=(sign==1)],-pen*4); z=sign*inc-8*scope
                hinge(z,miss);hinge(z-8*veto,-miss)
                if not is_ans:
                    vote=token(work,2*one[1:1+len(Z)].astype(float)-1)
                    hinge(sign*vote*32-64*(scope+veto),miss)
                else:
                    for k in (0,1):
                        field=ONE-pos(3,J==k); dig=[digits(d)[k]+2 for d in range(len(Z))]
                        vote=read(corner,token(work,2*one[dig].astype(float)-1))
                        fix=read(eq,pos(1,2*one[np.asarray(dig)[axis_len]].astype(float)-1))
                        hinge(sign*vote*32-64*(scope+veto+ONE-has+field),miss)
                        hinge(sign*fix-8*(scope+veto+has+field),miss)
    # Keep an incumbent witness iff its cited edge attains the freshly
    # computed minimum. Before publication keep the incumbent as-is. At
    # publication *distance* bits already exclude every non-minimum. A small
    # representation preference now breaks a tie with plain Z, but no wrong
    # edge can buy this bonus. No arbitrary new script is put in the tape.
    zs=put(Z,-pen*2); old_w=token(V.THOUGHT[:3*len(Z)])-.4*ONE-8*cs
    hinge(old_w,zs); hinge(old_w-8*veto,-zs)
    for w in range(3):
        ids=np.asarray(V.THOUGHT[w:3*len(Z):3]); yy=put(ids,-pen*4)
        hinge(.5*ONE-token(ids)-8*cs,yy)
        # Only the arriving representation is preferred, not an absolute
        # bonus on every tagged incumbent. Veto plain Z on an attaining
        # edge; the peak height (hence the address mass) is then the same
        # for BOTH representations. Without this a held tie lost its stride.
        # Positive price read, masked by the incumbent REPRESENTATION bit.
        # Do not let a pulse on sum(59 wrong V's) manufacture an edge on a
        # plain literal. Near is a single amplified V, not total - rivals.
        other=token([V.GROW,*Z,*[v for v in V.THOUGHT[:3*len(Z)] if v not in set(ids)]])
        inhibit=32*(cs+veto+other)+.65*ONE
        near=ud if w==0 else ld if w==1 else gd
        for d in range(len(Z)):
            y=flag(Z[d],-4*pen)
            if w<2:
                if d:hinge(96*near[d-1]-inhibit-256*(top if w==0 else first),y)
            else:
                hinge(96*near[d]-inhibit-512*token([no]),y)
                if d:hinge(96*near[d-1]-inhibit-512*token([yes]),y)
        if w<2:hinge((top if w==0 else first)*32-64*(veto+cs),yy)
        for bit in range(cap.bit_length()):
            same=((np.arange(len(Z))>>bit)&1)!=0; inc=((1+np.arange(len(Z)))>>bit)&1
            for b0 in (0,1):
                miss=put(ids[same==b0],-320.); ban=32*(veto+cs)
                pre=ud if w==0 else ld if w==1 else gd
                e1=sum((x for x,b in zip(pre,inc,strict=True) if b!=b0),start=zero())
                if w<2:hinge(128*(e1-.004*ONE-ban),miss/128)
                else:
                    # No status bit here: yes/no are the actual A/B equality
                    # result reissued on this slot. A complete mixture has
                    # passed the B transport wave before a script is read.
                    e0=sum((x for x,b in zip(pre,same,strict=True) if b!=b0),start=zero())
                    hinge(128*(e1-.004*ONE-8*token([yes])-ban),miss/128)
                    hinge(128*(e0-.004*ONE-8*token([no])-ban),miss/128)
    # Verification is a second, read-only consumer. These values come from
    # the VISIBLE distance/script of each predecessor, NOT its wave token.
    # Acyclic local minima + all axis roots suffice for groundedness.
    words=[[z,*V.THOUGHT[3*d:3*d+3]] for d,z in enumerate(Z)]
    obs=[token(row) for row in words];primary=sum(obs)
    def prices(h):return [read(h,v) for v in obs]
    pu,pl,pg=prices(up),prices(left),prices(diag)
    pg=[v+read(tp,pos(2,J==d))+read(le,pos(1,J==d+2)) for d,v in enumerate(pg)]
    lo=list(V.THOUGHT[243:251]); hi=[*V.THOUGHT[251:256],*V.S5[-2:],V.GET]
    stamps=lo+hi
    assert len(set(stamps))==16 and not set(stamps).intersection(ns+rs+work+[wp,yes,no])
    fail=put(stamps,-64.); reward=put(stamps,pen)
    wr=SCR+ANS
    # A singleton, not just alphabet membership (the judge's cutoff is .75).
    # Prefix/suffix votes operate on observed codes, never on a Python label.
    for scope,ids in ((cs,[v for row in words for v in row]),(ca,[V.EMPTY,*V.DIGITS])):
        for t in ids:step(64*(token([t])-.751*ONE)-96*scope,reward)
    hinge(veto-.4*ONE-8*(ONE-tag+ONE-wr),fail)
    # A stamp must match the candidate that will actually be committed, bit
    # for bit. This rules out a newly correct checker licensing a stale write.
    def disagree(small,big,scope):
        # paired true/false masses, small is a minority field. Only a clear
        # opposite bit has a vote. Global completeness is separate.
        for i in range(2):hinge(big[i]-.10*ONE-256*small[i]-8*scope,fail)
    for bit in range(cap.bit_length()):
        one=((np.arange(len(Z))>>bit)&1)!=0
        disagree([token(np.asarray(work)[one==b]) for b in (0,1)],
                 [sum(x for x,o in zip(obs,one) if o==b) for b in (0,1)],cs)
    # Check that the transported B word is the immutable B at the top,
    # or the SAME letter as one row above. Equality on *all* cells roots B.
    for bit in range(4):
        for b0 in (0,1):
            same=[i for i in range(len(chars)) if (i>>bit)&1==b0]
            src=sum(upb[i] for i in same);here=token([chars[i] for i in same])
            # A tiny negative input to an ordinary GELU is NOT zero.
            # Measure in units of the minority field before the hinge.
            hinge(128*(here-.006*ONE)-640*src-1024*cs,fail/4)
    diff=leftchar-rightchar
    triangle(diff-256*token([yes])-32*cs,fail)
    for sg in (-1,1):hinge(sg*diff-.45*ONE-1024*token([no])-32*cs,fail)
    hinge(bmiss-.25*ONE-8*cs,fail)
    # Bellman LOWER bounds (no cheaper arm), and an attaining arm at d.
    # A virtual gap on the top/left is always dearer than the diagonal.
    # Missing real parents cannot license the global AND (their own stamp
    # is absent). Incoming observed scripts must ALSO cite an attaining arm.
    cheaper=zero()
    for d,own in enumerate(obs):
        off=8*(cs+primary-own)
        if d>=2:cheaper=cheaper+pu[d-2]+pl[d-2]+pg[d-2]
        if d>=2:hinge(cheaper-.24*ONE-off,fail)
        gap=pu[d-1]+pl[d-1] if d else zero()
        if d:hinge(pg[d-1]-.24*ONE-off-160*token([no]),fail)
        for mm,other in ((0,no),(1,yes)):
            da=pg[d-mm] if d>=mm else zero()
            hinge(.52*ONE-gap-da-off-128*token([other]),fail)
    for w,vals in enumerate((pu,pl,pg)):
        ids=np.asarray(V.THOUGHT[w:3*len(Z):3]);side=top if w==0 else first
        if w<2:hinge(32*side-.12*ONE-8*(cs+primary-token(ids)),fail)
        for bit in range(cap.bit_length()):
            own_bit=(np.arange(len(Z))>>bit)&1
            for add in ((1,) if w<2 else (0,1)):
                parent_bit=((np.arange(len(Z))+add)>>bit)&1
                inhibit=cs*8+(128*token([no if add==0 else yes]) if w==2 else zero())
                for b0 in (0,1):
                    wrong=sum(x for x,k in zip(vals,parent_bit) if k!=b0)
                    hinge(wrong+token(ids[own_bit==b0])-1.29*ONE-inhibit,fail)
    # Each decimal verifier compares the incoming public digit (incl EMPTY)
    # to the observed primary corner, or to the immutable axis length. Also
    # require the next decimal write (from the checked shadow) to agree.
    for j in (0,1):
        field=ONE-pos(3,J==j)
        for di in range(-1,10):
            matches=np.array([digits(d)[j]==di for d in range(len(Z))]);t=V.EMPTY if di<0 else V.DIGITS[di]
            seen=read(corner,sum((v for v,s in zip(obs,matches) if s),start=zero()))
            fixed=read(eq,pos(1,matches[axis_len]))
            hinge(token([t])-.36*ONE-seen-8*(field+ca+ONE-has),fail)
            hinge(token([t])-.36*ONE-fixed-8*(field+ca+has),fail)
    # Stable low/high limbs of the corner are a shared commitment. A local
    # successful comparison issues the low limb. The high limb requires a
    # SECOND fresh local success and an earlier low limb in EVERY slot.
    # The all-slot bit reductions at STATUS bind the attestations to each
    # other on the actual incoming tape; a whole soft word spliced from a
    # different result can't carry an independent 'OK' into a quorum.
    unarmed=missing('cell or digit not verified',lo,wr)
    unsealed=missing('second verification absent',hi,wr,True)
    hinge(unarmed-.25*ONE-8*(ONE-tag+ONE-wr),put(hi,-64.))
    for j,ids in enumerate((lo,hi)):
        for bit in range(3):
            mask=(np.arange(len(Z))>>(3*j+bit))&1
            for b0 in (0,1):
                bad=put(np.asarray(ids)[((np.arange(8)>>bit)&1)!=b0],-64.)
                v=read(corner,sum((x for x,b in zip(obs,mask) if b==b0),start=zero()))
                fix=read(eq,pos(1,mask[axis_len]==b0))
                hinge(v-.25*ONE-8*(ONE-has+ONE-wr+ONE-tag),bad)
                hinge(fix-.25*ONE-8*(has+ONE-wr+ONE-tag),bad)
    mixed=zero()
    for j,ids in enumerate((lo,hi)):
        for bit in range(3):
            part=[]
            for b0 in (0,1):
                ts=np.asarray(ids)[((np.arange(8)>>bit)&1)==b0]
                part.append(missing(f'limb {j} bit {bit} not {b0}',ts,wr,True))
            mixed+=part[0]+part[1]-pos(0,J==0)
    # The mutable receipts are necessary, never sufficient on their own.
    # At the reducing query veto an absent/ambiguous PUBLIC primary now.
    # Do not let a vote on stale limbs in an erased slot grant permission.
    for name,ids,role in [('distance',[v for row in words for v in row],SCR),('decimal',[*V.DIGITS,V.EMPTY],ANS)]:
        h=pinned('live '+name+' mass',128*role+31*bos-128*token(ids))
        h.q[6],h.k[6]=32000*(ONE-pos(0,J==0)),bos
        mixed+=read(h,role,8)
    for x,y in units.values():
        if y.any():ctx.ramp(x,y,sharp=64.)
    return {'skills':['editdist'],'lanes':{'stride':n,'left_letter':leftchar,'right_letter':rightchar,
            'address_loss':reset,'unfinished_shadow':incomplete,'unarmed':unarmed,'unsealed':unsealed,'limb_disagreement':mixed,  # includes the live public-family veto
            **ports('editdist',active=tag,violations=8*(unarmed+unsealed)+mixed+veto,unstable=zero())}}


def check(canvas):
    from ..checkers import compile_row
    if canvas['skill']!='editdist':raise ValueError('not an editdist wire')
    return compile_row('editdist',canvas['tokens'],canvas['kind'],abi='proof').check(canvas['writable']).violations
