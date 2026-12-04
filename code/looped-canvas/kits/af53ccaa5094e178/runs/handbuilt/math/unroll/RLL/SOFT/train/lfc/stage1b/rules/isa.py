"""Sealed replay on the stock six-register ISA. Diagnostic, NOT a strict basin.

No new position, clock, vocabulary, Python step, hidden fault notice or judge
in the forward. In flight the native F position holds C = -sum(live IDs) mod
466; PC's two 64-ID pages carry PC and F. A live ID means a DECODED packet,
not the arbitrary argmax of a two-hot. Scalars have a value and its disjoint
shadow. At IR, q and (q+155) mod 465 form an oriented edge on three pages.
ANS carries 465-q. Check both occupied pages: comparing only the fold of q
or just its complementary sum does not identify an instruction. These are
ordinary soft tokens, not twice the number of writable positions.

Boot ONLY from all MASK. Fetch ROM at the sealed issue PC. Gate signed deltas
for EVERY changed field (including the old value of a store and the actual
push/pop); their sum updates the VERIFIED predecessor, never an unchecked
successor. HALT prepares (PC, HL+FL[f], C, digit); no operation is pending.
Verify that frozen machine, then ARM: recode F as public flag + two radix-16
limbs of the same checkword, IR as {HL,262} dominated by 262. No logical data
write. Verify again from the emitted limbs, then and only then publish HL as
the dominant IR and permit DONE. Every held tick repeats the second test.
Each pass also tests digit+shadow mass closure at the six register sources; a
real innovation need not be a convex combination. No incoming STATUS read.
One type/interval alarm -> MASK on all work, then replay from ROM/init. No
liveness claim for arbitrary analogue errors. Clearing an unqueried register
can destroy a correct, supported answer: truthful detection != strict repair.

Ledger (D480 Route-A core 24 heads/465 GELUs/397 logical). Each of the 76
private heads costs 16 address lanes; 236 V ports in all. H24:27 geometry /
payload / nonblank; H28:31 PC, IR, C, ANS; H32:40 type and shadow erasures;
H41,95,96 extend ANS; H42:54 bits/presence of both limbs and public flag;
H55:62 stack and six operands; H63 immutable query; H64:79 init registers
and memory; H80:89 live RAM; H90:91 source-side nonterminal vetoes (one per
layout); H92:94 op/A/B (two residue periods); H97 selects small-layout
controls vs RAM. H98:99 max positive/negative register closure
errors vs BOS. Ranges inclusive, solo build only. Amplified V with reciprocal
FC1; page/address bits gate signed writes. GELUs [465:1433)
are alarm hinges, paired flat literal enables and gated differences for
init/hold/issue, add-wrap/CMP, indirect RAM, stack, sum and terminal packet.
The RAM writer uses four hinges per candidate source, not twenty. Identical
preactivations share a write. No second parallel MLP. Monitor H100 (+3 V),
[1433:1470) includes its normal permissions and 32 vetoes. D1616 physical;
1458 nonzero parallel + 4 inherited serial GELUs. No extra scratch slots.

Only monitor owns HL/WAIT. It must opt into STATUS_CONTRACT and consume ALL
of status_vetoes(ctx); older ABI readers get WAIT, not a one-sided license.
Exported lanes: geometry scope, v1/v2 and miss1/miss2/misext; live, halted,
not_hl, stage; syndrome1/2 (running), end1/2 (terminal), paired (issue),
lowbad, badans, bad_page, type_packet, post_failure, closure, fixed ref,
sep_balance and flying1/2. Clauses 0:6 check three occupied/forbidden pages, 6:18 compare
both signs of R[q]-ANS. Plus normal ports. STATUS_CONTRACT names the shared
signed-veto ABI, NOT the packet revision. Do not copy an old list of clauses.
Exact allocations, soft-splice measurements and failure cases: isa.md and
runs/sessions/pi/evidence/astra-lfc1b-rules-isa-v4/. No optimizer or scanner.
"""
import numpy as np

STATUS_CONTRACT = 'pair-and-seal/3'


def book():
    """Two complementary physical encodings per issue. Frame roles distinguish them."""
    from lfc import vocab as V
    assert V.size()==466
    # Do not use the payload HALT IR or issue a PAD/MASK. Keep the two sets
    # of FETCH encodings disjoint so both rows can address the same word.
    skip={0,1,464,465,*range(193,203),*(n%155+155*j for n in (107,258,259) for j in range(3))}
    ids=iter(i for i in range(466) if i not in skip)
    take=lambda n:np.array([next(ids) for _ in range(n)])
    d={'fetch':take(64)}
    for op in ('put','ldi','add','cmp','sti'):d[op]=take(60).reshape(6,10)
    d.update(call=take(64),ret=take(1),nop=take(1),halt=take(10))
    return d


def checksum(ids):
    """Discrete representation of the seal. Judge/build helper only."""
    return -sum(map(int,ids))%466


def compile(ctx):
    from lfc import isa, vocab as V
    from lfc.handbuilt.single import core
    from lfc.handbuilt.single.general_compiler import ANS, SCR, PROMPT, ONE, J, pos, token, logit, zero
    from .monitor import ports
    ds,tk=V.DIGITS,ctx.tk; ids=np.arange(466); dx=np.arange(10); pcix=np.arange(64)
    D0,I0,F0,HL=ds.start,tk.I[0],tk.FL[0],tk.S['HL']; assert HL==107
    q=book();pre=np.array([HL+i for i in tk.FL]);assert list(pre)==[258,259]
    packed=np.arange(I0,I0+128); hiword=np.arange(172,202);loword=np.arange(202,218)
    tok=lambda ts,vs=1.:token(np.asarray(ts).reshape(-1),np.asarray(vs).reshape(-1))
    bos=pos(1,J==0); work=SCR+ANS; reg=pos(2,J<6)
    scalar=np.array([*ds,*packed,V.EMPTY]); mirrors=np.array([*V.S5,*V.Z60])[:len(scalar)]; mate=ids.copy();mate[scalar]=mirrors
    def dataread(ts,vals=1.):return tok(ts,vals)+tok(mate[np.asarray(ts)],vals)
    digit=dataread(ds,dx); ruler=tok(ids,ids); pcval=dataread(tk.I,pcix)
    rotate=lambda i:(np.asarray(i)+155)%465
    def sel(name,target):
        h=ctx.head(name); h.q[7],h.k[7]=96*ONE,target
        return h
    def rd(h,form,gain=32.):
        if len(h.v)>=16:return ctx.read_at(h,form)
        z=h.read(form);h.v[-1]*=gain;return z/gain
    def spill(h,form):return ctx.read_at(h,form)
    # Three fixed separators; one answer and 9/23 native scratch rows.
    h=sel('three prompt separators',PROMPT+token([V.GET,V.BOS])-2*ONE);sep=rd(h,bos,128);wire=3*ONE-8*sep
    # Zero-margin OR terms in the monitor use ACTUAL fixed-key mass, not a
    # large multiple of the disturbed STATUS row's position feature.
    ref=rd(h,PROMPT,32);sep_balance=2*ref-8*sep
    # Exact layout precedence, not an ordinal ruler with unit gaps beside
    # a 300-unit term. A pulse on the terminal F mustn't masquerade as a
    # shorter register file. A surplus row wins over its possible prefix.
    geometry=.5*bos+pos(2,J==8)+2*pos(2,(J>8)&(J<22))+3*pos(2,J==22)+4*(pos(2,J>22)+pos(3,J>0))
    h=sel('last scratch layout',geometry);v1=rd(h,pos(2,J==8));v2=rd(h,pos(2,J==22));ext=v1+v2
    miss1=rd(h,ONE-pos(2,J==8),128);miss2=rd(h,ONE-pos(2,J==22),128);misext=rd(h,ONE-pos(2,(J==8)|(J==22)),128)
    sw=ctx.head('off payload');sw.q[7],sw.k[7]=96*(2*work-ONE),pos(1,J==1)-bos
    offwork=rd(sw,bos,128)
    ctx.gate_base(-2e5*ext)
    # This one-answer scratch geometry is disjoint from the other public
    # tasks (including chase and the two-answer edit grid). A three-GET
    # prompt is additionally required for an ISA write/permission.
    scope=wire+ext-ONE; legal=scope-ONE
    h=sel('nonblank',work-token([V.MASK])+.5*bos);live=rd(h,work);allblank=rd(h,ONE-work,128)
    def ctl(i):return pos(2,J==i)+2*pos(2,J==i+14)
    hp,hi,hc=[sel(s,ctl(i)) for s,i in [('PC and carry',6),('issue',7),('systematic check',8)]]
    ha=sel('complementary issue',ANS)
    ip=rd(hp,dataread(packed,np.tile(pcix,2)));flag=rd(hp,dataread(packed[64:]));ans=rd(ha,ruler)
    # Constants for the RAW modulo-466 residue. The 2-byte stack (two live
    # return slots) is included even at hold. The interval beginning at the
    # v2 minimum covers every legal v1/v2 sum modulo 466 without a wrap.
    base1=6*D0+I0+465; base2=base1+10*D0+4*V.EMPTY
    base=base2%466; off1=(base1-base)%466; ht=F0+HL+D0-465
    assert off1+6*9+63+max(64,ht+10)<466 and 16*9+2*(tk.I[-1]-V.EMPTY)+63+max(64,ht+10)<466
    lift=( -ids-base)%466
    # C's token row carries the inverse map back into the sum window.
    # Legal fields are measured in their natural units below. Out-of-role
    # replacements must be rejected independently of that arithmetic.
    expect=rd(hc,tok(ids,lift))
    # Coarse and fine types are separate from parity. Don't mistake the
    # 465 constant of two in-flight mirror symbols for a HALT certificate.
    pool=lambda name,region,ok:rd(sel(name,region-dataread(ok)+.5*bos),region)
    memhi=pos(2,(9<=J)&(J<16));memlo=pos(2,(6<=J)&(J<9));mem=memhi+memlo
    frames=pos(2,(J==16)|(J==18));pads=pos(2,(J==17)|(J==19))
    bad=rd(hp,ONE-dataread(packed))+pool('register types',reg,ds)+pool('high RAM types',memhi,ds)+pool('stack types',frames,[*tk.I,V.EMPTY])+pool('stack pads',pads,[V.EMPTY]);lowbad=pool('low RAM types',memlo,ds)
    def typed(name,region):
        def missing(ts,tau):
            h=sel(name+str(tau),region-tok(ts)/tau+.5*bos);return rd(h,region)
        return missing(scalar,.65)+missing(mirrors,.009)
    bad+=typed('scalar packet',pos(2,J<=6));lowbad+=typed('wide packet',pos(2,(7<=J)&(J<=20)))
    fetch=q['fetch'];fetchpc=rd(ha,tok(465-fetch,pcix));fold=rd(hi,tok(ids,ids%155))
    orbit=lambda n:tok(np.array([n%155+i*155 for i in range(3)])); hlf=orbit(HL); f0,f1=map(orbit,pre)
    halted=rd(hi,hlf);not_hl=rd(hi,ONE-hlf,128);stage=rd(hi,f0+f1);pf=rd(hi,f1)
    # The required-page bits and occupied-page masses meet in a comparator.
    # Put BOTH on explicit high-contrast private V ports (including at ANS).
    # A tiny pulse on a temporary command coordinate is not a page change.
    allq=np.concatenate([v.ravel() for v in q.values()]);page=[];present=[]
    for i in range(3):
        z=rd(ha,tok(465-allq[allq//155==i]),128)
        for n,b in ((HL,halted),(pre[0],stage-pf),(pre[1],pf)):
            if n//155==i:z=z+b
        page.append(z);present.append(rd(hi,tok(ids[ids//155==i]),128))
    badans=rd(ha,ONE-token(ds));groups={k:spill(ha,tok(465-v)) for k,v in q.items()}
    idle=groups['fetch'];atstop=groups['halt'];bad+=ONE-halted-stage-sum(groups.values())
    # Pair (q,rotate(q)) in IR, scalar 465-q in ANS. The fold is
    # independent of the two masses; require the correct TWO occupied
    # pages before trusting ANS to identify the orientation of that edge.
    rawpair=fold+155*page[1]+310*page[2]+ans-465*ONE;ans_digit=rd(ha,tok(ds,dx))
    # The terminal F is a mixed physical slot, NOT a trusted OK bit. Both
    # limbs carry the validated checkword (in lifted coordinates); require
    # both and a scalar flag. Threshold reads are amplitude independent.
    def seen(name,ts,tau,gain=32.):
        h=sel(name,bos); sites=pos(2,(J==8)|(J==22))
        h.q[7]=1800*ONE;h.k[7]=2*(sites-ONE)+tok(ts)+(2+tau)*bos-tau*ONE
        return rd(h,sites,gain)
    hs=[seen(f'seal high bit {j}',hiword[((np.arange(len(hiword))>>j)&1)!=0],.014,32 if j<2 else 96) for j in range(5)]
    ls=[seen(f'seal low bit {j}',loword[((np.arange(len(loword))>>j)&1)!=0],.014) for j in range(4)]
    fbit=seen('public flag bit',tk.FL[1:],.50)
    fulltype=3*ONE-seen('seal high present',hiword,.014)-seen('seal low present',loword,.014)-seen('public flag present',tk.FL,.70)
    xl=sum((1<<j)*v for j,v in enumerate(ls))+16*sum((1<<j)*v for j,v in enumerate(hs))
    # V2 independent push/pop. The pads are not unscored reserve storage.
    sh=[sel('frame '+str(j),pos(2,J==j)+.5*bos) for j in (16,18)]
    st=[rd(h,pcval) for h in sh];sf=[rd(h,dataread(tk.I)) for h in sh];pop2=sf[1]
    regs=[]; regsbit=[]
    for i in range(6):
        h=sel('register '+str(i),pos(2,J==i));regs.append(rd(h,digit));regsbit.append([rd(h,dataread([d])) for d in ds])
    # One shared relative profile selects the suffix's prompt col at offset
    # from FIRST SCR, independent of ROM length. All writer-relative scores
    # are translated by their *own* physical ordinal. For ANS distinguish
    # the 14-position shift with a residue-mod-3 immutable column bit.
    th=core.THETA
    def suffix(name,d0,res):
        h=ctx.head(name);d1=d0+9
        b=(th[2]*np.sin(7*th[2])+4*th[4]*np.sin(7*th[4]))/(th[1]*np.sin(7*th[1]))
        for f,w in ((1,-b),(2,1.),(4,4.)):
            a=th[f]*(d1+7);h.q[f]+=2500*w*np.cos(a)*ANS;h.q[f+8]-=2500*w*np.sin(a)*ANS
        for f,w in enumerate((3.,2.,1.,1.,1.)):
            a=th[f]*(J+d0);h.q[f]+=56*w*pos(2,np.cos(a));h.q[f+8]-=56*w*pos(2,np.sin(a));h.k[f]=PROMPT
        h.q[6],h.k[6]=100*ANS,pos(1,J%3==res)
        return h
    hq=sel('last fixed digit is query',pos(1,1+J)+300*(PROMPT+token(ds)-2*ONE));qi=[rd(hq,token([d])) for d in ds[:6]]
    init=[rd(suffix('initial R'+str(i),9-i,(13+i)%3),digit) for i in range(6)]
    # Always read v1's immutable memory. v2 uses the separate live RAM
    # heads: no supposedly immutable mirror for a previously stored digit.
    rommem=[rd(suffix('initial memory '+str(i),20-i,(2+i)%3),digit) for i in range(10)]
    ram=[rd(sel('live memory '+str(i),pos(2,J==6+i)),digit) for i in range(10)]
    data1=off1*ONE+sum(regs)+ip+64*flag
    data2=sum(regs)+ip+64*flag+sum(ram)+sum(st)+(I0-V.EMPTY)*sum(sf)
    # Center every in-role scalar at its known family base before pooling.
    # Legal issue pairs contribute rawpair; an illegal field takes the type
    # alarm independently. Avoid subtracting ~4,000 ID units at the mux.
    syn1=data1+rawpair-expect;syn2=data2+rawpair-expect
    # Refer the large type offsets to the selected immutable keys instead
    # of 214 times the local (perturbed) writable position. The nonconstant
    # high limbs above have proportionately higher V contrast as well.
    end1=data1-off1*ONE+(off1+ht)*ref+ans_digit+fbit-xl;end2=data2+ht*ref+ans_digit+fbit-xl
    # An analogue (1 - orbit_mass) may go NEGATIVE on a held IR pulse,
    # opening BOTH signed end alarms. A mismatching IR competes with BOS
    # at its own row. During a true hold the guard reads zero from the fixed
    # BOS, on a half-unit plateau; the other layout has its own miss bit.
    flying=[]
    for i in (7,21):
        site=pos(2,J==i);flying.append(rd(sel('nonterminal IR '+str(i),site-hlf+.5*bos),site,64.))
    def rom(name,j):
        h=ctx.head(name); target=3*pcix+j
        for f,period in ((6,21),(7,33)):
            w=2*np.pi/period; angle=w*target-th[f]*110
            codes=np.r_[fetch,rotate(fetch),465-fetch];h.q[f]=1600*tok(codes,np.tile(np.cos(angle),3));h.q[f+8]=1600*tok(codes,np.tile(np.sin(angle),3));h.k[f]=pos(1,np.cos((w-th[f])*J));h.k[f+8]=pos(1,np.sin((w-th[f])*J))
        h.q[5],h.k[5]=128*ONE,pos(1,(J%3==j%3)&(J>=1)&(J<=192));return h
    op,aa,bb=[rom(n,i) for i,n in enumerate(('word op','word A','word B'),1)]
    op={n:rd(op,token([t])) for n,t in zip(isa.OPS,isa.OP_TAGS,strict=True)}
    aaidx=[rd(aa,token([d])) for d in ds[:6]];bbidx=[rd(bb,token([d])) for d in ds[:6]]
    aval=rd(aa,digit);bval=rd(bb,digit)
    cmds=('put','ldi','add','cmp','sti');aidx={c:[spill(ha,tok(465-q[c][i])) for i in range(6)] for c in cmds}
    y=spill(ha,sum(tok(465-q[c],np.tile(dx,6)) for c in cmds))
    addr=[spill(ha,tok(465-q['ldi'][:,j])) for j in range(10)]
    tgt=spill(ha,tok(465-q['call'],pcix));hval=spill(ha,tok(465-q['halt'],dx))
    # Physical single pass: additive, flat enabled muxes. Constant lanes and
    # bit predicates have high V gain; assembler deduplicates common ramps.
    units={};K=512.;codec=None
    def ramp(x,v):
        if codec=='data':v=v.copy();v[mirrors]+=v[scalar]
        if codec=='ir':v=v.copy();v[rotate(ids[:465])]+=v[:465].copy()
        key=x.tobytes()
        if key in units:units[key][1][:]+=v
        else:units[key]=[x,v.copy()]
    def yes(g,col):ramp(.75*ONE+g,2*col);ramp(.25*ONE+g,-2*col)
    def const(g,t,amp=1.):yes(g,logit([t],K*amp))
    def lin(g,x,col,b=12.):
        shift=(b+1)*(ONE+2*g);ramp(shift+x,col);ramp(shift,-col)
    def valwrite(g,x,ts,ns,mid=None):
        ns=np.asarray(ns,float);mid=(ns.max()+ns.min())/2 if mid is None else mid; vv=ns-mid
        intercept=np.mean(vv**2) if len(ts)==466 else 4+np.max(vv**2)
        yes(g,logit(ts,K*(intercept-vv**2)));lin(g,x-mid*ONE,logit(ts,2*K*vv),max(abs(vv))+2)
    def ptr(g,x,ts):valwrite(g,x,ts,pcix)
    def digits(g,x):valwrite(g,x,ds,dx)
    # Alarm dominates all writes, including the checksum. On a correct
    # frame syn=0 in ID units. A separate path verifies the complementary
    # instruction word, which protects the control path even when q cancels
    # out of the predicted checksum on a healthy fetch.
    workg=legal+work-ONE; active=workg+live-ONE
    # Numerical issue: threshold is in integer ID units, not mean-vote
    # units. Big geometry vetoes keep signed sums on the other layout out.
    alarms=[(bad-.5*ONE,active,32),(lowbad-.5*ONE,active+v2-ONE,32),
            (badans+flag-.5*ONE,active+halted+stage-ONE,8),(fulltype-.5*ONE,active+halted-ONE,8)]
    receipt=[]
    for j,mass in enumerate(present):
        # The oriented edge must visit j iff its start is j or j-1. Compare
        # margins in MASS units; don't shift a small (.019) measurement by
        # 4 times the analogue error in a nominally-one gate. In particular
        # a held HL still needs its page-1 companion, which a forged HL lacks.
        need_page=page[j]+page[(j-1)%3]
        receipt.append(16*(.019*(2*need_page-ONE)-mass))
        receipt.append(16*(mass-1.125*need_page-.019*ONE))
    for i in range(6):
        for s in (-1,1):receipt.append(s*(regs[i]-ans_digit)-.45*ONE+32*(qi[i]+stage+halted-2*ONE))
    for v in receipt:alarms.append((v,-offwork-misext-allblank,48))
    for s in (-1,1):
        alarms.append((s*rawpair-.45*ONE,-offwork-misext-allblank-halted-stage,1000))
        for syn,end,miss,busy in ((syn1,end1,miss1,flying[0]),(syn2,end2,miss2,flying[1])):
            alarms.append((s*syn-.45*ONE,-offwork-miss-allblank-2*halted,1050))
            # Terminal check only (not the arithmetic issue margin). Once
            # all types/pages/limbs pass, the smallest nonzero hard residue
            # is one; leave 1/4 ID clearance for that mismatch.
            # 511 is the largest decoded radix pair. Legal data totals put
            # end1 in [-297,405], end2 in [-455,471], so 512 suffices to
            # inhibit an inapplicable interval without a 750x gain.
            alarms.append((s*end-.75*ref,-offwork-miss-busy,512))
    clear=logit([V.MASK],1e8)
    for v,g,b in alarms:ramp(v+b*g,clear)
    boot=workg-live;run=active
    # Physical positions 6/7/8 are v1 controls but v2 live RAM.
    role=lambda i:pos(2,J==i)+pos(2,J==i+14)
    # Assigning each alias on its proper layout with separate gates avoids
    # an unverified mutable "layout flag" at boot.
    small=pos(2,(J>=6)&(J<=8)); h=ctx.head('aliased low control is RAM')
    h.q[7],h.k[7]=180*small,pos(2,J==22);h.q[6],h.k[6]=100*ONE,bos
    low_is_ram=rd(h,pos(2,J==22))
    def ctrls(i):return [role(i)-ONE-low_is_ram]
    # A common family offset fixes the coda norm. The companion actually
    # carries the same value: readers do not divide by its small mass.
    for rr in (workg+pos(2,J<=6)-ONE,workg+v2+pos(2,(7<=J)&(J<=20))-2*ONE):
        yes(rr,logit([*scalar,*mirrors],2e6));yes(rr,logit(scalar,49.))
    codec='data'
    # Init: data by relative prompt addressing, check from ALL initial IDs.
    for i,z in enumerate(init):digits(boot+pos(2,J==i)-ONE,z)
    for i,z in enumerate(rommem):digits(boot+pos(2,J==6+i)+v2-2*ONE,z)
    const(boot+v2+frames+pads-2*ONE,V.EMPTY)
    for g in ctrls(6):const(boot+g,tk.I[0],64)
    # Reassert the complete native exposed file, not just the answer latch.
    dh=run+reg-ONE
    digits(dh,digit)
    for i in range(6):
        dst=run+pos(2,J==i)-ONE; old=digit
        for c in ('put','add'):
            g=dst+aidx[c][i]-ONE
            # Existing ruler on this row already reads the old digit.
            if c!='add':lin(g,-old,logit(ds,2*K*(dx-4.5)))
            lin(g,y,logit(ds,2*K*(dx-4.5)))
            if c=='add':
                b=old+y+32*g;col=logit(ds,-20*K*(dx-4.5))
                ramp(b-9.25*ONE,2*col);ramp(b-9.75*ONE,-2*col)
    mg=run+v2+mem-2*ONE; digits(mg,digit)
    # Address equality at a RAM writer; a window passes the signed change
    # y-old iff address==the immutable row index. 4 hinges per possible
    # source register, not 2 per register x 10 memory indices.
    loc=pos(2,np.clip(J-6,0,9));col=logit(ds,2*K*(dx-4.5));z=y-digit
    for i,x in enumerate(regs):
        u=32*(x-loc+20*(mg+aidx['sti'][i]-ONE))
        for a,s in ((16.,1.),(-16.,-1.)):
            ramp(u+a*ONE+z,s*col);ramp(u+a*ONE,-s*col)
    const(run+v2+pads-2*ONE,V.EMPTY,64)
    for j in range(2):
        row=run+pos(2,J==16+2*j)+v2-2*ONE
        push=(ONE-sf[0]) if not j else sf[0]-sf[1]
        pop=(ONE-sf[1]) if not j else sf[1]
        # Self-hold only on an occupied frame. Cancel on push/pop by adding
        # a larger fresh pointer / EMPTY write (never write the other half).
        ptr(row+sf[j]-ONE,pcval,tk.I);const(row-sf[j],V.EMPTY,128)
        ptr(row+groups['call']+push-2*ONE,ip+ONE,tk.I)
        const(row+groups['ret']+pop-2*ONE,V.EMPTY,4096)
    def flagsum(g,col):
        # On ADD or CMP these terms are the *difference* in flag value.
        lin(g+groups['add']+groups['cmp']-ONE,-flag,col)
        for i,x in enumerate(regs):
            z=x+y+32*(g+aidx['add'][i]-ONE)
            ramp(z-9.25*ONE,2*col);ramp(z-9.75*ONE,-2*col)
            p=g+aidx['cmp'][i]-ONE;z=x-y+32*p
            for a,b in ((-.75,2),(-.25,-2),(.25,-2),(.75,2)):ramp(z-a*ONE,b*col)
    for g in ctrls(6):
        p=run+g; clock=np.tile(pcix,2);valwrite(p+idle-ONE,fetchpc,packed,clock);valwrite(p-idle,ip,packed,clock)
        pg=logit(packed,np.repeat([-4*K,4*K],64));yes(p,-.5*pg);lin(p-atstop,flag,pg,2.);flagsum(p,pg)
    # Issue and inverted issue use THE SAME factored code, independently
    # reading ROM at a FETCH token. No MLP output feeds another head.
    codec=None;digits(run+ANS+halted+stage-2*ONE,ans_digit)
    for neg,gs in ((False,ctrls(7)),(True,[ANS-ONE])):
        if not neg:
            yes(workg+gs[0],logit(ids,1.5e6))
            # First sealed terminal pass: ARM, not the public HALT. Same
            # logical HL orbit and checksum, dominant *other* page. The next
            # tick rechecks the frozen values AND both new F limbs before
            # changing dominance to public HL. A real alarm erases both.
            for act,t in ((stage,int(rotate(HL))),(halted,HL)):
                yes(run+gs[0]+act-ONE,logit([t],35.))
        codec=None if neg else 'ir'
        transform=lambda t:465-np.asarray(t) if neg else np.asarray(t)
        for gg in gs:
            r=run+gg;const(boot+gg,int(transform(fetch[0])),128)
            if neg:digits(r+atstop-ONE,hval)
            else:
                const(r+atstop-ONE-flag,int(pre[0]),128);const(r+atstop+flag-2*ONE,int(pre[1]),128)
                const(r+stage+halted-ONE,HL,128)
            issue=r+idle-ONE
            for c,ops in [('put',('MOV','LOAD')),('add',('ADD',)),('cmp',('CMP',)),('sti',('STI',)),('ldi',('LDI',))]:
                g=issue+sum(op[n] for n in ops)-ONE
                # Independent centered A and value rulers. Address miss by
                # one costs exactly K, not a binary affine gate impersonator.
                ts=transform(q[c]).ravel();av=np.repeat(np.arange(6)-2.5,10);dv=np.tile(dx-4.5,6)
                yes(g,logit(ts,K*(36-av*av-dv*dv)));lin(g,aval-2.5*ONE,logit(ts,2*K*av))
                if c=='put':lin(issue+op['LOAD']-ONE,bval-4.5*ONE,logit(ts,2*K*dv))
                src=issue+op[ops[0]]-ONE
                for i,x in enumerate(regs):lin(src+bbidx[i]-ONE,x-4.5*ONE,logit(ts,2*K*dv))
            # Jump target t has decimal digits A,B in the actual word.
            def target(g,ts):
                a=pcix//10-3;b=pcix%10-4.5;yes(g,logit(ts,K*(48-a*a-b*b)));lin(g,aval-3*ONE,logit(ts,2*K*a));lin(g,bval-4.5*ONE,logit(ts,2*K*b))
            for g in (issue+op['JMP']-ONE,issue+op['JZ']+flag-2*ONE):target(g,transform(fetch))
            target(issue+op['CALL']-ONE,transform(q['call']))
            const(issue+op['JZ']-ONE-flag,int(transform(q['nop'][0])),128)
            const(issue+op['RET']-ONE,int(transform(q['ret'][0])),128)
            stop=issue+op['HALT']-ONE;ts=transform(q['halt']);yes(stop,logit(ts,K*(36-(dx-4.5)**2)))
            for i,z in enumerate(regs):lin(stop+qi[i]-ONE,z-4.5*ONE,logit(ts,2*K*(dx-4.5)))
            # LDI materialises its load as a paired PUT. No register or
            # accumulator changes on this address-to-value phase.
            lg=r+groups['ldi']-ONE;ts=transform(q['put']).ravel()
            av=np.repeat(np.arange(6)-2.5,10);dv=np.tile(dx-4.5,6)
            yes(lg,logit(ts,K*(36-av*av-dv*dv)))
            lin(lg,sum(i*z for i,z in enumerate(aidx['ldi']))-2.5*ONE,logit(ts,2*K*av))
            for j,bit in enumerate(addr):
                for l,m in ((v1,rommem),(v2,ram)):lin(lg+l+bit-2*ONE,m[j]-4.5*ONE,logit(ts,2*K*dv))
            ordinary=sum(groups[c] for c in ('put','cmp','add','sti','nop'));ft=transform(fetch)
            ptr(r+ordinary-ONE,ip+ONE,ft);ptr(r+groups['call']-ONE,tgt,ft)
            for j,which in enumerate((ONE-pop2,pop2)):ptr(r+groups['ret']+which-2*ONE,st[j],ft)
    codec=None
    # Running check. The pair always sums to 465 until the terminal commit.
    # Work in the one (layout-independent) lift window; logit j names raw
    # ID (-sum)%466. NEVER mint the check from the observed successor file.
    # On the accepted predecessor, C and prev denote the SAME sum. Use
    # its snapped (role-coded) representative plus signed effects; the
    # independent C read vetoes this write on mismatch.
    for l,g,of in zip((v1,v2),(pos(2,J==8)+v1-2*ONE,pos(2,J==22)+v2-2*ONE),(off1,0),strict=True):
        big=not of;x0=of*ONE+sum(init)+(sum(rommem) if big else 0)
        valwrite(boot+g,x0,ids,lift)
        v=run+g-stage-halted
        col=logit(ids,2*K*(lift-232.5));prev=data2 if big else data1
        # When (prev+rawpair)-expect == 0 AND rawpair == 0, prev is the
        # snapped representative of the sealed old C. Do NOT accumulate
        # fractional checkword error down a long sequence of verified writes.
        valwrite(v,prev,ids,lift)
        lin(v+idle-ONE,fetchpc-ip,col,65)
        lin(v+atstop-ONE,ht*ONE+hval-63*flag,col,100)
        for i,rr in enumerate(regs):
            lin(v+aidx['put'][i]-ONE,-rr,col)
        lin(v+groups['put']+groups['add']+groups['sti']-ONE,y,col)
        for j in range(10):
            if big:
                for i in range(6):lin(v+aidx['sti'][i]+regsbit[i][j]-2*ONE,-ram[j],col)
        for i,x in enumerate(regs):
            z=x+y+32*(v+aidx['add'][i]-ONE)
            ramp(z-9.25*ONE,-20*col);ramp(z-9.75*ONE,20*col)
        flagsum(v,64*col)
        if big:
            lin(v+groups['call']-ONE,(I0+1-V.EMPTY)*ONE+ip,col,70)
            for j,which in enumerate((ONE-pop2,pop2)):lin(v+groups['ret']+which-2*ONE,(V.EMPTY-I0)*ONE-st[j],col,70)
    # Seal/hold: from the prepared HARD residue, or its checked two limbs.
    # Only this writer needs a soft simultaneous symbol. Cancel the actual
    # inherited skip logits at these targets before laying down flat tops.
    ft=[*tk.FL,*hiword,*loword]; vv=run+ctrls(8)[0]+stage+halted-ONE
    for t in ft:
        raw=ctx.old.E@ctx.old.R[t]
        if raw.any():lin(vv,tok(ids,raw),logit([t],-1),65.)
    for _,f,col0 in ctx.hold:
        col=np.zeros_like(col0);col[ft]=col0[ft]
        if col.any():lin(vv,f,-col,3.)
    yes(vv,logit(ft,1e6));yes(vv,logit(tk.FL,12.));
    for act,z in ((stage,pf),(halted,fbit)):
        g=run+ctrls(8)[0]+act-ONE
        for a,t in enumerate(tk.FL):yes(g+(z-ONE if a==0 else -z),logit([t],-80.))
        for ts,bits,shift in ((hiword,hs,4),(loword,ls,0)):
            ix=np.arange(len(ts));
            for j,b in enumerate(bits):
                b=tok(ids,(lift>>(shift+j))&1) if act is stage else b
                for s in (0,1):yes(g+(b-ONE if s else -b),logit(ts[((ix>>j)&1)!=s],-80.))
    # A current permission needs the PREVIOUS successful terminal pass
    # (HL orbit, not PRE) and the CURRENT seal. The clock does not vote.
    # In a held file all six R packets are mixtures of digits and their own
    # shadows. Check their mass closure on each source *before* pooling: a
    # residual shock need not itself be a probability distribution. Taking
    # a signed sum at STATUS admits cancellation between different writers.
    # BOS is a fixed anchor; max over both signs is two ordinary soft reads.
    outside=tok(np.setdiff1d(ids,np.r_[ds, mate[ds]]))
    closure=zero()
    for sign in (-1,1):
        h=sel('register packet closure '+str(sign),zero());h.q[7]=1800*ONE
        h.k[7]=sign*outside+3*(reg-ONE)+(3+1/32)*bos-tok([V.BOS],sign)
        closure+=rd(h,reg,64)
    # A source-side closure alarm spends the receipt, as do the ordinary
    # two-sided syndromes. No sticky 'passed once' bit after a veto.
    ramp(closure-.5*ref-8*(offwork+misext+allblank),clear)
    for x,col in units.values():
        if col.any():ctx.ramp(x,col,sharp=64.)
    status_bad=bad+not_hl+3*closure
    ready=getattr(ctx,'isa_interval_contract',None)==STATUS_CONTRACT
    lanes={'scope':scope,'v1':v1,'v2':v2,'live':live,'halted':halted,'lowbad':lowbad,'badans':badans,'paired':rawpair,'syndrome1':syn1,'syndrome2':syn2,'post_failure':status_bad,'stage':stage,'not_hl':not_hl,'type_packet':fulltype,'bad_page':flag,'end1':end1,'end2':end2,'miss1':miss1,'miss2':miss2,'misext':misext}
    lanes.update(ref=ref,sep_balance=sep_balance,closure=closure,flying1=flying[0],flying2=flying[1])
    lanes.update({f'clause{i}':z for i,z in enumerate(receipt)})
    lanes.update(ports('isa',active=scope,violations=status_bad if ready else ONE,unstable=zero()))
    return {'skills':['isa'],'lanes':lanes}


def status_vetoes(ctx):
    """Build-time forms for the common monitor. Never emits a STATUS write.

    Call after monitor.geometry in the monitor's allocation scope, then
    ramp each positive form onto WAIT with weight 1e6. ARM pays for a prior
    check; it cannot bypass any current veto. Checking STATUS twice instead
    would expose a stale-permission interval.
    """
    from . import monitor
    from lfc.handbuilt.single.general_compiler import ONE,J,pos
    if ctx.owner!='monitor':raise ValueError('only the common monitor consumes the seal')
    x={k[4:]:v for k,v in ctx.rule_lanes.items() if k.startswith('isa.')}
    h=next(h for h in ctx.heads if h.name=='fixed STATUS or header')
    off=monitor.amplified_read(h,pos(1,J==1),128.)
    valid=x['sep_balance']-off-x['misext']
    for l in ('1','2'):
        ok=-off-x['miss'+l]
        for s in (-1,1):
            yield s*x['syndrome'+l]-.45*ONE+1050*(ok-2*x['halted'])
            yield s*x['end'+l]-.75*x['ref']+512*(ok-x['flying'+l])
    for s in (-1,1):yield s*x['paired']-.45*ONE+1000*(-off-x['misext']-x['halted']-x['stage'])
    yield x['closure']-.5*x['ref']+8*valid
    yield x['lowbad']-.5*ONE+8*(valid+x['v2']-ONE)
    yield x['badans']+x['bad_page']-.5*ONE+8*(valid+x['halted']+x['stage']-ONE)
    yield x['type_packet']-.5*ONE+8*(valid+x['halted']-ONE)
    for name,f in x.items():
        # The largest on-wire clause is <16 (page mass <=1 or digit
        # contrast <=9). One missing GET costs 2/3 here. Don't multiply
        # the small local port error in an enabled STATUS reader by 64.
        if name.startswith('clause'):yield f+32*valid


def check(canvas):
    """Judge only: all public fields must match the rooted stock projection."""
    from lfc.stage1b.checkers import compile_row
    if canvas['skill']!='isa':raise ValueError('not an ISA wire')
    return compile_row('isa',canvas['tokens'],canvas['kind'],abi='proof').check(canvas['writable']).violations
