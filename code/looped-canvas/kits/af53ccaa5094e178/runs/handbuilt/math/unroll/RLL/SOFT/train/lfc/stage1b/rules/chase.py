"""Decimal chase on a soft tape. Build-time forms only; no clock or checker in a tick.

L selects one of two decimal strides/five layouts; H selects an immutable
start. T/A issue the first edge, M retains a checked middle short edge, B
issues the last short edge. A long successor copies its parent's *record
address* in five bounded bits. Each rank re-reads both key and value. F is
a node from that ROM, not permission to publish. The public writer reads a
separate F page, verifies its value/source and consults a prefix rejection
scan. Without a grounded write it holds the incumbent literal (or EMPTY on
an untyped row). A presented record reference is tested against its KEY.

ARM = complete, checked, already rendered field; SEA = another such check
with previous ARM; five dual-rail colours bind SEA to the actual terminal
column. The integrator's monitor consumes row-wise vetoes (never old HL).
These witnesses have a latency; two consecutive checks are not a proof
against a coherent replacement of an entire soft frame. See chase.md.

Allocation above Route A: 2 arity + 3 key-transpose + 1 longest-question
+ 3 root/relay + 1 predecessor + 10 short/terminal value/key + 1 paired
middle-key + 1 earlier-gap + 1 field-page heads (16 wide each). STATUS
reuses spare query planes on the ROMs. One shared BOS/GET pool, no head or
GELU per long rank. FF: L/H gates, bounded relay-bit rails, shared key
slopes/upper hinges for two lookup banks, middle-colour capture and key
checks, decimal F masks, 6 lexical bit corrections and a presence term in
one commit window, source/field checks, and a single rank-factored hold
canceler shared with colour writes. Width/structural counts in the receipt.
"""
import numpy as np


def check(canvas):
    from lfc.stage1b.checkers import compile_row
    if canvas['skill'] != 'chase':
        raise ValueError('not chase')
    return compile_row('chase', canvas['tokens'], canvas['kind'], abi='proof').check(canvas['writable']).violations


def compile(ctx):
    from lfc.stage1b.rules.monitor import ports
    from lfc import vocab as V
    from lfc.handbuilt.single import core
    from lfc.handbuilt.single.general_compiler import ONE, SCR, ANS, PROMPT, NT, J, logit, pos, token, zero
    sizes=(7,8,10,21,31);width=lambda m:len(str(m-1));cut=lambda m:1+2*width(m)*m
    digits=list(V.DIGITS); names=list(V.THOUGHT[:31]);refs=list(V.S5[:31]);isref=token(refs);nodes=np.arange(31); handles=list(V.S5[78:98]);layout=list(V.S5[73:78])
    early=list(V.S5[32:73]);saved=list(V.Z60[:41]);middle=list(V.THOUGHT[128:169]);term0=list(V.THOUGHT[169:210]);term1=list(V.THOUGHT[210:251]);field=[*V.S5[98:120],*V.Z60[41:50]];relay=[*V.Z60[50:60],*V.THOUGHT[31:62]];arm=V.THOUGHT[252];sealed=V.THOUGHT[253]
    work=SCR+ANS;bos=pos(1,J==0);s0=pos(2,J==0);mon=pos(0,J==0);th=core.THETA;K=60.;U={}
    def fixed(name,score):
        h=ctx.head(name); h.q[7],h.k[7]=ONE,score; return h
    def read(h,f,gain=12.):
        x=h.read(f); h.v[-1]*=gain;return x/gain
    def add(x,y):
        k=x.tobytes()
        if k not in U:U[k]=[x,y.copy()]
        else:U[k][1]+=y
    def bias(g,ts,c):
        y=logit(ts,c)
        add(g+.75*ONE,2*y);add(g+.25*ONE,-2*y)
    get=next(h for h in ctx.heads if h.name=='BOS/GET multiplicity');size={m:3*ctx.read_at(get,pos(1,J==cut(m))) for m in sizes}
    ar=pos(3,1+J.clip(0,100));a=fixed('arity',60*ar);b=fixed('scratchless arity',60*(ar+110*s0));sm,lg=[read(a,pos(3,J==n-1))-read(b,pos(3,J==n-1)) for n in (4,8)];scope=sm+lg;ctx.gate_base(-1e5*scope)
    # Zero on a supported payload, not the difference of two nearly-one
    # writable LayerNorm values. A high-slope comparison must not amplify
    # the tiny variation in the norm of the last answer or scratch[0].
    legal=work-ONE-read(a,ONE-pos(3,(J==3)|(J==7)))-read(b,ONE-s0)
    sm=ONE-read(a,ONE-pos(3,J==3));lg=ONE-read(a,ONE-pos(3,J==7))
    wrongsize={m:sum(size[u] for u in sizes if u!=m) for m in sizes}
    def keys(m):
        w=width(m);same=[u for u in sizes if width(u)==w];Z=65536.;z0=Z+np.mean([2*sum(w+sum(map(int,str(i).zfill(w))) for i in range(u))+44 for u in same]);out=[]
        for start in range(0,m,16):
            h=ctx.head(f'packed keys w{w}:{start}');score=token(digits,np.log1p(np.arange(10)))+np.log(Z)*bos-48*(ONE-PROMPT)
            h.q[5]=1e5*token([t for t,k in zip(layout,sizes) if width(k)!=w]);h.k[5]=pos(1,J==4);rat=(th[7]/th[6])**2
            for f,c in [(7,1/(1-rat)),(6,-rat/(1-rat))]:h.q[f],h.k[f]=ONE,c*score
            for r in range(start,min(m,start+16)):
                p=1+2*w*r; col=(J==p+w-1).astype(float)+(10*(J==p) if w==2 else 0);out.append(z0*read(h,pos(1,col)-(11. if w==2 else 1.)/Z*bos,512.))
        return out
    sk,bk=keys(10),keys(31);key=[bk[r]+(sk[r] if r<10 else zero())+80*sum((size[m] for m in sizes if r>=m),start=zero()) for r in nodes]
    h=ctx.head('long request');qs=np.arange(4)
    pages=sorted({(width(m),int(col)) for m in sizes for col in cut(m)+2*width(m)*(1+qs)});handles=handles[:len(pages)]
    for i,m in enumerate(sizes):
        f=2+i; w=width(m); mask=np.isin(J,cut(m)+2*w*(1+qs)).astype(float); aq=-th[f]*(cut(m)+8*w+(7 if m<=10 else 11));hs=token([layout[i]])
        h.q[f],h.q[f+8]=1e5*np.cos(aq)*hs,1e5*np.sin(aq)*hs;h.k[f],h.k[f+8]=pos(1,mask*np.cos(th[f]*J)),pos(1,-mask*np.sin(th[f]*J));add(legal-wrongsize[m]+.5*ONE,logit([layout[i]],2*K)+logit(refs[m:],-4*K))
    h.q[7],h.k[7]=ONE,60*token([digits[d] for d in (0,4,5,6,7,8,9)])+100*bos
    unit=ctx.read_at(h,ONE)
    for (w,col),t in zip(pages,handles):add(legal+s0+ctx.read_at(h,pos(1,J==col))-unit-.5*ONE,logit([t],2*K))
    for i,m in enumerate(sizes):
        w=width(m);base=legal-wrongsize[m]
        for q,col in enumerate(cut(m)+2*w*(1+qs)):
            long=ctx.read_at(h,pos(1,J==col));t=handles[pages.index((w,col))];add(base+pos(3,J//w==q)-long-.5*ONE,logit([t],2*K))
    def rom(name,ids,cols,w,use=None,*,null=()):
        # In particular the *present one-place citation* votes for BOS on a
        # tens reader. A trace amount of a rival two-place ID cannot wake it.
        h=ctx.head(name);ids=np.asarray(ids,dtype=int);use=np.ones(len(ids),bool) if use is None else use;center=np.where(w==1,32.,134.)[use]
        for f,per in ((6,13),(7,17)):
            freq=2*np.pi/per;z=(freq-th[f])*J;ang=freq*cols[use]-th[f]*center
            h.q[f]=1.e6*token(ids[use],np.cos(ang));h.q[f+8]=1.e6*token(ids[use],np.sin(ang));h.k[f]=pos(1,(J>=1)*np.cos(z));h.k[f+8]=pos(1,(J>=1)*np.sin(z))
        guard=48*ONE+3.e6*token([*ids[~use],*null]);h.q[4],h.q[12]=np.cos(th[4]*78)*guard,-np.sin(th[4]*78)*guard;h.k[4]=bos
        return h
    ww,rc=np.array(pages).T;oc=rc-2*ww+1
    rs=np.r_[np.arange(10),nodes];sw=np.repeat([1,2],[10,31]);cols=2*sw*(rs+1)
    hdr=[*handles,*relay];iw=np.r_[ww,sw];uc=np.r_[oc+ww-1,cols];ou=rom('start units',hdr,uc,iw);ot=rom('start tens',hdr,uc-1,iw,iw==2);hop=rom('request',handles,oc+2*ww-1,ww)
    ds=token(digits,np.arange(10));source=read(ou,ds)+10*read(ot,ds);issued=read(ou,pos(1,J>=1));have=read(hop,pos(1,J>=1));two,three=[read(hop,token([digits[i]])) for i in (2,3)];short=two+three
    prev=ctx.head('rank predecessor or null');fs=SCR-s0
    for f,weight in enumerate((3.,2.,1.,1.,1.)):
        aa=-th[f];prev.q[f]=72*weight*np.cos(aa)*fs;prev.q[f+8]=72*weight*np.sin(aa)*fs;prev.k[f]=SCR
    prev.q[7],prev.k[7]=24*ANS,pos(2,1+J.clip(0,24));prev.q[6],prev.k[6]=48*ONE+2.e6*token(handles),bos
    pn=read(prev,token(names+refs));pr=read(prev,isref);ppos=read(prev,SCR);parent=read(prev,token(names,nodes-15))/.99+15*ppos;parent_r=read(prev,token(refs,nodes-15))/.99+15*ppos
    # Speculatively transport only the predecessor's record ADDRESS. In the
    # next tick its immutable value supplies the lookup. No premature public
    # write: the later comparison waits for the real grounded predecessor.
    abc=rs;mass=read(prev,token(term0),96.);pop=np.array([int(r).bit_count() for r in abc]);base=logit(relay,K-3*pop)
    add(legal+.75*ONE,2*base);add(legal+.25*ONE,-2*base);add(.5*ONE-2000*mass+8*legal,logit(relay,-2*K))
    for i in range(5):
        bit=(abc>>i)&1;z=2000*read(prev,token(np.array(term0)[bit==1]),96.)+8192*legal;y=logit(relay,6*(2*bit-1))
        add(z-.52*ONE,y);add(z-1.02*ONE,-y)
    def record(label,groups,offset=0,tens=False):
        ids=sum(groups,[]); w=np.tile(sw,len(groups));col=np.tile(cols,len(groups))-offset*w-int(tens)
        return rom(label,ids,col,w,w==2 if tens else None)
    def value(label,groups):
        u=record(label+' units',groups);t=record(label+' tens',groups,tens=True)
        return read(u,ds)+10*read(t,ds),read(u,pos(1,J>=1)),u,t
    def ky(label,groups):
        u=record(label+' key units',groups,1);t=record(label+' key tens',groups,1,True)
        return read(u,ds)+10*read(t,ds),u,t
    a0,alive,au,at=value('first value',[early,saved]);ak,aku,akt=ky('first',[early,saved]);nextkey,_,nu,nt=value('selected short source',[early,middle]);fin,live,fu,ft=value('terminal value',[term0,term1]);fk,fku,fkt=ky('terminal',[term0,term1]);
    # The two key positions of a wide middle citation share a phase. Read
    # their scalar in ratio 10:1; one-place citations send the even col away.
    start=1+2*sw*rs;mku=rom('middle paired key',middle,start,sw);fold=J-(J%2==0)
    for i,per in ((6,13),(7,17)):
        angle=2*np.pi/per*fold-th[i]*J;mku.k[i]=pos(1,(J>=1)*np.cos(angle));mku.k[i+8]=pos(1,(J>=1)*np.sin(angle))
    q5=-np.log(10)*ONE-1.6e5*token(middle[:10]);mku.q[5],mku.q[13]=np.cos(th[5]*134)*q5,-np.sin(th[5]*134)*q5
    mku.k[5]=pos(1,((J>=1)&(J%2==0))*np.cos(th[5]*J));mku.k[13]=pos(1,-((J>=1)&(J%2==0)).astype(float)*np.sin(th[5]*J));midkey=read(mku,ds);mlive=read(mku,pos(1,J>=1))
    # A legitimate alternate ref denotes the cited KEY (not its ordinal).
    # Scratch never has a short-2/3 first/middle citation. Read the one-
    # and two-place ref in otherwise idle planes of these same two ROMs.
    for reader,target,center in ((aku,1+2*nodes,32.),(nu,1+2*nodes,32.),(mku,1+4*nodes,134.)):
        for f,per in ((6,13),(7,17)):
            angle=(2*np.pi/per)*target-th[f]*center;reader.q[f]+=3072.*token(refs,np.cos(angle));reader.q[f+8]+=3072.*token(refs,np.sin(angle))
    # First missing checked field, in rank order. Never use a readiness bit
    # at STATUS as an input to a worker. BOS means no scratch is missing.
    front=fixed('earlier ungrounded rank',400*bos+pos(2,368-64*J.clip(0,24))-6.0e6*token([arm]));rank=pos(2,J.clip(0,24))+pos(3,20)
    front.q[6],front.k[6]=rank,64*SCR;front.q[5],front.k[5]=4.0e6*token(handles),bos
    blocked=read(front,SCR);badprefix=blocked
    # A and M are provenance, not answers. One shared second lookup suffices:
    # once M is checked, archive A's original address in `saved`; its value
    # remains accessible for checking M but no longer competes for issue.
    group0=[term0,early,saved];group1=[term1];bands=[*group0,term1,middle];flat=sum(bands,[]);bias(legal,flat,K+.12)
    for side,sl in ((sm,slice(0,10)),(lg,slice(10,None))):add(.65*ONE-side+4*legal,logit(sum((band[sl] for band in bands+[relay]),[]),-2*K))
    def veto(cond,ts,w=120.):add(cond+128*legal,logit(ts,-w))
    veto(.65*ONE-issued,sum(group0,[]));veto(short-.35*ONE,term0);veto(.65*ONE-short,early+saved+term1);veto(mlive-.35*ONE,early);veto(.65*ONE-mlive,saved);veto(.65*ONE-three,middle)
    for r in nodes:
        def pick(g):return sum(([a[10+r]]+([a[r]] if r<10 else []) for a in g),[])
        ta,tb=pick(group0),pick(group1);add(key[r]+ONE+128*legal,logit(ta+tb,.95))
        for v,ts in ((source,ta),(nextkey,tb)):
            add(v+ONE+128*legal,logit(ts,-.95));add(key[r]-v-.35*ONE+128*legal,logit(ts,-8.))
    # Same 5-bit colour, injective within either stride. The wide even
    # units column and odd tens column share it; no sixth address bit.
    colour=np.where(fold%4==1,(fold-1)//4,26+(fold-3)//4)
    def ordinalbits(h):return [read(h,pos(1,(J>0)*(2*((colour>>j)&1)-1))) for j in range(5)]
    ob=ordinalbits(mku);rb=ordinalbits(fku);mm=colour[start]
    actual_r=read(fku,pos(1,(J>0)*np.where(J%2,(J-1)//2,(J-2)//4)))
    for j,(x,y) in enumerate(zip(ob,rb)):
        for sg in (-1,1):veto(sg*(3*x+y)-.4*ONE,[t for t,idx in zip(middle,mm) if 2*((idx>>j)&1)-1 != sg],12.)
    veto(1.50*ONE-alive-mlive-live,middle)
    def mismatch(delta,gate,ts,scale=50.):
        for sign in (-1,1):veto(sign*delta-.38*ONE+128*gate,ts,scale)
    mismatch(midkey-a0,mlive+sm-2*ONE,middle);mismatch(11*midkey-a0,mlive+lg-2*ONE,middle);mismatch(fk-a0,-mlive,middle)
    # Complete re-read of the real first/middle/terminal keys every time F
    # is issued. Missing addresses and the earliest missing ancestor inhibit.
    receipt=[*field,arm,sealed];bias(legal,receipt,K+.105);veto(2.50*ONE-live-issued-have-pn,receipt);mismatch(source-parent,-have-pr,receipt);mismatch(actual_r-parent_r,-have-pn+pr,receipt);veto(short-alive-.35*ONE,receipt);veto(three-mlive-.35*ONE,receipt);veto(badprefix-.45*ONE,[arm,sealed]);mismatch(ak-source,short-ONE,receipt);mismatch(midkey-a0,three+sm-2*ONE,receipt);mismatch(11*midkey-a0,three+lg-2*ONE,receipt);mismatch(fk-source,-short,receipt);mismatch(fk-nextkey,short-ONE,receipt)
    lo=[read(fu,token([d])) for d in digits];hi=[read(ft,token([digits[i]])) for i in (1,2,3)];hi=[ONE-sum(hi),*hi]
    for j,y in enumerate(lo):veto(.8*ONE-y,[t for i,t in enumerate(field) if i%10==j],24.)
    for j,y in enumerate(hi):veto(.8*ONE-y,[t for i,t in enumerate(field) if i//10==j],24.)
    # Renderer: addressed position = candidate value + 1. No asserted digit
    # from STATUS. Worst-case blank needs room for 0..m-1 positions (present).
    dest=rom('certified value or BOS',field,nodes+1,np.ones(31));pg=(J>=32)&(J<=62);pt=(J>=63)&(J<=93);inpage=(J>=1)&(J<=93);ix=(J-1)%31
    for f,per in ((6,13),(7,17)):
        phase=2*np.pi/per*(ix+1)-th[f]*J;aq=2*np.pi/per*(nodes+1)-th[f]*97
        dest.q[f],dest.q[f+8]=6.e5*token(field,np.cos(aq)),6.e5*token(field,np.sin(aq));dest.k[f],dest.k[f+8]=pos(1,inpage*np.cos(phase)),pos(1,inpage*np.sin(phase))
    dest.q[5],dest.k[5]=36*(pos(3,J%2==1)-pos(3,J%2==0)),pos(1,pg.astype(float)-pt);dest.k[4]-=.30*pos(1,pg|pt)
    has=read(dest,pos(1,inpage));surf=np.where(pt,ix//10,np.where(pg,ix%10,ix));shown=surf%10;observed=read(dest,pos(1,inpage*surf))
    # Signed, amplified bit read, opposite bits are vetoes rather than logit
    # bonuses on the winner. If F is absent use the visible incumbent. At
    # the frontier F may render; the tail keeps its actual old literals.
    pub=names+digits;P=K+.46;own=token(pub);slope=.8
    bias(legal,pub,P-2.);bias(legal,[V.EMPTY],P);bias(legal+isref+SCR-2*ONE,refs,P+.09);veto(SCR-.4*ONE,digits);veto(ANS-.4*ONE,names)
    hold=[];change=[]
    for i in range(6):
        if i<4:
            b=lambda x:2*((x>>i)&1)-1;nv=read(dest,pos(1,inpage*b(shown)));old=token(names,b(nodes%10))+token(digits,b(np.arange(10)))
        else:
            b=lambda x:2*((x>>(i-4))&1)-1;nv=read(dest,pos(1,inpage*b(ix//10)));old=token(names,b(nodes//10))
        y=slope*old[:NT];hold.append((old,y));change.append((nv-old,y))
    # Homogeneous Hamming score: winner height is independent of the total
    # incumbent mass. A slew in its URI companions must not erode a held bit.
    yc=logit(names,2.-6*slope)+logit(digits,2.-4*slope)+logit([V.EMPTY],-.60)
    hold.append((own,yc));change.append((ONE-own,yc+logit(pub,.18)))
    # The linear part of this bit mux shares the skip-cancellation below.
    # Atomic write: missing URI, missing F, ungrounded prefix or a different
    # currently cited immutable VALUE all select the old code. The two edges
    # share their cancelers across six bit planes; neither edge is a clock.
    actual=read(dest,pos(1,inpage*ix));flow=fk-source+ak-nextkey
    # On a long edge flow is cited key - source. On a short edge the
    # independently checked first key cancels the root: also require the
    # terminal key - its selected source. For a held ref the extra key
    # reads in ak and nextkey are identical. In integer packets the two
    # source residuals are in [-60,60]; they cannot hide a field error.
    missing=read(dest,bos)+read(fu,bos)
    edge=10*(64*(actual-fin)+flow-2112*(missing+blocked-legal));yy=sum((y for _,y in change))
    for delta,y in change:
        add(edge+4.6*ONE+delta,y);add(edge-4.6*ONE+delta,-y)
    add(edge+4.6*ONE,-yy);add(edge-4.6*ONE,yy)
    inc=15*SCR+4.5*ANS+(token(names,nodes-15)+token(digits,np.arange(10)-4.5))/.985
    # The seal verifies the resident PUBLIC result against the live immutable
    # terminal read, not simply the presence of its URI. Repeat with no gap.
    mismatch(observed-inc,-isref,[arm,sealed]);mismatch(actual-fin,zero(),[arm,sealed]);veto(1.55*ONE-own-isref-has,[arm,sealed]);
    # Preserve the *same* ref (four inherited 600-cell coordinates) until a
    # rooted F disproves it. On a correct ref the name need not be written.
    for owner,z,y in ctx.hold:
        if owner=='tables' and y[refs].any():hold.append((z,logit(refs,.40*y[refs])))
    hold.append((isref,logit(refs,-7.2)+logit(pub+[V.EMPTY],-.40)))
    for side,refkey in ((sm,ak),(lg,11*midkey)):
        mismatch(observed-refkey,side+has-2*ONE-own-blocked,refs+[arm,sealed]);
    veto(.5*ONE-5000*token([arm]),[sealed],120.)
    # Carry the actual terminal colour on the SECOND checked pass. Five
    # binary pairs only, reusing the middle-capture V's. A single slipped
    # terminal URI disagrees with some bit on the input to the next tick.
    cert=np.array([V.S5[31],*V.S5[93:98],V.THOUGHT[251],V.THOUGHT[254],V.THOUGHT[255],V.GROW]).reshape(5,2);stamps=cert.flatten().tolist()
    for x,y in U.values():y[stamps]+=y[sealed]
    bias(legal,stamps,-.85)
    code=[(rb[j],logit(cert[j],[-.75,.75])) for j in range(5)]
    used=sorted(set(pub+refs+[V.EMPTY,*layout,*handles,*relay,*flat,*receipt,*stamps]));A=ctx.old.R[used]@ctx.old.E.T
    for _,zz,y in ctx.hold:
        if y[used].any():
            if zz[NT:].any():raise ValueError('hold is not a token form')
            A+=y[used,None]*zz[None,:NT]
    for x,y in hold:A-=y[used,None]*x[None,:NT]
    l,s,r=np.linalg.svd(A,full_matrices=False);ok=s>1e-9
    if np.max(np.abs(A-(l[:,ok]*s[ok])@r[ok]))>1e-7:raise ValueError('hold factorization is not lossless')
    cancel=[(token(range(NT),v),logit(used,-a*col)) for v,a,col in zip(r[ok],s[ok],l[:,ok].T)]
    ctx.mux(legal,cancel+code,bound=2.)
    for x,y in U.values():
        if y.any():ctx.ramp(x,y)
    # Separate scan of the *entire* payload. No averaging of a sparse veto.
    fkt.q[5],fkt.k[5]=mon,1400*work+400*bos-1.2e7*token([sealed]);miss=read(fkt,work)
    # At STATUS only, use the idle address of a payload ROM to check that a
    # hard substituted check ID has not replaced a real public field.
    fku.q[5],fku.k[5]=mon,180*work+80*bos-440*token(pub+refs);miss+=read(fku,work)
    # STATUS is the only querying role on this plane of each reader. Test
    # each required bit separately, with remaining terminal mass as the
    # homogeneous noise allowance. Opposite errors on two slots cannot sum
    # to zero: each softmax compares *source rows* against immutable BOS.
    hs=iter((ou,ot,hop,prev,au,at,aku,akt,nu,nt,fu,ft));term=token(term0+term1)
    for j in range(5):
        for bit in (0,1):
            h=next(hs);select=((mm>>j)&1)==bit;st=token([*np.array(term0)[select],*np.array(term1)[select]])
            h.q[5],h.k[5]=mon,140*bos+1.6e6*(st-.60*term-20*token([cert[j,bit]]));miss+=read(h,work,16.)
    # Independent live check for a slipped F at a named scratch field:
    # test both parity classes before any other row can publish on a stale
    # receipt. A changed URI alone and a lone SEL/HL cannot authorize.
    for bit,h in enumerate((fu,ft)):
        h.q[5],h.k[5]=mon,155*SCR+160*token(names[bit::2])+195*bos-1.6e6*token(field[bit::2]);miss+=read(h,work,16.)
    return {'skills':['chase'],'lanes':{'scope':scope,'prefix_veto':blocked,'seal_gap':miss,**ports('chase',active=scope,violations=miss,unstable=zero())}}
