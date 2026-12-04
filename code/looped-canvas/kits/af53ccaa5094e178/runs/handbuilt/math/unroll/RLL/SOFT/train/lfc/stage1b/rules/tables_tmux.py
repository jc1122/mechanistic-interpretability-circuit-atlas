"""Scratchless page scan with an independently rooted incumbent guard (<=40 records).

Read both fixed fields. Each page miss proposes another range; a match emits
an absolute record citation. Erasures start with page zero. The *same* 2S
heads (S = ceil(40 / pages)) are re-addressed every time. The scan does not
see the requested answer, public clock, gold record, or prior STATUS. A good
citation reads the addressed value, including the second place of ADD. A
forged citation cannot force a value and a substituted literal is never a
reason to overwrite its correctly held neighbour. On raw scalars and wrong
citations, the guard can itself repair from the unique immutable match. This
is not free: a full per-record checking and fallback data path remains. On
well-formed pending paths its outputs are inhibited. Only monitor writes HL.
No scratch, sidecar or halted feedback. Build only one tables provider.

The untyped root checks the first S guard rows, then issues the next page
or a provisional citation. The latter is re-encoded as an ordinary citation
on the next pass: **no literal on the issuance/priming leg**. On a miss at
the last page, a retry requests a full immutable re-read. Neither the retry
nor any proposed ordinal licenses copying an unchecked value. Each slot
advances independently (including on ADD). From a clean page the scan plus
publication takes <= P+1 ticks; this is a logical bound, not a noise result.

Physical ledger (D480 Route-A, 24 original 16-wide heads). Reuse the header
flags. Four payload/commit role switches, two relative suffix reads, five
GET extent heads (70 V), 2S angular page readers (scalar ID, invalid-field
V), 54 full-check addresses (sum-zero field contrasts + no-content reference;
14/10 also serve as page readers at P=4/8 via different Q fibres and V's),
nine numeric fallback value heads, three cited 7-by-9 ordinal ROMs, one
pending-payload scan; monitor adds one head. P=4/8: 109/103 total heads,
1744/1648 physical width. No dense per-record proposed-value table. GET is
immutable, all addresses learned-position Q/K specifications at compile time.
Parallel FF: 2(P+1+S) page/priming writers; 240 signed equality hinges;
2S root witnesses; 360 group and 320 ADD guarded value legs; six quadratic
family-bias rails. Add the inherited 465 slots and the 13 common monitor
slots (12 old STATUS outputs retired); four inherited serial GELUs. Plain
compile() is the four-page build; compile_pages is a build-time width knob.
"""
import numpy as np

SKILLS=('s5_table','z60_table','add_table')
PAGES=4
N=40


def compile(ctx):
    return compile_pages(ctx,PAGES)


def check(canvas):
    from .tables import check as table_check
    return table_check(canvas)


def compile_pages(ctx,pages):
    from lfc import vocab as V
    from lfc.handbuilt.single import core,general_tables as T
    from lfc.handbuilt.single.general_compiler import ANS,J,ONE,PROMPT,SCR,NT,logit,pos,token,zero
    from .tables import codes
    from . import monitor
    if pages not in (4,5,8):raise ValueError('unsupported page count')
    n=(N+pages-1)//pages
    tags={s:list(V.THOUGHT[204+j*pages:204+(j+1)*pages]) for j,s in enumerate((3,4))}
    seal=list(V.THOUGHT[144:184]);prime=list(V.THOUGHT[184:184+n]);retry=V.THOUGHT[200];labels={3:(V.S5,V.Z60),4:(V.DIGITS,)}
    def rd(h,form,gain):
        norm=max(1.,abs(form).max());x=h.read(form);h.v[-1]*=norm*gain;return x/(norm*gain)
    def flat(h,form):
        for f,coef in ((6,-1/9),(7,10/9)):h.q[f]=coef*ONE;h.k[f]=form
    header=next(h for h in ctx.heads if h.name=='header or scratch[0]');hdr={s:ctx.read_at(header,token(ids)) for s,ids in T.ALPHA.items()};scratch=ctx.read_at(header,SCR)
    first,bos=pos(1,J==1),pos(1,J==0);theta=core.THETA
    # An arbitrary raw literal, including a foreign-family one, is a request
    # for a fresh protected commit. Missing and page handles scan. Only the
    # *typed* page leg has any effect; a foreign page is a root, not a seal.
    raw=token([*V.S5,*V.Z60,*V.DIGITS,*seal,retry]);pending=token(set(range(NT))-set(np.flatnonzero(raw[:NT])))
    sw={};co={};noco={};off={}
    for ds,alph in labels.items():
        a=[i for ids in alph for i in ids]
        for bank,p,bonus in [('payload',sw,zero()),('anchored commit',co,pending)]:
            h=ctx.head(f'{bank} {ds}');h.q[7],h.k[7]=100*ONE,first+token(a)+5*SCR;h.q[6],h.k[6]=160*(2*ONE-ANS+bonus),bos
            p[ds]=rd(h,first,64.);(off if bank=='payload' else noco)[ds]=rd(h,ONE-first,64.)
    ctx.gate_base(-2e5*sum(sw.values()))
    # Compare a page of records by two integer token labels (zero is legal).
    # Only an equality tent emits a citation. The output alphabet separates
    # a search miss from an unchecked apparent literal, even if kA==kB.
    keyform=sum(token(a,np.arange(len(a))-.5*(len(a)-1)) for a in T.ALPHA.values());valid=token([i for a in T.ALPHA.values() for i in a]);q=[]
    for side in range(2):
        h=ctx.head(f'fixed suffix {side}')
        for f,w in enumerate((3.,2.,1.,1.,1.)):
            ang=theta[f]*(3-side+J);h.q[f]=160*w*pos(3,np.cos(ang));h.q[f+8]=-160*w*pos(3,np.sin(ang));h.k[f]=ONE
        q.append(rd(h,keyform,16.))
    # Root cannot select two strides at the same untyped Q. Its first
    # page uses the immutable check; on a miss issue typed page one.
    pageset=tags[3]+tags[4];root=token(set(range(NT))-set(pageset)-set(prime)-set(np.flatnonzero(raw[:NT])))
    # On a root handle preselect page zero in the grammar-specific pass. For
    # untyped MASK include both sets of fallback readers below via their own
    # independent Q/K root slots when necessary.
    for ds,alph in labels.items():
        for p,t in enumerate(tags[ds]):
            ctx.ramp(token([t])-.5*ONE-4*off[ds],logit([tags[ds][p+1] if p+1<pages else retry],1200.))
        for r,t in enumerate(prime):ctx.ramp(token([t])-.4*ONE-4*off[ds],logit([seal[r]],6000.))
        ctx.ramp(root+token(tags[7-ds])-.5*ONE-4*off[ds],logit([tags[ds][1]],1200.))
    h=ctx.head('pre-GET extent');h.q[7],h.k[7]=96*ONE,PROMPT+token([V.GET])+2*SCR;ext={}
    for i,k0 in enumerate(sorted(set(s*r+1 for s in labels for r in range(N)))):
        if i and i%16==0:
            oth=ctx.head(f'pre-GET extent {i}');oth.q[:],oth.k[:]=h.q,h.k;h=oth
        ext[k0]=rd(h,pos(1,J<=k0),32.)
    scanheads=[]
    for i in range(n):
        k=[];invalid=[]
        for side in range(2):
            h=ctx.head(f'page key {side} station {i}');scanheads.append(h)
            for ds,f in [(3,6),(4,5)]:
                th=theta[f];ang=np.arange(pages)*2*np.pi/pages;cx=token(tags[ds],600*np.cos(ang));cy=token(tags[ds],600*np.sin(ang));t=82*th
                h.q[f],h.q[f+8]=np.cos(t)*cx+np.sin(t)*cy,-np.sin(t)*cx+np.cos(t)*cy
                kc=np.zeros_like(J,float);ks=kc.copy()
                for p in range(pages):
                    if p*n+i<N:
                        col=1+ds*(p*n+i)+side;kc[col]=np.cos(ang[p]-th*col);ks[col]=np.sin(ang[p]-th*col)
                h.k[f],h.k[f+8]=pos(1,kc),pos(1,ks)
            k.append(rd(h,keyform,16.));invalid.append(rd(h,ONE-valid,16.))
        # For each page the same physical pair supplies different station
        # operands. Invalid/unknown handles never turn a signed delta into
        # a live match. Sharp triangle, bounded intercept on *both* tails.
        for ds,radix in ((3,120),(4,10)):
            delta=radix*(k[0]-q[0])+k[1]-q[1]
            for p,t in enumerate(tags[ds]):
                if p*n+i>=N:continue
                x=delta-32000*(off[ds]+sum(invalid)+ext[1+ds*(p*n+i)]+token(set(range(NT))-{t}));y=logit([seal[p*n+i]],6000.)
                for dx,w in ((.42,1.),(0.,-2.),(-.42,1.)):ctx.ramp(x+dx*ONE,w*y,sharp=128.)
    # Protected commit. No unchecked marker can inject a value. Reference
    # contrasts and role suppression from the measured tables-v1 rule.
    for ds,alph in labels.items():
        a=[t for ids in alph for t in ids];book=codes(ds);ncode=book.shape[1];prior=512. if ds==3 else 256.;rad=.6 if ds==3 else .8;d=[zero() for _ in range(N)]
        for side in range(2):
            qcol=pos(1,(J>=2)&((J-2-side)%ds==0));dist=3-side
            for lo in range(0,N,16):
                nums=np.arange(lo,min(lo+16,N));loc=1+ds*nums+side;use=pos(1,np.isin(J,loc))
                for j in range(-1,ncode):
                    reuse=(lo==32 and j>=0 and bool(scanheads));h=scanheads.pop() if reuse else ctx.head(f's{ds} guard {side} coord{j} bank{lo}');f=4;th=theta[f];form=zero() if j<0 else sum(token(b,rad*book[:len(b),j]) for b in alph)
                    score=form-100*(ONE-token([*a,V.BOS]))-80*(ONE-use-qcol-bos)+np.log(prior/32)*bos+200*SCR
                    active=ONE-token(pageset) if reuse else ONE
                    if reuse:h.q[7],h.k[7]=active,score
                    else:flat(h,score)
                    h.q[f]=np.cos(th*dist)*active+pos(3,(J==1)*(np.cos(th*(dist+1))-np.cos(th*dist)));h.q[f+8]=-np.sin(th*dist)*active+pos(3,(J==1)*(np.sin(th*dist)-np.sin(th*(dist+1))))
                    h.k[f]=np.log(prior)*qcol;h.k[f+8]=-5/th*qcol
                    for r,col in zip(nums,loc):d[r]+=(1 if j>=0 else -ncode)*rd(h,qcol-prior*pos(1,J==col),16.)
        # Root is untyped. Use only its first S already paid guard rows for
        # the initial page; this is necessary on both schemas (same MASK Q).
        # A foreign page is also an erasure, never a trusted address.
        firstpage=root+token(tags[7-ds]);notroot=token(set(range(NT))-set(np.flatnonzero(firstpage[:NT])))
        for r in range(n):ctx.ramp(d[r]+.065*ONE-24*(off[ds]+ext[ds*r+1]+notroot),logit([prime[r]],48000.),sharp=1024.)
        # Compact scalar field reads: two homogeneous coordinates rather
        # than a 600-cell. Per-family quadratic bias is immutable. Plane
        # normals operate in the *field's* units; no group arithmetic.
        b=np.arange(120);xy=np.stack(((b%10-4.5)/4.5,(b//10-5.5)/5.5),1) if ds==3 else ((b-4.5)/4.5)[:,None]
        K=24000.;gain=.8;eps=.035
        for lo in range(0,N,16):
            nums=np.arange(lo,min(lo+16,N));ids=3+ds*nums;source=[]
            for j in range(xy.shape[1]):
                h=ctx.head(f's{ds} value coord{j} bank{lo}');slot=pos(3,J==1) if ds==4 else zero();M=2048.
                content=sum(token(aa,np.log1p(gain*xy[:len(aa),j])) for aa in alph);flat(h,content-80*(ONE-token([*a,V.BOS]))+np.log(M)*bos+200*SCR)
                for f,on,cols in [(4,ONE-slot,ids),(5,slot,ids+1)]:
                    miss=ONE-bos-pos(1,np.isin(J,cols));th=theta[f];h.q[f],h.q[f+8]=np.cos(80*th)*on,-np.sin(80*th)*on;h.k[f]=-120*miss
                source.append([rd(h,M*pos(1,(J==col)|((J==col+1) if ds==4 else False))-bos,16.) for col in ids])
            # Reuse the same pointed value head on every genuine citation.
            # A *forged* citation is excluded by the rooted match at that r.
            if lo==0:
                point=[]
                for jj in range(ds-2):
                    h=ctx.head(f's{ds} certified value {jj}');cols=3+ds*np.arange(N)+jj
                    # Apply CRT to *record ordinals*, not physical columns:
                    # at 40 records the old 11x13 column clock aliases +143.
                    pick=np.isin(J,cols);ix=(J-3-jj)/ds
                    for f,period in ((6,7),(7,9)):
                        w=2*np.pi/period;th=theta[f];a1=w*np.arange(N)-th*82;h.q[f],h.q[f+8]=400*token(seal,np.cos(a1)),400*token(seal,np.sin(a1));h.k[f],h.k[f+8]=pos(1,pick*np.cos(w*ix-th*J)),pos(1,pick*np.sin(w*ix-th*J))
                    point.append([rd(h,sum(token(aa,gain*xy[:len(aa),j]) for aa in alph),16.) for j in range(xy.shape[1])])
            ys=[sum(logit(aa,2*K*xy[:len(aa),j]/(eps*gain)) for aa in alph) for j in range(xy.shape[1])]
            for ii,r in enumerate(nums):
                g=d[r]+.065*ONE-24*noco[ds]-24*ext[ds*r+1];recheck=token([seal[r]])
                def put(base,src,bounded):
                    for u,y in [*((eps*v,z) for v,z in zip(src,ys)),(zero(),-sum(ys))]:
                        ctx.ramp(base+u,y,sharp=1024.)
                        if bounded:ctx.ramp(base-.14*ONE+u,-y,sharp=1024.)
                put(g-.25*recheck,[v[ii] for v in source],True)
                for jj,vs in enumerate(point):put(g-.25*token(set(range(NT))-{seal[r]})-.25*(ANS-pos(3,J==jj)),vs,False)
        for skill,aa in T.ALPHA.items():
            if aa in alph:
                f=hdr[skill]-4*scratch-4*noco[ds];y=logit(aa,2*K*(8-(xy[:len(aa)]**2).sum(1)))
                ctx.ramp(f-.25*ONE,y);ctx.ramp(f-.75*ONE,-y)
    h=ctx.head('pending payload or BOS');h.q[7],h.k[7]=100*ONE,2*ANS+pending-token([V.BOS])+2.35*bos
    miss=rd(h,ANS,32.);lanes={}
    for s in SKILLS:lanes.update(monitor.ports(s,active=hdr[s]-4*scratch,violations=2*miss,unstable=zero()))
    return dict(skills=list(SKILLS),lanes=lanes)
