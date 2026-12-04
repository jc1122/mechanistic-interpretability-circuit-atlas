"""COUNT and SORT: project a zero-scratch wire onto its input-rooted answer every tick.

Six private 16-wide heads: three header/BOS selectors (count, sort, not-units;
1 position V each), uniform fixed columns >=2 (10 V), EQ position (1 ruler
V), and query-relative fetch (10 letters + family). On a live
wire with EQ at fixed index J the pool has J-1 entries. The fixed EQ's value
supplies exactly 1/(J-1): ratios do not depend on a continuously modulated
BOS logit. Bin i pools letter i (COUNT) or digits <=i (SORT). Exclude header,
subtract the COUNT query once. Scratch/overlength veto. No running total.

COUNT scores decimal k using one masked affine per queried letter (20 GELUs),
4 for the two slot intercepts, 80 hinges (10 letters x 4 decade resets x 2).
Tens is nearest to (count-4.5)/10. Units subtract ten at each supported decade.
SORT: 9 CDFs, one .5 anchor term, common canceler = 11 GELUs. Six soft slot
bits select 1,2,4,8,16,32 copies of that SAME unit (12 GELUs). Adjacent logit
gaps change sign at CDF[d] - j - .5. The bit selectors have a flat enabled
interior, not an analogue position slope or a next-symbol pointer. 28 inherited
COUNT/SORT answer slots recycled before appending. No other old outputs edited.

Gains below are V/reader changes of units for the six private addresses;
no added layer, optimizer, prompt features at runtime, or solver. No unchecked
incoming digit/DONE can hold back a rewrite. Two reports (no new heads) for
the shared monitor: on a legal fixed count (n<=49) or sort (n<=48) prompt, no
scratch, all writers commit their rooted digit on this very pass and hold it.
See measured limits: a finite Gaussian upset can invalidate this postcondition.
"""
import numpy as np


def compile(ctx):
    from lfc import vocab as V
    from lfc.handbuilt.single.general_compiler import ANS, PROMPT, J, ONE, logit, pos, token
    from lfc.handbuilt.single import core, isa_single as isa
    from lfc.stage1b.rules.monitor import ports

    def read(h, source, gain):
        x = h.read(source)
        h.v[-1] *= gain
        return x/gain

    # Slot is an analog LN read only *before* this selection; once the fixed
    # header wins, its pos-only V is the same at every supported query/slot.
    def schema(name, tag, last, units=False):
        h = ctx.head(name+' schema')
        h.q[7] = 8*ONE
        h.k[7] = 10*(pos(1,J==1) + token([tag]) - 2*ONE + 1.5*pos(1,J==0)
                      + 3*pos(2,J==0) + 3*pos(1,J>last))
        if units:
            h.q[6],h.k[6] = 8*(pos(3,J==1)-ONE),10*pos(1,J==1)
        # The units comparator consumes an *inactive* flag. On its active
        # interior the selected fixed header literally writes zero.
        return read(h,ONE-pos(1,J==1) if units else pos(1,J==1),128.)
    count = schema('count',V.COUNT,49+4)
    sort = schema('sort',V.SORT,48+2)
    inactive = schema('not count units',V.COUNT,49+4,True)

    hist=ctx.head('uniform word bins')
    hist.q[7], hist.k[7] = 6*ONE, 6*(pos(1,J>=2)-ONE)
    z=[read(hist,token([t,*V.DIGITS[:i+1]]),192.) for i,t in enumerate(V.LETTERS)]
    ruler=ctx.head('fixed EQ ruler')
    # Header or scratch is a zero-valued sink on foreign wires, so the
    # amplified ruler does not change their pre-MLP norm. Every surviving
    # digit read comes from the same immutable terminal, not a row label.
    ruler.q[7],ruler.k[7] = 8*ONE,8*(PROMPT+token([V.EQ])+3*(pos(1,J==1)-token([V.COUNT,V.SORT]))+6*pos(2,J==0))
    # A small semantic part attenuates with input blur like the numerator.
    eta=1/48.
    field=np.where(J>=2,1./np.maximum(1,J-1)-eta,0.)
    u=read(ruler,pos(1,field)+eta*token([V.EQ]),4096.)

    query=ctx.head('query before EQ')
    for i,w in enumerate(isa.REL_W):
        # Only distances 2,3 occur on the live COUNT wire. Never decode a
        # 257-frequency writable-position curve just to distinguish two slots.
        for k,fun,sign in ((i,np.cos,1.),(i+8,np.sin,-1.)):
            a,b=fun(2*core.THETA[i]),fun(3*core.THETA[i])
            query.q[k]=sign*8*w*(a*ONE + (b-a)*pos(3,J==1))
        query.k[i]=4*ONE
    qi=[read(query,token([t]),128.) for t in V.LETTERS]
    family=read(query,token(V.LETTERS),128.)

    # Restrict unused legacy execution to its own wires (incl. ISA aliases
    # on attacker-independent headers). Do not damp the new payload/monitor.
    # Anchor guards are sharpened before this shared reader. Never touch an
    # appended peer: the last inherited unit is Route A's endpoint canceler.
    slots=[j for j,(o,_,_) in enumerate(ctx.units) if o in ('count','sort')]
    base_end=next(j for j,(o,_,_) in enumerate(ctx.units) if o=='endpoint cancel')+1
    ctx.inhibit([*range(ctx.old.units),*(ctx.old.units+j for j in range(base_end) if j not in slots)],-8192*(count+sort))
    mon=pos(0,J==0)
    def ramp(x,y,sharp=64.):
        if slots:
            j=slots.pop(0)
            if not any(k==ctx.old.units+j and np.array_equal(f,-1e5*mon) for k,f in ctx.damp):
                raise ValueError('inherited STATUS inhibitor changed')
            # Replace the OLD status inhibitor along with the old program.
            # Merely reusing its slot would add -1e5*delta_mon to one leg of
            # a CDF/canceler pair under an answer pulse. New gates include role.
            ctx.units[j] = ctx.units[j][0], sharp*x+1e5*mon, y/sharp
        else: ctx.ramp(x,y,sharp=sharp)

    p=np.arange(10)-4; M=8192.; slope=logit(V.DIGITS,M*2*p)
    for mass,q in zip(z,qi,strict=True):
        gate=4*(count+ANS+q-2.5*ONE)
        ramp(mass-u+gate,slope); ramp(gate,-slope)
    for col,bias in ((pos(3,J==0),24-10*p*p-89*p),(pos(3,J==1),24-p*p-8*p)):
        gate=4*(count+col-1.5*ONE); y=logit(V.DIGITS,M*bias)
        ramp(u+gate,y); ramp(gate,-y)

    # Rank bits only choose the *sign of a wide mux*. Their analog magnitude
    # cancels, including under a small residual shock at an intact position.
    k=np.arange(10); M=16384.; rank_y=logit(V.DIGITS,-M*(9-k))
    gate=4*(sort+ANS-1.5*ONE); cancel=logit(V.DIGITS,1024./2)
    for d,g in enumerate(z[:9]):
        y=logit(V.DIGITS[:d+1],M); ramp(g+gate,y); cancel-=y
    ramp(u+gate,.5*rank_y);ramp(gate,cancel-.5*rank_y)
    for i in range(6):
        bit=pos(3,((J>>i)&1)*(J<48)); enable=4*(sort+bit-1.5*ONE)
        y=(1<<i)*rank_y; ramp(u+enable,y); ramp(enable,-y)
    if slots: raise ValueError('unused inherited hist slots')

    for mass,q in zip(z,qi,strict=True):
        for d in (10,20,30,40):
            off=-1.5*inactive-(1-d/60)*(family-q)
            x=mass-(d+.5)*u+off
            ramp(x+.2*u,-25*slope,sharp=4096.); ramp(x-.2*u,25*slope,sharp=4096.)
    null=0*ONE
    return {'skills':['count','sort'],'lanes':{
        **ports('count',active=count,violations=null,unstable=null),
        **ports('sort',active=sort,violations=null,unstable=null),
        'not_count_units':inactive,'unit':u,'query_family':family,
        **{f'letter_or_cdf_{i}':v for i,v in enumerate(z)},
        **{f'query_{i}':v for i,v in enumerate(qi)}}}


def check(canvas):
    from lfc.stage1b.checkers import compile_row
    skill=canvas['skill']
    if skill not in ('count','sort'): raise ValueError('expected count or sort')
    return compile_row(skill,canvas['tokens'],canvas['kind'],abi='proof').check(canvas['writable']).violations
