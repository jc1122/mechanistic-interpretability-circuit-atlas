"""Packet rails (post-pack, opt in). packet/1 and reader/2 remain loadable.

Reader/3: compile(parent, readers='copy'|'tables'|'isa') at the same post-pack
boundary. The opt-in reader/3 loader installs the matching sparse ends. Each
replica has K token electrodes + a token unit + three (16 positions + unit)
fields. K is the complete vocabulary except for the string wire's 18-class
quotient (all unrelated IDs share OTHER). Position references travel through
E/P and the actual grid. The peak-relative token decoder on tables/ISA reads
in units of the row's peak token electrode: a separate unit pilot can clip
on the p99 activation grid. Do not sum 466 noisy zeros for a unit. One local position read per nibble, no positional dictionary dot
product. A normalized untied U reads replicated ternary voltages after the
late activation seam. The classification at that seam has finite clearance.
The real Q/K/V/O group read precedes a serial bit restorer; mid-act8 sees
0 or 1, not a fractional layout vote. A second bit reader precedes arithmetic.
Two extra table heads each read 8+8 ordered issue-operand bits from one
answer slot. Both operands must reappear before a non-scalar can commit.
On ISA PRE/ARM check actual IR/F, checksum, public data and query. On public
HALT ignore private minorities; certify the snapped public primaries using
an independent prompt-rooted terminal comparison. This costs a FIXED 640
shared-weight ALU sublayers (PublicFold), including on nonterminal ticks;
only permission, never a payload, leaves the verifier. No extra recurrent
slot, external trace, data-dependent program dispatch or stopping clock.
Head buses: strings 27x3x4 + mode/extent (D464, 13 symbol GELUs); tables
80x2x8 + GET/three suffixes/pending/two 16-bit pair heads (D1392, 332);
ISA 71x3x5 + 24 scalar/geometry, two IR, two F, overrun, EQ and verifier
heads (D1632, 932). The local pre-FF roles/index occupy 36 scalars plus one
MASK bit on tables. These costs exclude the serial address tests, code
restorers and ALUs; see contract.md. Width alone understates the cost.

reader/2 is a new wiring, NOT a quantized copy of the old dense block. The
FP32 parents' QR basis, tiny command ports, foreign-wire inhibits and enormous
late ballast are not put on a ternary grid. Recompile the named readers in
code units. A fixed-address head reads a bundle of 2 or 3 consecutive prompt
fields into distinct bit lanes. Its V is zero unless that exact field is at
that key. Thus a partial or absent final bundle cannot leak another record.
One bank of parallel real softmax heads; one genuine late symbol-dictionary
GELU and write, with serial pointwise decoders and combinational logic between
them. No Python decode, token argmax, target, external lengths, conditional
runtime program lookup, early exit, input-derived integer indexing or replay
trace. Only soft tokens persist. ISA is one v4 *micro*-transition per tick,
including a PRE and ARM check; a bad receipt clears, never re-signs a donor.
Exact finite allocations in layout(), including diagonal bus O (not a dense
parameter secretly exempted from projection). A rank-pack of the old single
parallel GELU cannot implement the same serial map. See contract.md for
charged depth, probe scope and non-equivalence to a universal dense parent.
Only the common monitor truth table consumes the published readiness bit;
prior STATUS is not read. Never prefilter seal/1's 1/6144 nibbles: the CRC
must check/strip BEFORE this chart; composition is opt-in and needs grading.

Packet rail v1: a **serial, pre-QKV** compiler primitive, not a skill.

Only soft tokens persist. Replace the *entry* code of token t by e_t and of
segment row i by (e_(i//32), e_(i%32)). Recover the old embedding and position
INSIDE the bank. Crucially, there is no raw-x skip around this decoder. The
normal re-embedding, final LN/U, clock, readout observer and monitor stay put.
No external IDs, role masks, inferred lengths, code choices or pass counters.

One coordinate rule for the whole vocabulary. A probability has three states:
absent, companion, member. Two piecewise linear clips make their log weights
-32, 0, log(16) (up to an irrelevant common offset). A single soft address
over the old embedding dictionary normalizes them. Thus a pair of members
weighs 1:1; one member plus companions weighs 16:1[:1]. This does NOT turn
an ISA shadow/limb or a table two-hot into a singleton. Integers and flags
are symbols or signed reads of these packets, not 512x 'continuous digits'
to round at their output. Multi-level arithmetic histograms are NOT bits.

For p within 1/96 in infinity norm of any normalized scalar, balanced pair,
16:1 pair or 16:1:1 triple, BOTH clip arguments are on constant pieces, even
on the absent coordinates. For the position conjunction a perturbation this
size moves a sum by <=2/96 (clearance >=1/4). All other entry coordinates are
unread. Hence in real arithmetic DC=0, and D(bank o C)=0 for ANY finite bank,
including its residual, LN, attention and re-embedding. This is local to each
supported packet centre, not a continuous global nearest-token selector. A
positive distance of the *emitted* packet from the sloping bands is separately
required for a well on the actual orbit. At most three occupied lanes; V=466.
The tiny softmax absent-tail changes the dictionary mean by <V exp(-32) times
its diameter. It changes no slope on a plateau. Fresh innovation AFTER C or
in the reader's weights is not covered. No claim for an uncertified microcode.

Ledger: V input lanes, ceil(P/32)+32 position lanes (P=4*(1+pos_cap)). 2V
scalar clips on the probability rails; P clips on positional ANDs. A clip is
a pair of exact ReLU hinges (the clipped evaluation avoids subtracting two
large floats). One static dictionary softmax / weighted V read, no sequence
attention head or new slot. P independent position conjunctions multiply a
second dictionary. Both dictionaries are real, checkpointed parameters. All
lanes/dictionaries/clips are REUSED across sites, skills and ticks. Entry and
core time-share residual coordinates; at cap 256 the entry needs 531 lanes,
not an extra 531 if the core already fits. Extra serial depth and parameters
are not free. No GOLD/TIME input, guard hook, optimizer, or hard off-ramp.

`compile` is a post-pack transform (see the opt-in marked kit adapter in the
contract evidence directory). The logical rule v1 ABI has NO pre-QKV site
and forbids a second owner; do not pretend this is a parallel ctx.ramp rule.
Monitor retains sole STATUS authority. `check` is judge-only.
"""
from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

POST_PACK = 'packet/1'
GROUP = 32
LO = (3/256, 1/4)
HI = (9/512, 5/16)


class PacketRail(nn.Module):
    """Runs on the entry residual, no aux inputs (not even the immutable kind)."""
    def __init__(self, c):
        super().__init__()
        self.v = c.vocab_size
        self.p = 4*(1+c.pos_max_index)
        self.groups = (self.p+GROUP-1)//GROUP
        if self.v+self.groups+GROUP > c.width:
            raise ValueError('packet transport does not fit physical width')
        self.token = nn.Linear(self.v,c.width,bias=False)
        self.position = nn.Linear(self.p,c.width,bias=False)
        # Two different physical rails; never share a percentile scale across
        # an amplitude threshold and a membership threshold.
        self.slope = nn.ParameterList(nn.Parameter(torch.tensor([1/(b-a)])) for a,b in zip(LO,HI))
        self.lower = nn.ParameterList(nn.Parameter(torch.tensor([a])) for a in LO)
        self.lift = nn.ParameterList(nn.Parameter(torch.tensor([a])) for a in (32.,math.log(16.)))
        self.pos_lower = nn.Parameter(torch.tensor([1.25]))
        self.pos_slope = nn.Parameter(torch.tensor([2.]))

    def logits(self, p):
        # Shared affine stencil, hardtanh equals relu(t)-relu(t-1) exactly.
        return sum(F.hardtanh((p-a)*s,0.,1.)*w for a,s,w in zip(self.lower,self.slope,self.lift))

    def forward(self, x):
        p = self.logits(x[..., :self.v]).softmax(-1)
        j = self.v+self.groups
        pair = x[...,self.v:j,None] + x[...,None,j:j+GROUP]
        flag = F.hardtanh((pair.flatten(-2)[...,:self.p]-self.pos_lower)*self.pos_slope,0.,1.)
        return self.token(p) + self.position(flag)


@torch.no_grad()
def compile(ctx, *, readers=None):
    """packet/1 by default. readers=copy/tables/isa selects reader/3; suffix .v2 selects reader/2."""
    if readers is not None:
        return compile_readers(ctx,readers)
    from lfc.model import LFC
    if not isinstance(ctx,LFC):
        raise TypeError('packet/1 needs the post-pack ctx (marked LFC), not Assembly; see kit adapter')
    c=ctx.config
    if not (c.done_slot and c.loop_bank and c.bank_size==1 and not c.tied and c.positions=='learned'
            and hasattr(c,'packet_rail') and not c.packet_rail and not getattr(c,'input_seal',False)
            and not getattr(c,'reader_chart','')):
        raise ValueError('need a non-recoded marked rail parent and opt-in loader')
    m=LFC(replace(c,packet_rail=True)).eval().requires_grad_(False)
    msg=m.load_state_dict(ctx.state_dict(),strict=False)
    rail=m.blocks[0].packet
    assert not msg.unexpected_keys and set(msg.missing_keys)=={'blocks.0.packet.'+n for n in rail.state_dict()}
    rail.token.weight.copy_(ctx.ends.embed.weight.T)
    rail.position.weight.copy_(ctx.ends.pos.weight.T)
    v,p,g=rail.v,rail.p,rail.groups
    e=m.ends.embed.weight; e.zero_(); e[:,:v].fill_diagonal_(1)
    z=m.ends.pos.weight; z.zero_(); i=torch.arange(p)
    z[i,v+i//GROUP]=1;z[i,v+g+i%GROUP]=1
    m.temperature=ctx.temperature; m.train_streams=list(ctx.train_streams)
    return dict(skills=[],lanes={'masses':[0,v],'segment_bank':[v,v+g],'segment_offset':[v+g,v+g+GROUP]},
                net=m,kind=POST_PACK,width=c.width,entry_used=v+g+GROUP,clips=2*v+p,
                added_parameters=sum(t.numel() for t in rail.parameters()),new_sequence_heads=0,static_dictionary_softmax=1)


def check(canvas):
    from ..checkers import compile_row
    return compile_row(canvas['skill'],canvas['tokens'],canvas['kind'],abi='proof').check(canvas['writable']).violations


# reader/2. Clipped piecewise-linear gates throughout. Each bit test has a
# flat core; a real-valued perturbation outside both wells is not authenticated.
def clip(x):
    return F.hardtanh(x,0.,1.)


def bit(x):
    return clip(4*x-1.5)


def threshold(x, t):
    return clip(4*(x-t)+.5)


def put(g, a):
    return g.unsqueeze(-1)*a


def mux(g, a, b):
    return b+put(g,a-b)


def box(x, alpha):
    """Snap to the plateau around an integer. alpha < .5; no rounding op."""
    return clip((.5+alpha-x.abs())/(2*alpha))


def lookup(word, table):
    """Compile-wired, real-amplitude reads. One live component per legal field."""
    return word @ table.to(word.dtype)


def layout(skill):
    # Full V/P charts are serial, not extra recurrent rows. Raw prompt stores
    # NO fetched result; every prompt-column group competes with the BOS anchor.
    if skill.endswith('.v3'):
        name=skill.split('.')[0];plan=layout(name)
        if skill in ('isa.public.v3','isa.peak.public.v3'):plan['aux']+=['rooted public comparison']
        if name=='tables':plan['aux']+=['issued-left-right.0','issued-left-right.1']
        return plan
    if skill=='copy': return dict(groups=[(2+3*i,3) for i in range(27)],aux=['mode','extent'],bits=4)
    if skill=='tables':return dict(groups=[(1+2*i,2) for i in range(80)],aux=['GET','column161','column162','column163','pending'],bits=8)
    if skill=='isa':return dict(groups=[(1+3*i,3) for i in range(71)],aux=['scratch'+str(i) for i in range(23)]+['ans','smallIR','wideIR','smallF','wideF','layout','EQ'],bits=5)
    raise ValueError('unsupported reader chart: '+str(skill))


def hadamard(rows, n):
    # First half of rows of a 2-adic Walsh table; exactly +/-1, no runtime ID.
    a=rows[:,None]; b=torch.arange(n)[None,:];u=a&b;parity=torch.zeros_like(u)
    for i in range(n.bit_length()):parity^=(u>>i)&1
    return (1-2*parity).float()


class BundledQ(nn.Module):
    def __init__(self,H):
        super().__init__();self.H=H;self.amplitude=nn.Parameter(torch.full((H,1),16.))

    def forward(self,x):
        # A constant query (BOS fallback address), 16-wide, slow rotary pair.
        z=x[...,:1].unsqueeze(-1)*0+self.amplitude
        return F.pad(z,(7,8)).flatten(-2)


class BundledKV(nn.Module):
    def __init__(self,H):
        super().__init__();self.H=H;self.key=nn.Parameter(torch.full((H,1),8.));self.value=nn.Parameter(torch.ones(H,16))

    def forward(self, bus):
        k=F.pad(bus[...,:1]*self.key,(7,8));v=bus[...,1:]*self.value
        return torch.cat((k.flatten(-2),v.flatten(-2)),-1)


class BusOutput(nn.Module):
    """Diagonal physical O. Dense expansion for quant/2's read-only observer.
    Not a masked dense learned tensor: one parameter per wire, every parameter
    is tested, including adversarial off-grid shifts. Change of architecture.
    """
    def __init__(self,D):
        super().__init__();self.gain=nn.Parameter(torch.ones(D))

    @property
    def weight(self):return self.gain.diag()

    def forward(self,x):return x*self.gain


class CodeNorm(nn.Module):
    """Final per-row energy normalization. Unlike ordinary LN, does not subtract
    mean or uplift unassigned axes. Fixed total pre-U L2 norm = 1 (replica units).
    """
    def __init__(self,D):
        super().__init__();self.weight=nn.Parameter(torch.ones(D));self.bias=nn.Parameter(torch.zeros(D))

    def forward(self,x):return F.normalize(x,dim=-1)*self.weight+self.bias


class ReaderBlock(nn.Module):
    """Address -> bit lanes -> parallel finite circuit -> public symbol writer.

    The nonzero Q/K/V coefficients are shared pointwise gains, not a secretly
    unprojected copy of a dense matrix. A key stencil is a clipped conjunction
    of IMMUTABLE position/token bits or current field memberships; the only
    fitted-address primitive here is ordinary all-valid-keys softmax (no mask
    except PAD). At a present bundle each lane has ideal vote 1/2 or 1/3; snap
    it about that spacing, not a small arbitrary absolute command voltage.
    """
    def __init__(self,c):
        super().__init__();self.v3=c.reader_chart.endswith('.v3');self.peak=c.reader_chart in ('tables.peak.v3','isa.peak.public.v3')
        self.rooted=c.reader_chart in ('isa.public.v3','isa.peak.public.v3');self.dyadic=self.rooted or c.reader_chart in ('isa.dyadic','isa.v3')
        self.skill='isa' if self.dyadic else c.reader_chart.split('.')[0]
        self.H=c.heads;self.D=c.width;self.V=c.vocab_size
        self.plan=layout(c.reader_chart if self.v3 else self.skill);self.ng=len(self.plan['groups']);H=self.H;V=self.V;P=4*(1+c.pos_max_index);self.seg=P//4
        # Encoded input token bits (mixed packets), *independently* encoded
        # segment bits; decoding the latter never observes the row's token.
        self.te=512 if self.skill=='isa' else 64 if self.skill=='tables' else 32
        self.te0=hadamard(torch.arange(V),self.te) if self.skill=='isa' else self.symbol_signs(V,self.te).float()
        self.tokread=nn.Parameter(self.te0.clone()); del self.te0
        self.posread=nn.Parameter(hadamard(torch.arange(16),16))
        # Factorized position code instead of 1028 random codeword decisions
        # on 32 coordinates. Eight copies of 2 antipodal nibbles would alias.
        # Split 12 bits into 3 nibble fields, each a 16-chip Walsh word.
        self.pe=48;self.reps=self.D//(self.te+self.pe)
        # Bus readers aggregate 2 or 3 admitted keys; BOS gets half an address
        # step and therefore supplies the well-defined zero on an absent group.
        self.q=BundledQ(H);self.kv=BundledKV(H);self.out=BusOutput(self.D)
        # One affine/GELU/affine on *role-coded* symbol indicator bits. The
        # intermediate code is [M primary Walsh, M occupied Walsh, type].
        # The unembedding, too, compares sign words, not QR axes. Shifted
        # ternary noise at a structural zero of an old huge dense row was
        # especially bad. Here dense sign rows have actual information in
        # every chip, not reserved zero lanes. Real axes and weights graded.
        # A physical output is a Walsh symbol word (singleton) or the mixture
        # of sign words (minorities). ISA uses a distinct coda below.
        self.ow=512 if self.skill in ('tables','isa') else 64
        self.register_buffer('outids',self.output_vocab().long());self.nout=len(self.outids)
        self.mlp=nn.Sequential(SlotHinge(self.nout),nn.GELU(),nn.Linear(self.nout,self.ow,bias=False))
        with torch.no_grad():self.mlp[2].weight.copy_(self.writer_words()[self.outids].T)
        # A genuine ReLU plateau in front of FC1. A small off-grid bias in a
        # live diagonal matrix must not write hundreds of independent symbols:
        # use independent commuting scalar readers instead (see SlotHinge).
        if self.dyadic:
            self.contrast=nn.Parameter(torch.ones(1))
        elif self.skill=='isa':
            self.cut=nn.Parameter(torch.tensor([5/256]));self.softwidth=nn.Parameter(torch.tensor([1/128]))
        # Threshold/slope are one shared physical scale apiece, not precision-
        # protected floats in a buffer. Diagnostic buffers are signs/addresses.
        self.register_buffer('ordinals',torch.arange(self.seg))
        self.register_buffer('tokids',torch.arange(V))
        self.register_buffer('group_off',torch.tensor([i for i,n in self.plan['groups']]))
        if self.skill=='isa': self.isa_tables()
        if self.v3:self.build_chart3()
        if self.rooted:self.root=PublicFold()

    def build_chart3(self):
        from lfc import vocab as V, status_wire
        ids=sorted({*V.LETTERS,V.MASK,V.BOS,V.EQ,V.EMPTY,V.COPY,V.REVERSE,status_wire.DONE}) if self.skill=='copy' else list(range(self.V))
        self.reg('chart_ids',ids);self.te=len(ids)+int(len(ids)!=self.V);self.pe=52
        self.reps=self.D//(self.te+self.pe)
        if not self.reps:raise ValueError('reader/3 transport does not fit')
        if hasattr(self,'tokread'):del self.tokread
        del self.posread
        if hasattr(self,'contrast'):del self.contrast
        self.ow=self.te
        self.mlp=nn.Sequential(SlotHinge(self.nout),nn.GELU(),LevelWriter(self.te,self.outids,self.chart_ids,self.skill=='isa'))

    @staticmethod
    def symbol_signs(V,N,salt=19):
        # Deterministic dense +/-1 spread spectrum, stored as actual weights
        # of the ordinary E/U. Decoding uses this same *architecture* sign
        # stencil. No data, fitting, probes or gold in this codebook.
        gen=torch.Generator().manual_seed(salt);return (2*torch.randint(2,(V,N),generator=gen)-1).to(torch.int8)

    @staticmethod
    def position_words(P):
        p=torch.arange(P);return torch.cat([hadamard((p>>k)&15,16) for k in (0,4,8)],-1).to(torch.int8)

    @staticmethod
    def word_table(V, ids):
        t=torch.zeros(V,len(ids),dtype=torch.int8);t[ids,torch.arange(len(ids))]=1
        return t

    def output_vocab(self):
        from lfc import vocab as V, status_wire
        ids=([*V.LETTERS] if self.skill=='copy' else [*V.S5,*V.Z60,*V.DIGITS,*V.THOUGHT[:140]])
        return torch.arange(V.size()) if self.skill=='isa' else torch.tensor(sorted({V.MASK,V.EMPTY,status_wire.DONE,*ids}))

    def isa_tables(self):
        from .isa import book
        from lfc import vocab as V
        from lfc.handbuilt.single.isa_single import Tok
        # All integer buffers below are fixed *permutations* (wire incidence),
        # not quantizer-exempt analog reader magnitudes. Only a digit, pointer
        # or case selector is formed; no program answer is in a table.
        t=Tok();self.d0=V.DIGITS.start;self.i0=t.I[0];self.hl=t.S['HL'];self.f0=t.FL[0];self.empty=V.EMPTY
        self.fl=t.FL;self.pre=[self.f0+self.hl,self.f0+self.hl+1];self.high=list(range(172,202));self.low=list(range(202,218))
        self.reg('fetch',book()['fetch']);ds=[*V.DIGITS,*range(self.i0,self.i0+128),V.EMPTY];self.reg('scalars',ds);self.reg('shadows',list((*V.S5,*V.Z60))[:len(ds)])
        self.base1=6*self.d0+self.i0+465;self.base2=self.base1+10*self.d0+4*V.EMPTY
        self.reg('lift',(-self.tokids-self.base2)%466)
        self.reg('orbit',torch.cat((self.fetch,torch.tensor([*self.pre,self.hl]))));self.reg('rot',(self.orbit+155)%465)
        self.reg('opids',[11+i for i in range(8)]+[1,2,3]);self.reg('getcols',range(213));self.reg('digits',list(V.DIGITS))
        # Separate physical vocab lanes. Noise cannot turn an architectural
        # *absence of a connection* into a full-strength ROM or floor read.
        # This is not a dense array with masked perturbed coefficients.
        self.reps=self.D//(self.V+48);self.te=self.V;del self.tokread
        self.ow=self.V;self.nout=2*self.V
        self.mlp=nn.Sequential(SlotHinge(self.nout),nn.GELU(),DyadicWrite(self.V) if self.dyadic else FloorWrite(self.V))

    def reg(self,name,x):self.register_buffer(name,torch.as_tensor(x,dtype=torch.long))

    def writer_words(self):
        return hadamard(torch.arange(self.V),self.ow) if self.ow>=self.V else self.symbol_signs(self.V,self.ow,223).float()

    @torch.no_grad()
    def install_ends(self,e):
        if self.v3:
            self.install_v3_ends(e);return
        if self.skill=='isa':
            self.install_mass_ends(e)
            with torch.no_grad():e.pos.chips.copy_(self.position_words(4*self.seg))
            return
        e.embed.weight.zero_();e.pos.weight.zero_();n=self.te+self.pe;r=self.reps
        e.embed.weight[:,:n*r].view(self.V,r,n)[:,:,:self.te]=self.tokread[:,None,:]
        e.pos.weight[:,:n*r].view(-1,r,n)[:,:,self.te:]=self.position_words(4*self.seg)[:,None,:]
        e.norm=CodeNorm(self.D)
        # Dense, independent ordinary U (including every structural zero).
        # Set the matched sign read to 16 nats on a scalar winner in FP32.
        e.readout.weight.copy_(16*self.expand(self.writer_words())/math.sqrt((self.D//self.ow)*self.ow))

    def transport(self,x):
        """Two independent charts, averaged across physical replicas; no row-id.
        E occupies token chips, P position chips. Under shifted grids zero
        coefficients in the opposite half ARE dithered. Denoise before use.
        """
        if self.v3:
            mass,ratio=self.entry_codes(x);dec=bit(ratio);i=self.tokids.new_tensor(range(4*self.seg))
            flags=bit(dec[...,0,i&15]+dec[...,1,(i>>4)&15]+dec[...,2,i>>8]-2)
            if self.te!=self.V:mass=self.scatter(mass[...,:len(self.chart_ids)],self.chart_ids)
            return mass,flags.unflatten(-1,(4,self.seg))
        n=self.te+self.pe;xx=x[...,:n*self.reps].unflatten(-1,(self.reps,n)).mean(-2)
        pos=xx[...,self.te:].unflatten(-1,(3,16));shape=pos.shape[:-2];words=self.posread
        dec=bit((pos@words.T)/16);index=self.ordinals
        # Select among nibbles by a full match. Only one public positional
        # code has all three nibbles; PAD has none and cannot write.
        pids=torch.arange(4*self.seg,device=x.device);a=clip(dec[...,0,pids&15]+dec[...,1,(pids>>4)&15]+dec[...,2,pids>>8]-2.)
        if self.skill=='isa':
            # One positive common gain from all chip copies divides out; no
            # read of model weights in the forward, no recomputed gold seal.
            mass=xx[...,:self.V];return mass/mass.sum(-1,True).clamp_min(.25),a.unflatten(-1,(4,self.seg))
        corr=xx[...,:self.te]@self.tokread.T/self.te
        # One-hot on the intended symbol. Relative (difference-to-best) well
        # rather than absolute energy; the latter is broken by joint jitter.
        # This is continuous (max reducible to ReLU comparators), not argmax.
        return clip(1+8*(corr-corr.amax(-1,True))),a.unflatten(-1,(4,self.seg))

    def forward(self,x,valid,rows,cols,rope):
        from lfc.model import rotate
        p,pos=self.transport(x);seqs,seq,counts=rows.unique_consecutive(return_inverse=True,return_counts=True)
        p=p[seqs];pos=pos[seqs];bus,common=self.wire(p,pos);kvs=self.kv(bus);H=self.H;D=self.D
        k,v=kvs.reshape(*p.shape[:2],2,H,16).unbind(2);co,si=rope;k=rotate(k,co,si)
        q=self.q(x[rows,cols]).unflatten(-1,(H,16));q=rotate(q,co[cols],si[cols]);local=torch.arange(len(rows),device=x.device)-(counts.cumsum(0)-counts)[seq]
        pack=q.new_zeros(len(seqs),int(counts.max()),H,16);pack[seq,local]=q
        att=F.scaled_dot_product_attention(pack.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=valid[seqs,None,None,:],is_causal=False)
        y=self.out(att.transpose(1,2)[seq,local].flatten(-2))
        if self.v3:y=self.guard_bus(y)
        qpos=pos[seq,cols];kind=qpos.sum(-1)
        # Real pre-FF bus. Own output segment address is written beside head
        # payload before entering feedforward(), so act8/mid noise hits BOTH.
        # Explicit (free at these queries) dummy lanes never store hidden state.
        own=p[seq,cols,1:2] if self.skill=='tables' else p[seq,cols,:0]
        if self.v3:own=bit(own)
        geom=torch.cat((kind,self.nibble_position(qpos),own),-1)
        return self.feedforward(torch.cat((y,geom),-1))

    def nibble_position(self,pos):
        z=pos.sum(-2);i=self.ordinals
        return torch.cat([z@F.one_hot((i>>k)&15,16).to(z.dtype) for k in (0,4)],-1)

    def wire(self,p,pos):
        from lfc import vocab as V
        if self.skill=='isa':return self.isa_wire(p,pos)
        mass=p
        if self.v3:p=bit(p)
        P=pos[:,:,1];fixed=P.sum(-1);bos=P[...,0];sd=self.plan['groups'][0][1];g=self.group_off
        if self.skill=='copy':
            ids=list(V.LETTERS);dat=p[...,ids]; nb=4
        else:
            ids=[*V.S5,*V.Z60,*V.DIGITS];dat=p[...,ids];nb=8
        # Natural ordinal 1..n; all-zero is a *real empty field* not digit 0.
        bits=self.bit_encode(dat,nb,offset=1);sel=P[...,g[:,None]+torch.arange(sd,device=p.device)]*dat.sum(-1)[...,None,None]
        key=sel.sum(-1);value=(sel[...,None]*bits[...,None,None,:]).flatten(-2);value=F.pad(value,(0,16-value.shape[-1]))
        # GET/EQ can never be an ordinary value even if they occupy a group.
        # Aux address sources respect immutable positions, not mutable tokens.
        if self.skill=='copy':
            mode=P[...,1];count=fixed*p[...,V.EQ]
            extra=[(mode,p[..., [V.COPY,V.REVERSE]]),(count,self.bit_encode(P,8,offset=-2))]
        else:
            get=fixed*p[...,V.GET]
            # GET supplies the suffix address. The last three fields may be
            # beyond the 160 grouped slots; read them without wrapping.
            pending=pos[:,:,3].sum(-1)*p[...,V.MASK]
            extra=[(get,self.bit_encode(P,8)),(P[...,161],bits),(P[...,162],bits),(P[...,163],bits),(pending,pending[...,None])]
            if self.v3:
                words=self.table_packet(mass)
                extra.extend((pos[:,:,3,i],words) for i in range(2))
        return self.pack(key,value,extra,bos),None

    def pack(self,key,value,extra,bos):
        ks=[key];vs=[value]
        for k,v in extra:ks.append(k[...,None]);vs.append(F.pad((k[...,None]*v).unsqueeze(-2),(0,16-v.shape[-1])))
        ks=torch.cat(ks,-1);vs=torch.cat(vs,-2)
        if ks.shape[-1]!=self.H:raise ValueError((ks.shape,self.H))
        # Unused group: BOS wins. Present group: scores 32 vs 16 nats,
        # never an arbitrary first valid key from a tied empty group.
        ks=2*ks+bos[...,None]
        return torch.cat((ks[...,None],vs),-1)

    @staticmethod
    def bit_encode(x,n,offset=0):
        i=torch.arange(x.shape[-1],device=x.device)+offset
        return x@((i[:,None]>>torch.arange(n,device=x.device))&1).to(x.dtype)

    @staticmethod
    def symbol(bits, n, offset=0):
        i=torch.arange(n,device=bits.device)+offset;b=((i[:,None]>>torch.arange(bits.shape[-1],device=i.device))&1).to(bits.dtype)
        # Hamming mismatch on already snapped bits. Midpoint guard is
        # relative to *one bit of code distance*, not to the dictionary size.
        return bit(1-(bits.sum(-1,True)+b.sum(-1)-2*(bits@b.T)))

    def unpack(self,y):
        b=y[...,:self.D].unflatten(-1,(self.H,16));geo=y[...,self.D:];k=bit(geo[:,:4]);nib=bit(geo[:,4:36]).view(-1,2,16)
        i=self.ordinals;ix=(nib[:,0,i&15]*nib[:,1,(i>>4)&15]);return b,k,ix,geo[:,36:]

    def feedforward(self,y):
        from lfc import vocab as V,status_wire
        b,k,j,own=self.unpack(y)
        vote=lambda a:clip(8*a-.5)
        if self.skill=='isa':return self.isa_ff(b,k,j,own)
        n=self.plan['groups'][0][1];nb=self.plan['bits'];wheel=b[:,:self.ng,:n*nb].reshape(-1,self.ng*n,nb)
        wheel,aux=(bit(wheel),bit(b[:,self.ng:])) if self.v3 else (vote(n*wheel),vote(b[:,self.ng:]))
        if self.skill=='copy':
            mode=aux[:,0,:2];length=self.symbol(aux[:,1,:8],81);a=torch.arange(81,device=y.device)
            # Correlate source address with j (or with n-1-j), source role
            # fixed by the letter-only key. Out of range gives EMPTY.
            ix=j[:,:81];rev=F.pad(length,(0,81)).unfold(1,81,1)[:,1:82,:]
            sel=ix*mode[:,0:1]+(rev@ix[...,None]).squeeze(-1)*mode[:,1:2]
            digit=self.symbol((sel[:,None,:]@wheel).squeeze(1),11);payload=self.scatter(digit[:,1:],V.LETTERS)+self.scatter(digit[:,:1],[V.EMPTY])
            live=bit(mode.sum(1));return self.emit(payload,k,live,live)
        sids=[*V.S5,*V.Z60,*V.DIGITS];get=self.symbol(aux[:,0,:8],166)
        # Columns 1..160 in the main bank plus the exact three trailing
        # columns. Restore the query at GET+1/+2, never borrow a sample
        # answer. Compare bits within the *same* record, not token counts.
        fields=torch.cat((wheel,aux[:,1:4,:8]),1);getpos=get[:,1:];spec=F.pad(fields,(0,0,0,4))
        qa=(getpos[:,None,:]@spec[:,1:166]).squeeze(1);qb=(getpos[:,None,:]@spec[:,2:167]).squeeze(1)
        target_a,target_b=qa,qb
        retry=qa.new_zeros(len(qa));bad_pair=retry
        if self.v3:
            qa,qb,retry,bad_pair=self.read_issue(qa,qb,aux[:,5:7],j,len(sids))
        outputs=[];acts=[]
        for stride,other in ((3,False),(4,True)):
            col=1+stride*torch.arange(40,device=y.device);rec=fields[:,col-1];rb=fields[:,col];eq=bit(1-(rec-qa[:,None]).abs().sum(-1))*bit(1-(rb-qb[:,None]).abs().sum(-1))
            # Both queries have the schema's actual alphabet. Fixed GET
            # extent rejects the query itself should it resemble a record.
            gate=get.cumsum(-1)[:,col];match=eq*(1-gate)
            va=fields[:,col+1];vb=fields[:,col+2] if other else va
            out=(match[...,None]*va).sum(1)*(1-j[:,1:2])+(match[...,None]*vb).sum(1)*j[:,1:2]
            outputs.append(out);alphabet=self.symbol(qa,len(sids),1);acts.append(alphabet[:,(-10 if other else 0):].sum(1) if other else alphabet[:,:-10].sum(1))
        f=put(acts[0],outputs[0])+put(acts[1],outputs[1]);payload=self.scatter(self.symbol(f,len(sids),1),sids)
        # On MASK issue the *ordered, tagged* A/B symbols with equal write.
        # Other payloads (including a forged rho) commit from immutable data;
        # the historical intermediate rho is no longer needed for addressing.
        qa=self.symbol(target_a,len(sids),1);qb=self.symbol(target_b,len(sids),1)
        left=qa[:,:120]+F.pad(qa[:,120:180],(0,60));right=qb[:,:120]+F.pad(qb[:,120:180],(0,60))
        pair=self.scatter(left,V.THOUGHT[:120])+self.scatter(right,V.S5)+self.scatter(qa[:,180:],V.THOUGHT[120:130])+self.scatter(qb[:,180:],V.THOUGHT[130:140])
        live=bit(acts[0]+acts[1])
        if not self.v3:  # Historical analog pending ramp; don't insert an extra bit on v2.
            return self.emit(mux(bit(own[:,0]),pair,payload),k,live,1-aux[:,4,0])
        issued=bit(own[:,0]+retry);return self.emit(mux(issued,pair,payload),k,live,1-bit(aux[:,4,0]+bad_pair))

    def entry_codes(self,x):
        n=self.te+52;u=x[...,:n*self.reps].unflatten(-1,(self.reps,n)).mean(-2)
        raw=u[...,:self.te]
        if self.peak:
            # The lower-nonzero-p99 act8 grid can CLIP the pilot itself on
            # a dense off-tail. Capture actual within-field spacing in the
            # same row. Singleton, equal pair, 8:1[:1] have different roles.
            mass=raw/raw.amax(-1,True).clamp_min(1/16)
        else:mass=raw/u[...,self.te:self.te+1].clamp_min(.125)
        nib=u[...,self.te+1:].unflatten(-1,(3,17));return mass,nib[...,:16]/nib[...,16:].clamp_min(.125)

    def bus_codes(self,y):
        a=y.unflatten(-1,(self.H,16));n=self.plan['groups'][0][1]
        return torch.cat((n*a[:,:self.ng],a[:,self.ng:]),1)

    def guard_bus(self,y):return clip(16*(self.bus_codes(y)-.125)+.5).flatten(-2)

    def isa_packet(self,p):
        # Public scalar >=.75; equal-page IR <=.5; secondary >=1/16
        # on the nominal 8:1[:1] alphabet. Read each coordinate itself.
        if self.peak:
            strong=clip(16*(p-5/8)+.5);main=strong*box(strong.sum(-1,True)-1,.125)
            return main,clip(32*(p-1/16)+.5)
        return clip(16*(p-5/8)+.5),clip(64*(p-1/32)+.5)

    def table_packet(self,p):
        from lfc import vocab as V
        member=clip(8*(p-.25)+.5);mixed=1-clip(8*(p.amax(-1,True)-5/8)+.5)
        if self.peak:
            # Explicit two-member read. 1 present member -> a scalar;
            # more -> validate BOTH tag fields; no rank/assumed half-mass.
            member=bit(p);mixed=threshold(member.sum(-1,True),1.5)
        def field(m):
            bits=self.bit_encode(m,8,1)
            # 255 = invalid non-scalar. 0 = ordinary scalar (fresh projection).
            return mixed*mux(box(m.sum(-1)-1,.125),bits,torch.ones_like(bits))
        left=torch.cat((member[...,V.THOUGHT[:120]],member[...,V.THOUGHT[120:130]]),-1)
        right=torch.cat((member[...,V.S5],member[...,V.THOUGHT[130:140]]),-1)
        return torch.cat((field(left),field(right)),-1)

    def read_issue(self,qa,qb,both,j,ns):
        # The tag alphabet stores an ordinal. The immutable query supplies
        # its schema (S5, Z60 or decimal), not the missing member's bits.
        def decode(fields,want):
            num=self.number(want);is_z=threshold(num,120.5)*(1-threshold(num,180.5));is_d=threshold(num,180.5)
            return self.number(fields)+(120*is_z+60*is_d)[:,None]
        left,right=both.chunk(2,-1);pa,pb=decode(left,qa),decode(right,qb)
        mixed=bit(both.amax(-1));valid=box(pa-self.number(qa)[:,None],.125)*box(pb-self.number(qb)[:,None],.125)*mixed
        bad=mixed*(1-valid);at=j[:,:2];use=(at*valid).sum(1)
        def code(x):
            one=box((at*x).sum(1)[:,None]-self.ordinals[:ns]-1,.125)
            return self.bit_encode(one,8,1)
        return mux(use,code(pa),qa),mux(use,code(pb),qb),(at*bad).sum(1),bad.amax(1)

    def install_v3_ends(self,e):
        e.embed=Electrodes(self.V,self.D,self.chart_ids,False)
        e.readout=Electrodes(self.V,self.D,self.chart_ids,True)
        e.pos=NibblePosition(self.te,self.D,self.seg);e.norm=VoltageNorm(self.te,self.D)

    def install_mass_ends(self,e):
        if self.v3:
            self.install_v3_ends(e);return
        e.embed=MassAxes(self.V,self.D,reading=False);e.readout=MassAxes(self.V,self.D,reading=True);e.norm=MassNorm();e.pos=PositionChips(self.V,self.D,self.seg)

    def isa_wire(self,p,pos):
        from lfc import vocab as V
        # Presence low / high are .01953 / .02734, in probability units.
        # Independent restored flags. In particular BOTH .01709 and .01733
        # are ABSENT, below the same guard. A bad shadow is never re-minted.
        main=clip(8*(p-.625))
        if self.v3:
            main,occ=self.isa_packet(p)
        elif self.dyadic:
            # Measure in units of the observed *secondary* code, not units of
            # an analog threshold drifting independently from the coda. On
            # a single symbol the lower bound keeps 1% blur below the rail.
            # For two equal IR pages main=0, spacing=1/2. For a terminal F
            # the SAME spacing must admit two distinct limbs. Never insert a
            # missing limb. The contrast is graded and no symbol ID is used.
            spacing=(p*(1-main)).amax(-1,True).clamp_min(1/32)
            occ=clip(.5+8*self.contrast*(p/spacing-7/16))
        else:occ=clip((p-self.cut)/self.softwidth)
        sp=pos[:,:,2];fix=pos[:,:,1];ans=pos[:,:,3].sum(-1);bos=fix[...,0]
        count=occ.sum(-1);one=box(count-1,.125)*box(main.sum(-1)-1,.125);two=box(count-2,.125);three=box(count-3,.125)
        dat=two*(main[...,self.scalars]*occ[...,self.shadows]).sum(-1);scalarbits=self.bit_encode(main,9)
        local=torch.cat((scalarbits,torch.stack((dat,one,one*main[...,V.MASK]),-1)),-1)
        if self.v3:
            # Independently decoded public scalar and physical slot-presence electrodes.
            # Presence of a scratch address is never inferred from its value.
            local=torch.cat((local,main[...,self.scalars].sum(-1,True),torch.ones_like(dat[...,None])),-1)
        token=torch.cat((main[...,V.DIGITS],main[...,V.LETTERS],main[...,V.GET:V.GET+1],main[...,V.EQ:V.EQ+1]),-1)
        code=self.bit_encode(token,5,1);cols=fix[...,self.group_off[:,None]+torch.arange(3,device=p.device)];key=cols.sum(-1);v=F.pad((cols[...,None]*code[...,None,None,:]).flatten(-2),(0,1))
        edge=occ[...,self.orbit]*occ[...,self.rot]*two[...,None];ircode=self.bit_encode(edge[...,:64],6)
        ir=torch.cat((ircode,edge[...,:64].sum(-1,True),edge[...,64:66],(edge[...,66]*main[...,(self.hl+155)%465])[...,None],(edge[...,66]*main[...,self.hl])[...,None]),-1)
        hi=occ[...,self.high];lo=occ[...,self.low];ff=main[...,self.fl];formed=three*hi.sum(-1)*lo.sum(-1)*ff.sum(-1)
        limbs=torch.cat((self.bit_encode(hi,5),self.bit_encode(lo,4),ff,formed[...,None]),-1)
        # Geometry precedence: surplus geometry wins over the small prefix;
        # neither arbitrary addresses nor a prompt supplied from Python.
        sel8=sp[...,8];sel22=sp[...,22];geom=sel8+2*sp[...,9:22].sum(-1)+3*sel22+4*(sp[...,23:].sum(-1)+pos[:,:,3,1:].sum(-1));geo=torch.stack((sel8,sel22),-1)
        extra=[(sp[...,i],local) for i in range(23)]+[(ans,local),(sp[...,7],ir),(sp[...,21],ir),(sel8,limbs),(sel22,limbs),(geom,geo/torch.stack((torch.ones_like(sel8),3*torch.ones_like(sel8)),-1)),(fix.sum(-1)*main[...,V.EQ],self.bit_encode(fix,8))]
        if self.v3:
            # No 1/3 voltage or 3:2:1 soft competition for layout. Read slots
            # 8, 9 and 22 independently; this head detects surplus geometry.
            extra[-2]=(sp[...,23:].sum(-1)+pos[:,:,3,1:].sum(-1),torch.ones_like(geo[...,:1]))
            if self.rooted:
                # A separate, charged serial sub-bank compares the PUBLIC
                # claim to the prompt-rooted fold. No predicted digit (or
                # even an instruction address) crosses this interface.
                looks,ok=self.public_comparison(main,self.number(code),pos)
                cert=torch.stack((looks,ok),-1)[:,None,:].expand(-1,bos.shape[1],-1)
                extra.append((bos,cert))
        return self.pack(key,v,extra,bos),None

    @staticmethod
    def number(bits):
        # Radix place value by repeated doubling ADDs. This is arithmetic on
        # already-restored bits, not a 512x gain on an uncertain address.
        return sum(z*(1<<i) for i,z in enumerate(bits.unbind(-1)))

    def isa_ff(self,b,k,j,own):
        from lfc import status_wire,vocab as V
        ng=self.ng;u=(bit(b[:,:ng,:15]) if self.v3 else clip(8*(3*b[:,:ng,:15])-.5)).view(-1,3*ng,5);fields=self.number(u);a=bit(b[:,ng:]) if self.v3 else clip(8*b[:,ng:]-.5);vals=self.number(a[:,:24,:9]);dataok=a[:,:24,9];single=a[:,:24,10];blank=a[:,:24,11];N=len(b)
        small,big=a[:,28,:2].unbind(1)
        if self.v3:
            legal=1-a[:,28,0];small=legal*a[:,8,13]*(1-a[:,9,13]);big=legal*a[:,22,13]
        ctl=lambda lo,hi:lo*small+hi*big
        eqcol=self.number(a[:,29,:8]);idx=self.getcols+1
        def at(off):return (box(eqcol[:,None]-off-idx,.125)*fields).sum(-1)
        # reg/mem and ROM data in natural digit units; no label reads. The
        # same ROM record is used by all payload rows on this transition.
        init=torch.stack([at(8-i)-1 for i in range(6)],1);im=torch.stack([at(19-i)-1 for i in range(10)],1);query=at(1)-1;qi=box(query[:,None]-torch.arange(6,device=b.device),.125)
        active=(small+big)*box((box(fields-21,.125)).sum(-1)-3,.125)*box(qi.sum(1)-1,.125)
        boot=(blank[:,:9].prod(1)*small+blank[:,:23].prod(1)*big)*blank[:,23]*active
        regs=vals[:,:6]-self.d0;ram=vals[:,6:16]-self.d0;mem=mux(big,ram,im);stack=vals[:,[16,18]];empty=box(stack-self.empty,.125);flags=1-empty
        pcword=ctl(vals[:,6],vals[:,20])-self.i0;page=threshold(pcword,63.5);pc=pcword-64*page
        ir=mux(big,a[:,25],a[:,24]);lim=mux(big,a[:,27],a[:,26]);ans=vals[:,23];cword=ctl(vals[:,8],vals[:,22]);fly,pre0,pre1,arm,held=ir[:,6:11].unbind(1);stage=pre0+pre1;term=arm+held
        if self.rooted:
            looks,attested=a[:,30,:2].unbind(1);fly,pre0,pre1,arm=[(1-looks)*u for u in (fly,pre0,pre1,arm)]
            held=looks;stage=pre0+pre1;term=arm+held
        checkpc=box(pc[:,None]-torch.arange(64,device=b.device),.125);qp=self.number(ir[:,:6]);q=checkpc@self.fetch.to(b.dtype)
        src=(checkpc[:,None]@fields[:,:192].view(-1,64,3)).squeeze(1);op=box(src[:,:1]-self.opids,.125);av,bv=src[:,1]-1,src[:,2]-1
        selA=box(av[:,None]-torch.arange(6,device=b.device),.125);selB=box(bv[:,None]-torch.arange(6,device=b.device),.125);get=lambda s,x:(s*x).sum(1)
        oldA=get(selA,regs);oldB=get(selB,regs);read=box(oldB[:,None]-torch.arange(10,device=b.device),.125);store=box(oldA[:,None]-torch.arange(10,device=b.device),.125)
        load,mov,ldi,add,cmp,jump,jz,halt,sti,call,ret=op.unbind(1);wrap=threshold(oldA+oldB,9.5);dst=load*bv+mov*oldB+ldi*get(read,mem)+add*(oldA+oldB-10*wrap)
        nr=regs+put(dst-(load+mov+ldi+add)*oldA,selA);nm=mem+put(sti,store*(oldB[:,None]-mem));nf=page*(1-add-cmp)+add*wrap+cmp*box(oldA-oldB,.125)
        writepc=10*av+bv;taken=jump+jz*page+call;top=stack[:,0]*empty[:,1]+stack[:,1]*flags[:,1]-self.i0
        npc=(1-taken-ret-halt)*(pc+1)+taken*writepc+ret*top+halt*pc
        push=torch.stack((empty[:,0],flags[:,0]*empty[:,1]),1);pop=torch.stack((flags[:,0]*empty[:,1],flags[:,1]),1)
        nstack=stack+put(call,push*((self.i0+pc+1)[:,None]-stack))+put(ret,pop*(self.empty-stack))
        good=lambda z,lo,hi:threshold(z,lo-.5)*threshold(-z,-hi-.5)
        if self.v3:
            dataok=mux(held,a[:,:24,12],dataok)
        valid_data=(dataok[:,:6]*good(regs,0,9)).prod(1)*ctl(dataok[:,6],dataok[:,20])*good(pc,0,63)*single[:,23]
        memok=(dataok[:,6:16]*good(ram,0,9)).prod(1);stackok=((empty+good(stack,self.i0,self.i0+63))*dataok[:,[16,18]]).prod(1)*(box(vals[:,[17,19]]-self.empty,.125)*dataok[:,[17,19]]).prod(1)*(1-empty[:,0]*flags[:,1]);valid_data*=small+big*memok*stackok
        inrun=fly*box(qp-pc,.125)*box(ans+q-465,.125);qreg=get(qi,regs);end=(stage+term)*box(ans-(self.d0+qreg),.125)*(1-page)
        fbit=pre1+term*lim[:,10]
        if self.rooted:fbit=(1-looks)*fbit+looks*box(cword-self.fl[1],.125)
        off=(self.base1-self.base2)%466
        def liftval(r,m,st,ip,pg,terminal,flagval,outval):
            return off*small+r.sum(1)+ip+64*pg+big*(m.sum(1)+(st-self.empty).sum(1))+terminal*(self.hl+self.f0+self.d0-465+flagval+outval)
        prior=liftval(regs,mem,stack,pc,page,end,fbit,qreg);raw=self.code_residue(prior);limb=self.number(lim[:,:5])*16+self.number(lim[:,5:9]);isC=(raw*box(cword[:,None]-self.tokids,.125)).sum(-1)
        valid=active*valid_data*(inrun+end)*((fly+stage)*ctl(single[:,8],single[:,22])*isC+term*lim[:,11]*box(limb-prior,.125));valid=bit(valid)
        if self.rooted:
            # Even a coherent but foreign ARM must agree with the rooted
            # public comparison. At public HL the entire decision factors
            # through the snapped public primaries; no private limb needed.
            valid=(1-looks)*valid*(1-arm+arm*attested)+looks*attested*active
        # Only a VERIFIED predecessor may pay for the next checksum. Signed
        # change of register/RAM/stack/PC/terminal representation; PRE and
        # ARM recheck the same frozen sum. On a veto all writes become MASK.
        go=valid*fly;nr=regs+put(go,nr-regs);nm=mem+put(go,nm-mem);nstack=stack+put(go,nstack-stack);npc=pc+go*(npc-pc);npg=go*(1-halt)*nf;to_pre=go*halt;to_term=valid*(stage+term);stop=to_pre+to_term
        nf=to_pre*page+to_term*fbit;nr=mux(boot,init,nr);nm=mux(boot,im,nm);nstack=mux(boot,torch.full_like(stack,self.empty),nstack);npc=(1-boot)*npc
        nextq=get(qi,nr);after=liftval(nr,nm,nstack,npc,npg,stop,nf,nextq);oldlift=(box(cword[:,None]-self.tokids,.125)@self.lift.to(b.dtype))*(fly+stage)+term*limb
        effective=boot*after+valid*(oldlift+(after-prior))
        if self.rooted:effective=(1-looks)*effective+looks*valid*after
        crc=self.code_residue(effective)
        js=j;pcrow=small*js[:,6]+big*js[:,20];irrow=small*js[:,7]+big*js[:,21];frow=small*js[:,8]+big*js[:,22]
        # Gates are binary object selectors, not a sum of huge write logits.
        scalar=js[:,:6].sum(1)+big*js[:,6:20].sum(1)+pcrow
        data=(js[:,:6]*(nr+self.d0)).sum(1)+big*((js[:,6:16]*(nm+self.d0)).sum(1)+(js[:,[16,18]]*nstack).sum(1)+js[:,[17,19]].sum(1)*self.empty)+pcrow*(self.i0+npc+64*npg)
        token=lambda n:box(n[:,None]-self.tokids,.125)
        pmain=put(k[:,2]*scalar,token(data));support=pmain+self.scatter(pmain[:,self.scalars],self.shadows)
        nextfetch=box(npc[:,None]-torch.arange(64,device=b.device),.125)@self.fetch.to(b.dtype);irr=(1-stop)*nextfetch+to_pre*(self.pre[0]+nf)+to_term*self.hl
        # All three packet states have the SAME oriented IR edge. ARM spends
        # one extra tick on the alternate page; only the following permission
        # shows public HL above its companion on a valid frozen file.
        IR=k[:,2]*irrow;edge0=token(irr);edge1=token(irr+155)+token(irr-310);isarm=valid*stage
        support+=put(IR,edge0+edge1);pmain+=put(IR,mux(isarm,edge1,mux(to_term,edge0,edge0+edge1)))
        AN=k[:,3];aw=token((1-stop)*(465-nextfetch)+stop*(self.d0+nextq));support+=put(AN,aw);pmain+=put(AN,aw)
        FL=k[:,2]*frow;fpub=token(self.f0+nf);prim=mux(to_term,fpub,crc);pmain+=put(FL,prim);support+=put(FL,prim)
        high=crc@F.one_hot(self.lift//16,30).to(b.dtype);low=crc@F.one_hot(self.lift%16,16).to(b.dtype);support+=put(FL*to_term,self.scatter(high,self.high)+self.scatter(low,self.low))
        keep=bit(valid+boot);mask=token(torch.full_like(keep,V.MASK));pmain=mux(keep,pmain,mask);support=mux(keep,support,mask)
        ready=bit(valid*term);mon=token(V.EMPTY+(status_wire.DONE-V.EMPTY)*ready);pmain=mux(k[:,0],mon,pmain);support=mux(k[:,0],mon,support)
        volts=self.mlp(torch.cat((bit(support),bit(pmain)),-1));return self.mass_expand(volts)

    def public_comparison(self,main,code,pos):
        """Independent prompt-only read; immutable 64x3 ROM. Public antecedents
        on actual electrodes. No external lengths, scratch simulator, trace or
        terminal targets. Exactly TWO BOOLS exported to the next head.
        """
        from lfc import vocab as V
        fix,sp,ans=pos[:,:,1],pos[:,:,2],pos[:,:,3];cols=self.getcols+1
        fields=(fix[:,:,1:214].transpose(1,2)@code[...,None]).squeeze(-1)
        eq=(fix*self.ordinals).sum(-1)*main[...,V.EQ];index=eq.sum(1,True)
        def at(off):return ((box(index-off-cols,.125)*fields).sum(1)-1)
        start=torch.stack([at(8-i) for i in range(6)]+[at(19-i) for i in range(10)],-1)
        state=self.root(torch.cat((fields[:,:192],start),1));r=state[:,:6];m=state[:,6:16];s=state[:,16:18];pc,flag,halt=state[:,18:21].unbind(1)
        pid=main@(self.tokids+1).to(main.dtype);claimed=(sp[:,:,:23].transpose(1,2)@pid[...,None]).squeeze(-1)
        same=lambda x,y:box(x-y,.125)
        big=bit(sp[...,22].sum(1));small=bit(sp[...,8].sum(1))*(1-bit(sp[...,9].sum(1)));choose=lambda a,b:small*a+big*b
        ok=same(claimed[:,:6],1+self.d0+r).prod(-1)*same(choose(claimed[:,6],claimed[:,20]),1+self.i0+pc)*same(choose(claimed[:,8],claimed[:,22]),1+self.f0+flag)
        st=1+self.i0+s;st=st+(self.empty+1-st)*same(s,-1)
        mem=same(claimed[:,6:16],1+self.d0+m).prod(1)*same(claimed[:,[16,18]],st).prod(1)*same(claimed[:,[17,19]],1+self.empty).prod(1)
        q=at(1);qi=same(q[:,None],self.ordinals[:6]);ansval=1+self.d0+(qi*r).sum(1)
        ok*=choose(1.,mem)*same((pid*ans[...,0]).sum(1),ansval)*same(qi.sum(1),1)*halt
        return same(choose(claimed[:,7],claimed[:,21]),1+self.hl),bit(ok)

    def code_residue(self,z):
        # In-role lifts are within one common window. Check both endpoints
        # rather than wrap or clamp an impossible large syndrome into a hit.
        return box(z[:,None]-self.lift,.125)

    def mass_expand(self,w):
        if self.v3:
            # One actually emitted full-scale reference per replica, not an
            # inverse of its weights. Off-symbol electrodes share this scale.
            wire=F.pad(torch.cat((w,w.amin(-1,True)),-1),(0,51))
            return F.pad(wire.repeat(1,self.reps),(0,self.D-self.reps*wire.size(-1)))
        return F.pad(F.pad(w,(0,48)).repeat(1,self.reps),(0,self.D-self.reps*(self.V+48)))

    def scatter(self,x,ids):
        # Fixed permutations and one-to-one scatters, never indexes read from
        # contents. Where a role needs a lookup its circuit writes all rows.
        y=x.new_zeros(*x.shape[:-1],self.V);y[...,ids]=x;return y

    def emit(self,p,k,active,ready):
        from lfc import vocab as V,status_wire
        # Same single-reporter post-tick monitor truth table as monitor.py.
        # Only this function writes STATUS. No incoming STATUS operand.
        r=bit(active)*bit(ready);mon=self.scatter(torch.stack((1-r,r),1),[V.EMPTY,status_wire.DONE]);p=mux(k[:,0],mon,p)
        u=p[:,self.outids];w=self.mlp(u);return self.expand(w)

    def expand(self,w):
        if self.v3:return self.mass_expand(w)
        # Replicate a dense bipolar symbol word to protect the *actual* U.
        n=w.shape[-1];return F.pad(w.repeat(1,self.D//n),(0,self.D%n))


class PublicFold(nn.Module):
    """Independent terminal *comparator* front end, not a second publisher.

    At an all-hard public file there may be NO checksum/shadow bits to read.
    Re-minting a checksum from the file is circular. Pay for a prompt-rooted
    parallel verifier instead. 640 identical fixed ReLU/mux sublayers (the
    public proof ABI allows at most 10*64 instructions). Every stage evaluates
    all 64 ROM addresses, all six registers, ten RAM and two stack selectors,
    unconditionally. No instruction decode to an integer, table gather at a
    computed address, branch, early exit, trace cache, or simulator callback.
    Temporary 20-wire machine state; no extra recurrent register. HALT is an
    ordinary absorbing operand. The last-stage wires are compared INSIDE the
    verifier; only a permission bit leaves it, never a new register or an
    answer. Repeated work on every tick, including with a valid receipt, is
    charged. The regular bank still has to execute to produce the answer.
    The optional CPU lowering emits this SAME arithmetic graph; the model is
    fully defined/loadable in torch without a compiler or external library.
    """
    DEPTH=640
    def __init__(self):
        super().__init__();self.contrast=nn.Parameter(torch.ones(1))
        self.register_buffer('opcodes',torch.tensor([11+i for i in range(8)]+[1,2,3]))

    @staticmethod
    def total(x,cat):
        # Explicit tree/association, shared by eager and fused lowerings.
        while x.shape[-1]>1:
            h=x.shape[-1]//2;u=x[...,0:2*h:2]+x[...,1:2*h:2]
            x=cat((u,x[...,-1:]),-1) if x.shape[-1]%2 else u
        return x

    @classmethod
    def step(cls,rom,state,g,axes,cat):
        a64,a6,a10,tags=axes;r,m,s0,s1,pc,flag=state
        eq=lambda z:(.5+(8*g)*(.5-z.abs())).clamp(0,1)
        plus=lambda z:(.5+(8*g)*z).clamp(0,1)
        dot=lambda a,b:cls.total(a*b,cat)
        addr=eq(pc-a64);op=eq(dot(addr,rom[0])-tags);av=dot(addr,rom[1])-1;bv=dot(addr,rom[2])-1
        load,mov,ldi,add,cmp,jump,jz,halt,store,call,ret=(op[...,i:i+1] for i in range(11))
        a=eq(av-a6);b=eq(bv-a6);ra=dot(r,a);rb=dot(r,b);carry=plus(ra+rb-9.5)
        dst=load*bv+mov*rb+ldi*dot(m,eq(rb-a10))+add*(ra+rb-10*carry)
        nr=r+a*(dst-(load+mov+ldi+add)*ra);nm=m+store*eq(ra-a10)*(rb-m)
        nf=flag*(1-add-cmp)+add*carry+cmp*eq(ra-rb)
        e0=eq(s0+1);e1=eq(s1+1);take=jump+jz*flag+call
        npc=(1-take-ret-halt)*(pc+1)+take*(10*av+bv)+ret*(s0*e1+s1*(1-e1))+halt*pc
        n0=s0+call*e0*(pc+1-s0)+ret*(1-e0)*e1*(-1-s0)
        n1=s1+call*(1-e0)*e1*(pc+1-s1)+ret*(1-e1)*(-1-s1)
        return (nr,nm,n0,n1,npc,nf),halt

    def eager(self,x,depth=None):
        axes=[torch.arange(k,device=x.device,dtype=x.dtype) for k in (64,6,10)]+[self.opcodes.to(x.dtype)]
        rom=[x[:,i:192:3] for i in range(3)];zero=x[:,:1]*0
        state=x[:,192:198],x[:,198:208],zero-1,zero-1,zero,zero
        for _ in range(self.DEPTH if depth is None else depth):state,halt=self.step(rom,state,self.contrast,axes,torch.cat)
        return torch.cat((*state,halt),1)

    def forward(self,x):
        if x.device.type=='cpu' and x.dtype==torch.float32 and not torch.is_grad_enabled() and hasattr(torch.ops.lfc1b_reader3,'public_fold_v1'):
            return torch.ops.lfc1b_reader3.public_fold_v1(x,self.contrast)
        return self.eager(x)


class Electrodes(nn.Module):
    """Structurally sparse E/U; no perturbed dense zero is discarded. E has
    a co-propagating unit electrode; U is a constant-norm classifier on the
    SAME r observations. U's learnable orientation, not a second arbitrary
    softmax temperature, mixes the physical taps. With replica gains g the
    effective scale is cos(g,1), not its reciprocal. Not a post-hoc inverse
    of the projected bank. Each symbol uses the actual activation at U.
    """
    def __init__(self,V,D,ids,reading):
        super().__init__();self.D=D;self.K=len(ids)+int(len(ids)!=V);self.r=D//(self.K+52);self.reading=reading
        index=torch.full((V,),self.K-1,dtype=torch.long);index[ids]=torch.arange(len(ids));self.register_buffer('index',index)
        self.gain=nn.Parameter(torch.ones(self.r,1))

    @property
    def weight(self):
        code=F.one_hot(self.index,self.K).to(self.gain.dtype)
        pilot=code.new_full((len(code),1),0. if self.reading else 1.)
        g=(8*math.log(8)/math.sqrt(self.r))*F.normalize(self.gain,dim=0) if self.reading else self.gain
        w=F.pad(torch.cat((code,pilot),-1),(0,51))[:,None]*g
        return F.pad(w.flatten(1),(0,self.D-self.r*(self.K+52)))

    def forward(self,i):return F.embedding(i,self.weight)


class NibblePosition(nn.Module):
    """Three independent 1-of-16 electrodes, each accompanied by its actual
    positive row gain on conductor 16. The decoder sees these two signals,
    never calls position lookup a second time.
    """
    def __init__(self,K,D,seg):
        super().__init__();self.K=K;self.D=D;self.seg=seg;self.r=D//(K+52)
        ids=torch.arange(4*seg);self.register_buffer('nibbles',torch.stack([(ids>>k)&15 for k in (0,4,8)],-1))
        self.gain=nn.Parameter(torch.ones(4*seg,3,1))

    @property
    def weight(self):
        pos=F.pad(F.one_hot(self.nibbles,16).to(self.gain.dtype),(0,1),value=1.)*self.gain
        row=F.pad(pos.flatten(-2),(1+self.K,0));return F.pad(row.repeat(1,self.r),(0,self.D-self.r*row.size(-1)))

    def at(self,kind,*,lookup=F.embedding,status=False):
        from lfc.positions import segment_index
        role=kind.masked_fill(kind==4,0) if status else kind
        return lookup(role.long()*self.seg+segment_index(kind,self.seg-1),self.weight)*(kind!=0)[...,None]


class VoltageNorm(nn.Module):
    """Final actual late-seam decoder. Measure voltages in the accompanying
    FS unit on that replica, re-snap both comparisons, feed standard linear
    U and vocabulary log-softmax. Late noise is applied BEFORE both tests.
    """
    def __init__(self,K,D):super().__init__();self.K=K;self.D=D;self.r=D//(K+52)

    def levels(self,x):
        z=x[...,:self.r*(self.K+52)].unflatten(-1,(self.r,self.K+52))
        return -z[...,:self.K]/z[...,self.K:self.K+1].abs().clamp_min(.125)

    def forward(self,x):
        z=self.levels(x);value=-bit(8*z)/8-(7/8)*bit((z-1/8)*(8/7))
        return F.pad(F.pad(value,(0,52)).flatten(-2),(0,self.D-self.r*(self.K+52)))


class LevelWriter(nn.Module):
    """FP32 nominal 0, -1/8, -1. A membership bit and an occupancy bit,
    never the rank of the second logit. One shared physical voltage gain.
    """
    def __init__(self,K,outids,ids,isa):
        super().__init__();self.K=K;self.isa=isa;self.gain=nn.Parameter(torch.ones(1))
        self.register_buffer('columns',torch.searchsorted(ids,outids))

    @property
    def weight(self):
        e=F.one_hot(self.columns,self.K).T.to(self.gain.dtype)*self.gain
        return torch.cat((7/8*e,1/8*e),1) if self.isa else e

    def forward(self,x):
        v=clip(.25*x)
        if self.isa:
            a,g=v.chunk(2,-1);return self.gain*(-(1-a)-(a-g)/8)
        y=v.new_zeros(*v.shape[:-1],self.K);y[...,self.columns]=v;return self.gain*(y-1)


class MassAxes(nn.Module):
    """Ordinary E/U interface, but a sparse repeated diagonal parameterization.
    Grids project every physical gain. No mask applied to a perturbed dense
    matrix; cannot load or claim the capacity of an arbitrary dense E/U.
    """
    def __init__(self,V,D,reading):
        super().__init__();self.V=V;self.D=D;self.r=D//(V+48);self.gain=nn.Parameter(torch.ones(self.r,1));self.reading=reading

    @property
    def weight(self):
        eye=torch.eye(self.V,device=self.gain.device,dtype=self.gain.dtype);code=F.pad(eye,(0,48))[:,None]*self.gain
        return F.pad(code.flatten(1),(0,self.D-self.r*(self.V+48)))*(24/self.r if self.reading else 1.)

    def forward(self,i):return F.embedding(i,self.weight)


class PositionChips(nn.Module):
    def __init__(self,V,D,seg):
        super().__init__();self.V=V;self.D=D;self.seg=seg;self.r=D//(V+48);self.chips=nn.Parameter(torch.ones(4*seg,48))

    @property
    def weight(self):return F.pad(F.pad(self.chips,(self.V,0)).repeat(1,self.r),(0,self.D-self.r*(self.V+48)))

    def at(self,kind,*,lookup=F.embedding,status=False):
        from lfc.positions import segment_index
        role=kind.masked_fill(kind==4,0) if status else kind
        return lookup(role.long()*self.seg+segment_index(kind,self.seg-1),self.weight)*(kind!=0)[...,None]


class MassNorm(nn.Module):
    """Normalize common-mode gain; NO subtraction of a large shared intercept
    before comparing near-tied huge rows. Zero primary, negative minority,
    negative full-symbol voltage on outsiders. The latter are the RMS anchor.
    """
    def forward(self,x):return x/(x.square().sum(-1,True)/(466*(x.shape[-1]//514))).clamp_min(1e-8).sqrt()


class FloorWrite(nn.Module):
    """Two thresholded input bits choose one of three coarse voltages.
    Protect the selected level as well: otherwise jitter on a common family
    offset opens a nonmember. All words share this ONE scalar spacing.
    """
    def __init__(self,V):
        super().__init__();self.V=V;self.small=nn.Parameter(torch.full((16,),.1171875))

    @property
    def weight(self):
        u=torch.eye(self.V,dtype=self.small.dtype,device=self.small.device);s=self.small.mean();return torch.cat(((1-s)*u,s*u),1)

    def forward(self,x):
        a,g=clip(x*.25).chunk(2,-1);return -(1-a)-self.small.mean()*(a-g)


class DyadicWrite(nn.Module):
    """One *physical* voltage scale for the three codes. The ratio 15:128
    is representation geometry, not sixteen copies of a lone threshold.
    No seed-specific offsets. The bank never inspects projected weights to
    compensate a grid (RMS is the normal per-token operation on its output).
    """
    def __init__(self,V):
        super().__init__();self.V=V;self.gain=nn.Parameter(torch.ones(1))

    @property
    def weight(self):
        u=torch.eye(self.V,device=self.gain.device)*self.gain;return torch.cat((u*(113/128),u*(15/128)),1)

    def forward(self,x):
        a,g=clip(x*.25).chunk(2,-1);return self.gain*(-(1-a)-(15/128)*(a-g))


class BoundReaderBlock(ReaderBlock):
    """Outer input CRC checks and strips BEFORE packet decoding. Parent coda
    is INSIDE the seal publisher, including its non-LN normalization. This
    interface adds both serial reductions of seal/1, not a local free flag.
    """
    def __init__(self,c):
        super().__init__(c)
        from .isa_seal import SealRail
        if self.skill!='isa':raise ValueError('only the ISA bound adapter is graded')
        self.seal=SealRail(c);self.seal.coda=MassNorm()

    def forward(self,x,valid,rows,cols,rope):
        core,word,region=self.seal.entry(x)
        y=super().forward(core,valid,rows,cols,rope)
        return self.seal.exit(y,word[rows],region[rows,cols])


class SlotHinge(nn.Module):
    """Diagonal FC1 on code amplitudes. Signed pre-GELU z and ||W|| available
    to quant/2 without substituting a clean reference weight in the observer.
    """
    def __init__(self,N):
        super().__init__();self.gain=nn.Parameter(torch.ones(N));self.bias=nn.Parameter(-.125*torch.ones(N))

    @property
    def weight(self):return (32*self.gain).diag()

    def forward(self,x):return 32*(self.gain*x+self.bias)


@torch.no_grad()
def compile_readers(parent,skill):
    from lfc.model import LFC
    c=parent.config
    if not (isinstance(parent,LFC) and c.packet_rail and c.done_slot and c.width==16*c.heads and c.bank_size==1 and not c.tied and c.pos_max_index==256 and not getattr(c,'input_seal',False)):
        raise ValueError('requires an UNSEALED scored packet/1 parent; validate and strip seal/1 FIRST')
    # This is a new, scoped analytic wiring (not a lossless conversion of a
    # universal parent). Only the driver's pinned matching standalone is an
    # admitted source. ISA's first independent-floor draft remains loadable.
    # Explicit .v2 is the historical compile. Bare skill names select the
    # current compiler; the stored architecture string never changes meaning.
    legacy=skill.endswith('.v2');skill=skill.removesuffix('.v2').removesuffix('.v3')
    arch=('isa.dyadic' if skill=='isa' else skill) if legacy else ('isa.peak.public.v3' if skill=='isa' else 'tables.peak.v3' if skill=='tables' else skill+'.v3')
    if c.width!={'copy':768,'tables':1776,'isa':1616}[skill]:raise ValueError('wrong standalone parent or a merge; refusing destructive lowering')
    plan=layout(skill if legacy else arch);H=len(plan['groups'])+len(plan['aux']);D=16*H
    m=LFC(replace(c,reader_chart=arch,width=D,heads=H,wire_rail=False,port_skip=False,mask_skip=0,packet_rail=False)).eval().requires_grad_(False);b=m.blocks[0];b.install_ends(m.ends)
    m.temperature=parent.temperature;m.train_streams=list(parent.train_streams)
    return dict(net=m,width=D,heads=H,entry_repetitions=b.reps,core_gelu=b.nout,physical_output_lanes=b.ow,
                lanes={'head_bus':[0,D],'local_role':[D,D+4],'local_index':[D+4,D+36],**({'incoming_mask':[D+36,D+37]} if skill=='tables' else {})},
                kind=arch,parameters=sum(p.numel() for p in m.parameters()),skills={'copy':['copy','reverse'],'tables':['s5_table','z60_table','add_table'],'isa':['isa']}[skill])
