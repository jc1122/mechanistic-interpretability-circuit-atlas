"""Input-bound decimal chase. Standalone lowering from sealed v3, not Assembly.

H0..47 fetch three fixed decimal columns at a time (1..144; 3x4 bits).
H48 GET address, H49 EQ address, H50 scratch ordinal 0, H51 scratch 13+
(size veto). BOS fallback / pilot on every group. D832, 466 mass axes + common pilot + 22 position chips; 24 CRC bits
and one reset bit beside the 11 address bits in the pre-FF bus. Root one vector per physical output:
select the shuffled request or longest start, compose 4 binary powers of
the ACTUAL record relation to recover the requested rank in 0..15. This
is log-depth combinational pointer jumping, not fourteen unbilled ticks.
Writes every longest-path interior as a public THOUGHT node. No lookup of
answers from training or data-dependent gather. Extra work: 3 record-key
transpose/equality reductions (to build powers), 4 conditional path
steps, decimal muxes; 256 first-hop pairwise comparisons is NOT a cost
bound (31x31 per power per output). 140 genuine symbol GELUs: 31 nodes,
10 digits, HL, WAIT, MASK and 6x16 nibble membership signals. Initializer from
a sealed foreign packet is rejected before computation, post-tick result
on a broadcast CRC alarm is MASK/WAIT. No donated STATUS permission.

The sealed CD chart is NOT bit-compatible with seal/1's tiny 1/6144
four-way floor. It uses the SAME ordered fixed-input CRC polynomial, and
keeps the seal on EACH scratch AND answer in the soft token: six nibbles
with TWO distinct IDs each. Entry gives tag IDs a 256x wider embedding
coordinate BEFORE noise; take the smaller vote in each pair and remove
the common nibble floor before measuring in secondary-spacing units. Hard singleton faults are handled by replay;
unmarked arbitrary mixtures never certify a register. CRC is not a MAC.
No arbitrary soft-state bound is claimed. A bit mismatching the input,
a missing bit of a marked packet or a wrong pair causes a global clear.
This prologue, CRC sum/folds, all-row max, serial coda, and vote/address
cleanup are additional to the 16-wide heads and parallel symbol GELUs.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import contract as C
from .countsort_cd import FieldBank,AddressChips,eq,ge,ibits,decimal2,lower
from .isa_seal import crc_columns, BITS


class PacketAxes(nn.Module):
    """One common physical gain; disjoint one-hot mass axes. Entry also
    carries the sum-times-gain, allowing local calibration despite signed
    innovations on zero mass axes. Output has no constant coordinate."""
    def __init__(self,V,D,side,reading=False):
        super().__init__();self.V=V;self.D=D;self.reading=reading;self.gain=nn.Parameter(torch.ones(1));self.register_buffer('side',side.clone())
    @property
    def weight(self):
        I=torch.eye(self.V,device=self.gain.device,dtype=self.gain.dtype)
        if not self.reading:
            I[self.side]*=256;I=F.pad(I,(0,1),value=1.)
        return F.pad(I,(0,self.D-I.shape[-1]))*self.gain
    def forward(self,i):return F.embedding(i,self.weight)


class ScaleNorm(nn.Module):
    # Normalization of distances in output-voltage units. Actual emitted
    # levels still see the late state innovation before this operation.
    def __init__(self,V):super().__init__();self.V=V
    def forward(self,x):return x*(32/(x[...,:self.V].square().mean(-1,True).clamp_min(.0625).sqrt()))


class SealVoltages(nn.Module):
    def __init__(self,V,ids,side):
        super().__init__();self.V=V;self.gain=nn.Parameter(torch.ones(1));self.register_buffer('ids',ids.clone());self.register_buffer('side',side.clone())
    @property
    def weight(self):
        # Jacobian in post-GELU amplitudes on the linear part, for the drift
        # observer's column liveness/strength (not used by the forward).
        I=torch.eye(self.V,device=self.gain.device);a,b=I[:,self.side].chunk(2,-1);return torch.cat((I[:,self.ids],(51/64)*(a+b)),-1)*self.gain
    def forward(self,h):
        v=C.clip(h*.25);d=self.ids.numel();y=v.new_full((len(v),self.V),-1.);y[:,self.ids]+=v[:,:d];y[:,self.side]+=(51/64)*v[:,d:].repeat(1,2);return y*self.gain


class PacketBank(FieldBank):
    """Twelve minorities on 192 disjoint axes (6 nibbles, 2 copies).
    Reread raw masses before erasure/logic. The CRC comes from the fixed
    input, not a held hash. Three voltages (0,-13/64,-1)."""
    sealed=True
    def __init__(self,c):
        super().__init__(c)
        if self.D<self.V+23:raise ValueError('insufficient width for the sealed chart')
        from lfc import vocab as V
        side=torch.tensor([*V.S5,*V.THOUGHT[110:182]]);self.register_buffer('side',side);self.register_buffer('poly',crc_columns(self.seg).to(torch.long).reshape(self.seg,9,24));self.register_buffer('letters',torch.arange(self.V))
        self.mlp=nn.Sequential(C.SlotHinge(self.outids.numel()+96),nn.GELU(),SealVoltages(self.V,self.outids,side));self.analog['raw_primary']=nn.Identity();self.analog['raw_present']=nn.Identity();self.packet_cmp=nn.Identity()

    def install(self,e):
        e.embed=PacketAxes(self.V,self.D,self.side);e.readout=PacketAxes(self.V,self.D,self.side,reading=True);e.pos=AddressChips(self.D,self.V+1,self.seg);e.norm=ScaleNorm(self.V)

    def entry(self,x):
        from lfc import vocab as V
        p=self.analog['position'](self.pair_signal(x[...,self.V+1:self.V+23]));p=C.clip(.5+2*p);idx,role=self.geometry(p)
        raw=x[...,:self.V]/x[...,self.V:self.V+1].clamp_min(.25);mass=raw.clone();mass[...,self.side]/=256;top=self.analog['raw_primary'](mass-(.5*mass.amax(-1,True)))
        # At legal primaries absolute mass need not stay .75 off-grid, so do
        # not derive occupancy from that judge cutoff. An ID is a relative
        # amplitude, not an argmax. Every subsequent test still requires
        # a well-formed single primary. In particular do not insert limbs.
        primary=C.clip(.5+8*top);ids=primary@self.letters.to(x.dtype)
        # CRC contribution of offset- and role-anchored FIXED fields. Exactly
        # the 24-degree polynomial of seal/1, on restored prompt bits. 12
        # folds are unrolled parity gates, not a call to a hash in forward.
        fixed=role[...,1];which=eq(idx[...,None],torch.arange(self.seg,device=x.device))*fixed[...,None]
        # Linear regrouping to one [batch,segment,9] bit table. Multiplied
        # by a COMPILE-TIME GF(2) incidence, never indexed by runtime IDs.
        b=primary@ibits(self.letters+1,9).to(x.dtype);u=(which.transpose(1,2)@b).flatten(1)@self.poly.reshape(-1,24).to(x.dtype)
        for k in range(11,-1,-1):a=2**k;u=a-(a-u).abs()
        crc=C.bit(u);sp=raw[...,self.side].unflatten(-1,(2,6,16)).amin(-3);sp=sp-sp.amin(-1,True)
        spacing=sp.amax(dim=(-2,-1),keepdim=True).clamp_min(1/32);v=self.analog['raw_present'](sp/spacing-.375);occ=C.clip(.5+8*v)
        want=self.nibbles(crc)[:,None];formed=eq((occ-want).abs().sum((-1,-2)),0)
        region=role[...,2]+role[...,3];hard=eq(primary.sum(-1),1)
        # Unsealed singletons are ordinary repair inputs. A plausible wrong
        # subset of a tag cannot be re-signed on this same transition. Blur
        # toward a rival from the minority alphabet is NOT a valid CRC, but
        # must not reset a genuine working packet solely from 1% dirt; the
        # emitted chart is tested against that deliberate conflict in W.
        alien=(1-formed)*C.bit(occ.sum((-2,-1)))*region;reset=self.packet_cmp(alien.amax(1));return ids,p,(crc,reset,hard,formed,mass,primary)

    @staticmethod
    def nibbles(crc):return eq(C.ReaderBlock.number(crc.unflatten(-1,(6,4)))[...,None],torch.arange(16,device=crc.device))

    def local(self,p,ctx,seq,cols):
        crc,reset,*_=ctx
        return torch.cat((p[seq,cols],crc[seq],reset[seq,None]),-1)

    def seal_emit(self,code,role,active,y):
        from lfc import vocab as V,status_wire
        g=C.bit(y[:,self.D+11:self.D+36]);crc=g[:,:24];alarm=g[:,24];ok=active*(1-alarm);tag=ok*(1-role[:,0]);code=code*ok+V.MASK*(1-ok)
        mon=V.EMPTY+(status_wire.DONE-V.EMPTY)*ok;main=eq((code*(1-role[:,0])+mon*role[:,0])[:,None],self.outids);side=C.put(tag,self.nibbles(crc).flatten(-2));return F.pad(self.mlp(torch.cat((main,side),-1)),(0,self.D-self.V))


class Chase(PacketBank):
    start=1;ng=48;group=3;nbit=4;extras=4
    def output_ids(self):
        from lfc import vocab as V,status_wire
        return sorted({V.MASK,V.EMPTY,status_wire.DONE,*V.DIGITS,*V.THOUGHT[:31]})

    def field(self,ids):
        from lfc import vocab as V
        return C.ReaderBlock.bit_encode(eq(ids[...,None],torch.tensor(V.DIGITS,device=ids.device)),4,1)

    def additional(self,ids,p,idx,role,context):
        from lfc import vocab as V
        fixed=role[...,1];sp=role[...,2];return [(fixed*eq(ids,V.GET),p[...,:8]),(fixed*eq(ids,V.EQ),p[...,:8]),(sp*eq(idx,0),sp[...,None]),(sp*ge(idx,13),sp[...,None])]

    def feedforward(self,y):
        from lfc import vocab as V
        bits,a,p=self.unbus(y);idx,role=self.geometry(p);fields=C.ReaderBlock.number(bits)-1;cols=self.offsets.flatten();cut=C.ReaderBlock.number(a[:,0,:8]);end=C.ReaderBlock.number(a[:,1,:8]);two=eq(end-cut,17);one=eq(end-cut,9);wide=two[:,None];nodes=torch.arange(31,device=y.device)
        # Join the correctly strided record fields only BEFORE GET. An absent
        # record cannot alias key 0. No inference-time integer indexing.
        f=F.pad(fields,(0,4));keys=wide*(10*f[:,0:124:4]+f[:,1:125:4])+(1-wide)*f[:,0:62:2]
        vals=wide*(10*f[:,2:126:4]+f[:,3:127:4])+(1-wide)*f[:,1:63:2];valid=ge(cut[:,None]-1,2*(two[:,None]+1)*(nodes+1))
        bank=eq(nodes[None,:,None],keys[:,None,:])*valid[:,None,:];power=(bank@vals[...,None]).squeeze(-1)
        # Extract 8 request fields relative to GET. Both arities use actual
        # observed prompt bytes; unused slots on the long ribbon carry zero.
        qi=cut[:,None]+1+(two[:,None]+1)*torch.arange(8,device=y.device);part=(eq(qi[:,:,None],cols)@fields[:,:,None]).squeeze(-1)
        part2=(eq(qi[:,:,None]+1,cols)@fields[:,:,None]).squeeze(-1);query=part*(1+9*wide)+wide*part2;starts=query[:,::2];hops=query[:,1::2];long=eq(hops,hops.amax(-1,True));qid=two*C.ReaderBlock.number(p[:,1:9])+one*idx
        q=eq(qid[:,None],torch.arange(4,device=y.device));sel=C.mux(role[:,2],long,q);x=(sel*starts).sum(1);depth=(sel*hops).sum(1)*(1-role[:,2])+(idx+1)*role[:,2]
        # Fixed 4 layers of parallel composition handle 1..15, no h-based
        # stopping/dispatch. Work in node units after restored bit equality.
        db=eq(depth[:,None],torch.arange(16,device=y.device))@ibits(torch.arange(16,device=y.device),4).to(y.dtype)
        for i in range(4):
            v=(eq(x[:,None],nodes)*power).sum(-1);x=x+db[:,i]*(v-x)
            if i<3:power=(eq(power[:,:,None],nodes)@power[...,None]).squeeze(-1)
        tens,units=decimal2(x);digit=units*(1-two*(1-p[:,0]))+tens*two*(1-p[:,0]);code=(V.THOUGHT.start+x)*role[:,2]+(V.DIGITS.start+digit)*role[:,3]
        active=(one+two)*a[:,2,0]*(1-a[:,3,0])*ge(hops.amax(-1),1)*ge(14,hops.amax(-1));return self.seal_emit(code,role,active,y)


def compile(ctx):
    r=lower(ctx,Chase,'chase.cd1',['chase'],768,sealed=True);r['lanes']={'mass+pilot':[0,467],'position_pairs':[467,489],'post_O':[0,832],'local_address_crc_reset':[832,868]};return r


def check(canvas):
    from .chase import check as original_check
    return original_check(canvas)
