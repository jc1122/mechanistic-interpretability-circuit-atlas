"""Input-bound decimal chase, code-domain chart v2 (`chase.cd2`).

Standalone post-pack lowering from the sealed v3 parent, NOT an Assembly
reporter (same adapter as chase.cd1: `compile(scored_parent)` + the private
loader patch in evidence/opus-lfc1b-codedomain-v2). The block, its 52 heads,
pre-FF bus and coda logic are chase.cd1's. v2 changes only the inter-tick
token code, at the three places where cd1 let a scale it could not observe
set a decision.

Root cause of cd1's shifted-ternary-1703 failure (traced in the evidence
directory): U was `eye * one scalar gain`. That grid moves a one-element row
by up to +-50%; it set the gain to 1.4967. ScaleNorm cancels the writer gain,
not U's, so every logit gap grew 1.4967x. The twelve CRC tags (2 copies x 6
nibbles) fell from .35 to .013 of the x256 side coordinate, below cd1's
absolute 1/32 presence floor. At the next entry `formed` read .43 instead of
1 (first sign reversal, tick 2); the row-global reset and the coda alarm
followed, chase emitted MASK and ED read every parent as erasure 63.
Restoring that single parameter inside the full 1703 projection gives 0 bad
cells; projecting it alone reproduces the failure. The absolute 1/32 floor
is also why cd1's absent-tag code kept only .04-.33 of its FP32 margin
under activation INT8 (the act8 step is 1/4..1/3 of that floor).

v2 (contract-v3 reader/3 pattern):
* PinnedU (ends.readout): U = 8 ln 8 * normalize(gain) * I. D832 holds one
  replica of the 466 axes, so the gain sets an orientation (its sign), never
  a softmax temperature. 1 parameter, as in cd1.
* DyadicSeal (blocks.0.mlp.2): the coda writes dyadic voltages, primary 0,
  both copies of each CRC tag -3/8, outsiders -1, times ONE shared physical
  gain (as cd1's SealVoltages; levels changed from -13/64).
* PilotSnap (ends.norm, the snap after composition): AFTER the late act8
  seam, read each voltage in units of the row's actually emitted full-scale
  level (pilot = -min over the 466 axes, i.e. the outsider level), snap to
  {0,-3/8,-1} with flat cores (+-37.5% of each step), then U. Logits are
  exactly {0,-3 ln 8,-8 ln 8}: tag:primary mass 8^-3 = 1/512, outsiders
  8^-8 each; primary mass .977 with all twelve tags. Writer/FF gains and the
  late seam's noise cancel or are snapped away; nothing depends on U's
  projected magnitude. Cost: one row-min over 466 axes + 932 clipped
  comparators (2 per axis) per writable row; no parameter, not a GELU.
* Entry presence in pilot units: E keeps cd1's x256 side axes and sum
  electrode, so a present tag reads exactly 1/2 of its own row's primary
  mass (the strongest unamplified electrode, which crossed the same
  U/softmax/E path). `raw_present = sp / (primary/2) - 1/2`: +1/2 present,
  -1/2 absent on every grid; occupancy `clip(.5+4v)` is flat beyond 1/8.
  This replaces cd1's division by the strongest tag with an absolute 1/32
  floor (one 96-wide max fewer; the primary's mass is already computed).
Restore before compare is unchanged from cd1 and stays structural: every
operand of the successor step (record keys/values, request starts, depth
bits, each composed power of f) is a restored integer from snapped bus bits,
consumed only through flat-core box comparators (`eq`, core +-.375), so a
composed value cannot drift into the next comparison.

Heads (16-wide each, unchanged from cd1): H0..47 fetch three fixed decimal
columns (1..144; 3 x 4 bits + pilot lane 15 through the same V/O gain);
H48 GET address, H49 EQ address, H50 scratch ordinal 0, H51 scratch 13+
(size veto). D = 52 x 16 = 832 (core) = physical. Entry lanes: 466 mass axes
+ 1 sum electrode + 22 position chips (489 used). Pre-FF bus D+36: 11
address bits, 24 CRC bits, 1 reset. GELUs: 140 = 44 main symbols (31 nodes,
10 digits, MASK, EMPTY, DONE) + 96 nibble memberships. Additional charged
combinational work (not GELUs): CRC sum and 12 parity folds, the paired-tag
min/floor and 96 presence tests, all-row max (reset), decimal join, three
31x31 compositions, four conditional successor steps, decimal muxes, the
PilotSnap comparators above. Log-depth pointer jumping, not 14 unbilled ticks.

No arbitrary soft-state bound is claimed; CRC is not a MAC. check(canvas)
delegates to the independent proof-ABI reader and is never imported in forward.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import contract as C
from .countsort_cd import eq,ibits,lower
from .chase_cd import Chase,PacketBank

SCALE=8*math.log(8)  # logit per unit voltage: -1 -> 8^-8, -3/8 -> 8^-3
TAG=3/8              # dyadic tag level; x256 entry side axes read 256/512 = 1/2 primary


class PinnedU(nn.Module):
    """Constant-norm readout (contract-v3 Electrodes with one replica). The
    effective scale is SCALE*cos(g,1) = SCALE for r=1: an orientation, not a
    second temperature. Structurally sparse; no dense zero is discarded."""
    def __init__(self,V,D):
        super().__init__();self.V=V;self.D=D;self.gain=nn.Parameter(torch.ones(1))

    @property
    def weight(self):
        g=SCALE*F.normalize(self.gain,dim=0)
        return F.pad(torch.eye(self.V,device=g.device,dtype=g.dtype),(0,self.D-self.V))*g

    def forward(self,i):return F.embedding(i,self.weight)


class PilotSnap(nn.Module):
    """Final late-seam decoder. Voltages in units of the row's emitted
    outsider level, re-snapped to the three dyadic levels before U. `tap`
    observes both comparator inputs (signed, in comparator units)."""
    def __init__(self,V,D):
        super().__init__();self.V=V;self.D=D;self.tap=nn.Identity()

    def levels(self,h):
        v=h[...,:self.V];return -v/(-v.amin(-1,True)).clamp_min(1/8)

    def forward(self,h):
        z=self.levels(h);a=self.tap(torch.stack((z/TAG-.5,(z-TAG)/(1-TAG)-.5),-1))
        value=-TAG*C.bit(a[...,0]+.5)-(1-TAG)*C.bit(a[...,1]+.5)
        return F.pad(value,(0,self.D-self.V))


class DyadicSeal(nn.Module):
    """Primary 0, both copies of each CRC tag -3/8, outsiders -1; ONE gain."""
    def __init__(self,V,ids,side):
        super().__init__();self.V=V;self.gain=nn.Parameter(torch.ones(1));self.register_buffer('ids',ids.clone());self.register_buffer('side',side.clone())

    @property
    def weight(self):
        # Jacobian in post-GELU amplitudes on the linear part, for the drift
        # observers' column liveness/strength (not used by the forward).
        I=torch.eye(self.V,device=self.gain.device);a,b=I[:,self.side].chunk(2,-1);return torch.cat((I[:,self.ids],(1-TAG)*(a+b)),-1)*self.gain

    def forward(self,h):
        v=C.clip(h*.25);d=self.ids.numel();y=v.new_full((len(v),self.V),-1.);y[:,self.ids]+=v[:,:d];y[:,self.side]+=(1-TAG)*v[:,d:].repeat(1,2);return y*self.gain


class Packet2(PacketBank):
    """cd1 PacketBank with the v2 inter-tick code (see module docstring)."""
    def __init__(self,c):
        super().__init__(c);self.mlp[2]=DyadicSeal(self.V,self.outids,self.side)

    def install(self,e):
        super().install(e);e.readout=PinnedU(self.V,self.D);e.norm=PilotSnap(self.V,self.D);self.analog['late']=e.norm.tap

    def entry(self,x):
        p=self.analog['position'](self.pair_signal(x[...,self.V+1:self.V+23]));p=C.clip(.5+2*p);idx,role=self.geometry(p)
        raw=x[...,:self.V]/x[...,self.V:self.V+1].clamp_min(.25);mass=raw.clone();mass[...,self.side]/=256;peak=mass.amax(-1,True);top=self.analog['raw_primary'](mass-.5*peak)
        primary=C.clip(.5+8*top);ids=primary@self.letters.to(x.dtype)
        # CRC of the offset/role-anchored FIXED fields, exactly cd1's ordered
        # seal/1 polynomial on restored prompt bits (12 unrolled parity folds).
        fixed=role[...,1];which=eq(idx[...,None],torch.arange(self.seg,device=x.device))*fixed[...,None]
        b=primary@ibits(self.letters+1,9).to(x.dtype);u=(which.transpose(1,2)@b).flatten(1)@self.poly.reshape(-1,24).to(x.dtype)
        for k in range(11,-1,-1):a=2**k;u=a-(a-u).abs()
        crc=C.bit(u);sp=raw[...,self.side].unflatten(-1,(2,6,16)).amin(-3);sp=sp-sp.amin(-1,True)
        # Presence in units of half the row's own primary mass (the pilot).
        v=self.analog['raw_present'](sp/(.5*peak[...,None]).clamp_min(1/32)-.5);occ=C.clip(.5+4*v)
        want=self.nibbles(crc)[:,None];formed=eq((occ-want).abs().sum((-1,-2)),0)
        region=role[...,2]+role[...,3];hard=eq(primary.sum(-1),1)
        # Unchanged cd1 logic: a marked CRC mismatch anywhere clears; two
        # copies mean one blurred rival cannot form a missing nibble.
        alien=(1-formed)*C.bit(occ.sum((-2,-1)))*region;reset=self.packet_cmp(alien.amax(1));return ids,p,(crc,reset,hard,formed,mass,primary)


class Chase2(Chase,Packet2):
    pass


def compile(ctx):
    r=lower(ctx,Chase2,'chase.cd2',['chase'],768,sealed=True)
    r['lanes']={'mass+sum_electrode':[0,467],'position_pairs':[467,489],'post_O':[0,832],'local_address_crc_reset':[832,868],'voltages_to_PilotSnap':[0,466]}
    return r


def check(canvas):
    from .chase import check as original_check
    return original_check(canvas)
