"""Input-bound ISA packet transport (seal/1); shared primitive for chase and ED.

The joint seal is (old execution receipt, CRC24 of the *ordered fixed wire*).
Not a MAC. Add the latter to EVERY scratch and answer packet, including the
in-flight ISA checksum, NOT just F at HALT. Six private radix-16 symbols are
superposed as a probability floor in the existing 466-symbol alphabet. To
recover a nibble read the minimum of each of its 16 four-member groups.
An output cleaner subtracts each group's common minimum first. Thus a
foreign nibble is visible even if the primary or another minority occupies
one, two or three of its four coordinates. No new vocabulary or position.
STATUS is neither sealed nor consulted as evidence. Its *writer* is still
the installed monitor. A mismatch erases the entire work file BEFORE the
ordinary bank; never re-sign an unchecked donor as a local successor.
Hard unmarked singleton substitutions are passed to the old local rule.

Compiler coordinates are time-multiplexed. Entry: V simplex, ceil(P/32)+32
position, 9 x 24 prompt-position CRC coefficients, prompt & payload flags
(P=4*(1+pos_cap)). Coefficients vanish outside the fixed input. 9 linear
token-bit reads, 216 products and one sum over fixed rows; 12 parallel
24-wide reflection stages fold integer counts to parity. One 24->96 nibble
match. Min of four/maximum field alarms are real max/min reductions (ReLU
comparators), not a checker or a hard token read. One shared input-token
and one segment-position dictionary reconstruct the original bank entry.
Exit: original final LN/U -> probability -> six disjoint nibble floors ->
logits, with a two-coordinate norm ballast so the stock final LN/U decodes
them. Head count unchanged. No new parallel executor GELU or feedback tick;
serial nonlinear depth, two dictionaries, group reductions and coda are NOT
free. Only a soft V-vector persists. Architecture/weights saved together.

The v1 Assembly has NO pre-QKV and post-FF serial sites. `compile` takes
its scored LFC parent at the post-pack boundary; build with the opt-in kit
adapter in evidence/astra-lfc1b-seal-v1. Fail closed on a bare Assembly.
No mutation of the parent, linker, monitor, or contract.py. No callbacks,
opaque session IDs, pass counters, data-dependent Python, or runtime CRC
library. A CRC collision remains a collision; this is fault detection.
"""
from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

SCHEME = 'seal/1'
BITS, NIB, GROUP, COPIES = 24, 6, 32, 4
EPS = 1 / 256
POLY = 0x864cfb
PARENT = 'ae55ef01ea03b517009c014e7078c57ec5104af3e225df781c7d3114aa5fcbf9'


def crc_columns(n):
    """Columns of X^(9*j+k) in GF(2)[X]/(X^24+POLY); compile time only."""
    cols = []
    v = 1
    for _ in range(9*n):
        cols.append([(v >> i) & 1 for i in range(BITS)])
        v = (v << 1) ^ ((1 << BITS | POLY) if v & (1 << (BITS-1)) else 0)
    return torch.tensor(cols, dtype=torch.float32).reshape(n, 9*BITS)


def clip(x):
    # Exactly two ReLU hinges; clamp avoids catastrophic cancellation.
    return F.hardtanh(x, 0., 1.)


class SealRail(nn.Module):
    """One serial prologue/coda, same weights at all positions and every tick."""
    def __init__(self, c):
        super().__init__()
        self.v, self.p = c.vocab_size, 4*(1+c.pos_max_index)
        self.g = (self.p+GROUP-1)//GROUP
        self.j = self.v+self.g+GROUP
        self.used = self.j+2+9*BITS
        if self.v != 466 or c.pos_max_index != 256 or c.width < self.used:
            raise ValueError(f'seal/1 needs cap 256 and >= {self.used} transport lanes')
        self.token = nn.Linear(self.v,c.width,bias=False)
        self.position = nn.Linear(self.p,c.width,bias=False)
        self.coda = nn.LayerNorm(c.width)
        self.unembed = nn.Linear(c.width,self.v,bias=False)
        self.bit = nn.Linear(self.v,9,bias=False)
        ii = torch.arange(self.v) + 1
        self.bit.weight.data.copy_(((ii[None,:] >> torch.arange(9)[:,None]) & 1).float())
        # Shared homogeneous arithmetic; no position-indexed lookup in forward.
        self.fold = nn.Parameter(2.**torch.arange(11,-1,-1,dtype=torch.float32))
        alphabet = torch.arange(16)[:,None]
        signs = 2*((alphabet >> torch.arange(4)[None,:]) & 1).float()-1
        self.nibble = nn.Linear(4,16)
        self.nibble.weight.data.copy_(signs)
        self.nibble.bias.data.copy_(1.-(signs>0).sum(-1))
        self.eps = nn.Parameter(torch.tensor(EPS))
        self.mask_word = nn.Parameter(torch.zeros(self.v)); self.mask_word.data[c.mask]=1.
        self.ballast = nn.Parameter(torch.tensor(2048.))

    def digest(self,x):
        # A soft sums-of-products head. The role enable is geometrical, never
        # token identity. Multiply BEFORE reduction; no writable term in sum.
        p=x[...,:self.v]; fixed=clip(4*x[...,self.j:self.j+1]-1.5)
        coeff=x[...,self.j+2:self.used].unflatten(-1,(9,BITS))
        term=(self.bit(p)*fixed).unsqueeze(-1)*coeff
        u=term.sum(dim=(1,2))
        for a in self.fold.unbind(): u=a-(a-u).abs()
        return clip(self.nibble(clip(4*u-1.5).unflatten(-1,(NIB,4))))

    def entry(self,x):
        # 384 occupied transport *coordinates*, not 384 occupied symbols:
        # each correct packet has exactly 6 x 4 lifted minima. The four IDs
        # for a bucket are widely separated across the original vocabulary.
        p=x[...,:self.v]; h=self.digest(x); want=h[:,None,:,:]
        region=clip(4*x[...,self.j+1:self.j+2]-1.5)
        fixed=clip(4*x[...,self.j:self.j+1]-1.5)
        unit=self.eps/(NIB*COPIES)
        mins=p[...,:384].unflatten(-1,(COPIES,NIB,16)).amin(-3)
        # A plateau on each side of the midpoint. The extrema detect a single
        # foreign or missing nibble; signed errors never average away.
        present=clip(8*(mins/unit-.4375))
        alien=(present*(1-want)).amax(dim=(-1,-2))
        absent=((1-present)*want).amax(dim=(-1,-2))
        singleton=clip(2048*(p.amax(-1)-.999))
        bad=torch.maximum(alien,absent*(1-singleton))*region.squeeze(-1)
        reset=bad.amax(1)[:,None,None]
        valid=(1-absent[...,None])*region
        floor=self.spread(want,unit)
        clean=(p-valid*floor)/(1-valid*self.eps)
        # In a transported packet, tiny zero-mean analogue dust on hundreds
        # of absent symbols must not turn into hundreds of new operands. A
        # small dead band; real fractional fields above 2^-15 stay linear.
        smooth=clip((clean.abs()-2.**-17)/(3*2.**-17))
        clean=clean*smooth
        clean=clean/clean.sum(-1,True).clamp_min(.5)
        # Reset includes STATUS so even a stolen held status contributes no
        # evidence. Fixed prompt and padding are never written to the tape.
        gate=reset*(1-fixed)
        clean=clean+gate*(self.mask_word-clean)
        split=self.v+self.g
        posbits=x[...,self.v:split,None]+x[...,None,split:self.j]
        pos=clip(2*(posbits.flatten(-2)[...,:self.p]-1.25))
        return self.token(clean)+self.position(pos),h,region

    def spread(self,word,unit):
        return F.pad((word*unit).flatten(-2).repeat_interleave(1,-1).repeat(*([1]*(word.ndim-2)),COPIES),(0,self.v-384))

    def exit(self,y,word,region):
        p=self.unembed(self.coda(y)).softmax(-1)
        a=p[...,:384].unflatten(-1,(COPIES,NIB,16)); common=a.amin(-3,True)
        stripped=torch.cat(((a-common).flatten(-3),p[...,384:]),-1)
        # Moving the removed (typically zero) mass to the untagged tail makes
        # this a simplex projection even at a fully dense/quantized input.
        stripped=torch.cat((stripped[...,:-1],stripped[...,-1:]+COPIES*common.sum(dim=(-1,-2))),-1)
        code=stripped*(1-self.eps)+self.spread(word,self.eps/(NIB*COPIES))
        # Never move STATUS's original decision via an incoming permission.
        # Encode that observation unchanged. This branch is positional only.
        q=p*(1-region)+code*region
        logit=q.clamp_min(1.e-30).log(); logit=logit-logit.mean(-1,True)
        b=((self.ballast.square()-logit.square().sum(-1,True)).clamp_min(1.)*.5).sqrt()
        return F.pad(torch.cat((logit,b,-b),-1),(0,y.shape[-1]-self.v-2))


@torch.no_grad()
def wrap(parent,skill):
    from lfc.model import LFC
    if not isinstance(parent,LFC):
        raise TypeError('seal/1 requires the marked post-pack adapter, not parallel Assembly')
    c=parent.config
    if not (c.done_slot and c.loop_bank and c.bank_size==1 and not c.tied and c.positions=='learned' and getattr(c,'input_seal',None) is False):
        raise ValueError('need an unmodified scored parent in the opt-in marked kit')
    m=LFC(replace(c,input_seal=True)).eval().requires_grad_(False)
    r=m.blocks[0].seal
    msg=m.load_state_dict(parent.state_dict(),strict=False)
    if msg.unexpected_keys or set(msg.missing_keys)!={'blocks.0.seal.'+n for n in r.state_dict()}:raise ValueError(msg)
    r.token.weight.copy_(parent.ends.embed.weight.T); r.position.weight.copy_(parent.ends.pos.weight.T)
    r.coda.load_state_dict(parent.ends.norm.state_dict());r.unembed.load_state_dict(parent.ends.readout.state_dict())
    e=m.ends.embed.weight; e.zero_(); e[:,:r.v].fill_diagonal_(1.)
    z=m.ends.pos.weight; z.zero_(); i=torch.arange(r.p)
    z[i,r.v+i//GROUP]=1;z[i,r.v+r.g+i%GROUP]=1
    seg=1+c.pos_max_index
    z[seg:2*seg,r.j]=1;z[2*seg:,r.j+1]=1
    z[seg:2*seg,r.j+2:r.used]=crc_columns(seg)
    m.ends.norm.weight.fill_(math.sqrt(float(r.ballast)**2/c.width+m.ends.norm.eps));m.ends.norm.bias.zero_()
    u=m.ends.readout.weight;u.zero_();u[:,:r.v].fill_diagonal_(1.)
    m.temperature=parent.temperature;m.train_streams=list(parent.train_streams)
    return dict(net=m,skills=[skill],scheme=SCHEME,lanes={'masses':[0,r.v],'position':[r.v,r.j],'role':[r.j,r.j+2],'crc_position':[r.j+2,r.used]},
                width=c.width,entry_used=r.used,extra_positions=0,extra_sequence_heads=0,extra_parameters=sum(p.numel() for p in r.parameters()))


def compile(ctx):
    return wrap(ctx,'isa')


def check(canvas):
    from .isa import check as check_isa
    return check_isa(canvas)
