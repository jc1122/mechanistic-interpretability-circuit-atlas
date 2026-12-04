"""COUNT/SORT reader/3 standalone and common code-bus components.

Post-pack recompile of countsort + monitor, not another Assembly reporter. The
private loader in evidence/astra-lfc1b-codedomain-v1 constructs this block and
its ends on reload. Only the decoded public header selects COUNT vs SORT. One
bank call: antipodal symbol/index/role cleanup BEFORE QKV (including skip),
real 16-wide softmax heads, post-O pilot-relative bit restoration, histogram /
integer comparisons, symbol GELU and untied U. No ID or gather index from the
caller, persistent vector register, teacher, clock, early exit or checker.
On the admitted no-scratch wires each output has only immutable parents; its
postcondition is discharged on the writing pass. Only the shared emit function
writes STATUS; a read of incoming HL could not authorize it.

18 token chips (9 pairs), 22 position chips (9 ordinal + 2 role pairs); each
pair decoded in its observed RMS units. H0..24 fetch fixed column pairs 2..51:
4 bits per member, zero code for a non-item. Every head ALSO transmits a
constant pilot in lane 15 through the SAME physical V/O gain as its data. H25
reads the two header flags, H26 the EQ index (8 bits), H27 scratch veto (1).
D=448 = 28x16; 11 query-local bits beside O before the FF. Hamming or box
equality only after recovering bit amplitudes. COUNT: compare the immutable
query with exactly the word positions, sum, render tens/units. SORT: choose
the first CDF that exceeds the slot. 13 symbol GELUs (10 digits, EMPTY, MASK,
HL) then full-width bipolar symbol projection. CDF, clips, equality and
radix/mux stages are additional charged combinational work. No BIND path.
"""
from dataclasses import replace
import math
import torch
from torch import nn
from torch.nn import functional as F

from . import contract as C


def ibits(i,n):
    return ((i[...,None]>>torch.arange(n,device=i.device))&1)


def pairs(bits):
    z=bits.float()*2-1
    return torch.stack((z,-z),-1).flatten(-2)


def eq(x,y):
    return C.box(x-y,1/8)


def ge(x,y):
    """Test integer x >= y. No truncation or inferred index in forward."""
    return C.threshold(x-y,-.5)


class SymbolChips(nn.Module):
    def __init__(self,V,D):
        super().__init__();self.D=D
        self.chips=nn.Parameter(pairs(ibits(torch.arange(V),9)))

    @property
    def weight(self):return F.pad(self.chips,(0,self.D-self.chips.size(1)))

    def forward(self,i):return F.embedding(i,self.weight)


class AddressChips(nn.Module):
    def __init__(self,D,start,seg):
        super().__init__();self.D=D;self.start=start;self.seg=seg
        p=torch.arange(4*seg);self.chips=nn.Parameter(pairs(torch.cat((ibits(p%seg,9),ibits(p//seg,2)),-1)))

    @property
    def weight(self):return F.pad(self.chips,(self.start,self.D-self.start-self.chips.size(1)))

    def at(self,kind,*,lookup=F.embedding,status=False):
        from lfc.positions import segment_index
        role=kind.masked_fill(kind==4,0) if status else kind
        return lookup(role.long()*self.seg+segment_index(kind,self.seg-1),self.weight)*(kind!=0)[...,None]


class PilotKV(nn.Module):
    """Shared physical group gain. No learned dense zero banks or grid hook."""
    def __init__(self,H):
        super().__init__();self.key=nn.Parameter(torch.full((H,1),8.));self.value=nn.Parameter(torch.ones(H,1))

    def forward(self,bus):
        return torch.cat((F.pad(bus[...,:1]*self.key,(7,8)).flatten(-2),(bus[...,1:]*self.value).flatten(-2)),-1)


class PilotO(nn.Module):
    def __init__(self,H):super().__init__();self.gain=nn.Parameter(torch.ones(H,1))
    @property
    def weight(self):return self.gain.expand(-1,16).reshape(-1).diag()
    def forward(self,x):return (x.unflatten(-1,(-1,16))*self.gain).flatten(-2)


class FieldBank(nn.Module):
    # Subclasses specify the wiring, NOT a runtime skill-selection table.
    start=2; ng=25; group=2; nbit=4; extras=3; sealed=False
    def __init__(self,c):
        super().__init__(); self.H=self.ng+self.extras;self.D=c.width;self.V=c.vocab_size;self.seg=1+c.pos_max_index
        if (c.heads,c.width)!=(self.H,16*self.H):raise ValueError('bad field-bus layout')
        self.q=C.BundledQ(self.H);self.kv=PilotKV(self.H);self.out=PilotO(self.H)
        off=torch.arange(self.ng*self.group).reshape(self.ng,self.group)+self.start
        self.register_buffer('offsets',off);self.register_buffer('outids',torch.tensor(self.output_ids()))
        self.mlp=nn.Sequential(C.SlotHinge(len(self.outids)),nn.GELU(),nn.Linear(len(self.outids),self.D,bias=False))
        self.analog=nn.ModuleDict({k:nn.Identity() for k in ('token','position','fields','aux','local')})

    def output_ids(self):
        from lfc import vocab as V,status_wire
        return sorted({V.EMPTY,V.MASK,status_wire.DONE,*V.DIGITS})

    def install(self,e):
        e.embed=SymbolChips(self.V,self.D);e.pos=AddressChips(self.D,18,self.seg);e.norm=C.CodeNorm(self.D)
        words=C.ReaderBlock.symbol_signs(self.V,self.D,438).float()
        with torch.no_grad():e.readout.weight.copy_(32*words/math.sqrt(self.D));self.mlp[2].weight.copy_(words[self.outids].T)

    @staticmethod
    def pair_signal(x):
        a,b=x.unflatten(-1,(-1,2)).unbind(-1)
        # Signed distance in units of local two-chip energy. Not sign/abs(sign):
        # common-mode error moves the angle; weak/erased signals see an RMS floor.
        return (a-b)/(2*(a.square()+b.square())).clamp_min(1.).sqrt()

    def entry(self,x):
        t=self.analog['token'](self.pair_signal(x[...,:18]));p=self.analog['position'](self.pair_signal(x[...,18:40]));t=C.clip(.5+2*t);p=C.clip(.5+2*p)
        return C.ReaderBlock.number(t),p,None

    @staticmethod
    def geometry(p):
        idx=C.ReaderBlock.number(p[...,:9]);a,b=p[...,9],p[...,10]
        return idx,torch.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),-1)

    def field(self,ids):
        from lfc import vocab as V
        d=torch.arange(10,device=ids.device);sel=eq(ids[...,None],V.LETTERS.start+d)+eq(ids[...,None],V.DIGITS.start+d)
        return C.ReaderBlock.bit_encode(sel,4,1)

    def additional(self,ids,p,idx,role,context):
        from lfc import vocab as V
        fixed=role[...,1];return [(fixed*eq(idx,1),torch.stack((eq(ids,V.COUNT),eq(ids,V.SORT)),-1)),(fixed*eq(ids,V.EQ),p[...,:8]),(role[...,2],role[...,2:3])]

    def stencil(self,ids,p,context):
        idx,role=self.geometry(p);fixed=role[...,1];bos=fixed*eq(idx,0)
        member=fixed[...,None,None]*eq(idx[...,None,None],self.offsets);key=member.sum(-1);data=self.field(ids)
        val=(member[...,None]*data[...,None,None,:]).flatten(-2);val=F.pad(val,(0,15-val.size(-1)))
        kk=[key];vv=[val]
        for k,v in self.additional(ids,p,idx,role,context):
            kk.append(k[...,None]);vv.append(F.pad((k[...,None]*v).unsqueeze(-2),(0,15-v.size(-1))))
        k=torch.cat(kk,-1);v=torch.cat(vv,-2);pilot=torch.ones_like(k)[...,None]
        return torch.cat(((2*k+bos[...,None])[...,None],v,pilot),-1)

    def forward(self,x,valid,rows,cols,rope):
        from lfc.model import rotate
        seqs,seq,counts=rows.unique_consecutive(return_inverse=True,return_counts=True);ids,p,ctx=self.entry(x[seqs]);bus=self.stencil(ids,p,ctx)
        k,v=self.kv(bus).unflatten(-1,(2,self.H,16)).unbind(-3);co,si=rope;k=rotate(k,co,si);q=rotate(self.q(x[rows,cols]).unflatten(-1,(self.H,16)),co[cols],si[cols]);local=torch.arange(len(rows),device=x.device)-(counts.cumsum(0)-counts)[seq]
        qp=q.new_zeros(len(seqs),int(counts.max()),self.H,16);qp[seq,local]=q
        pool=F.scaled_dot_product_attention(qp.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=valid[seqs,None,None,:],is_causal=False)
        y=self.out(pool.transpose(1,2)[seq,local].flatten(-2));return self.feedforward(torch.cat((y,self.local(p,ctx,seq,cols)),-1))

    def local(self,p,ctx,seq,cols):return p[seq,cols]

    def unbus(self,y):
        b=y[:,:self.D].unflatten(-1,(self.H,16));volt=b[...,:15]/b[...,15:16].clamp_min(1/16)
        # Two margins. A full group's bit is 1/group; a partial group only
        # strengthens its members. An unaddressed rail is zero even on BOS.
        fields=self.analog['fields']((volt[:,:self.ng,:self.group*self.nbit]*self.group).reshape(-1,self.ng*self.group,self.nbit)-.5)
        aux=self.analog['aux'](volt[:,self.ng:]-.5);p=self.analog['local'](y[:,self.D:self.D+11]-.5)
        return C.clip(.5+4*fields),C.clip(.5+4*aux),C.clip(.5+4*p)

    def emit(self,code,role,permit,context=None):
        from lfc import vocab as V,status_wire
        # One post-update permission, no read of old STATUS. An inactive bank
        # cannot certify another wire. code is an analog token number, never
        # passed to an index: the symbol hinges test ALL output centres.
        mon=V.EMPTY+(status_wire.DONE-V.EMPTY)*permit
        target=code*(1-role[...,0])+mon*role[...,0]
        return self.mlp(eq(target[:,None],self.outids))


def decimal2(x):
    # Up to two decimal digits. Half-integer thresholds have flat interiors.
    tens=ge(x[...,None],10*torch.arange(1,10,device=x.device)).sum(-1)
    return tens,x-10*tens


class CountSort(FieldBank):
    def feedforward(self,y):
        from lfc import vocab as V
        bits,a,p=self.unbus(y);idx,role=self.geometry(p);fields=C.ReaderBlock.number(bits);cols=self.offsets.flatten();end=C.ReaderBlock.number(a[:,1,:8]);ct,sr=a[:,0,:2].unbind(-1)
        query=(fields*eq(cols,end[:,None]-1)).sum(-1);n=(eq(fields,query[:,None])*ge(end[:,None]-3,cols)).sum(-1);hi,lo=decimal2(n)
        d=torch.arange(1,11,device=y.device);cdf=(ge(d,fields[...,None])*ge(fields[...,None],1)).sum(1);value=(1-ge(cdf,idx[:,None]+1)).sum(-1)
        active=(ct+sr)*(1-a[:,2,0]);render=ct*(hi*(1-p[:,0])+lo*p[:,0])+sr*value
        return self.emit(V.DIGITS.start+render,role,active)


def lower(parent,cls,tag,skills,expected_width,*,sealed=False):
    from lfc.model import LFC
    if not isinstance(parent,LFC):raise TypeError('post-pack LFC required; use the versioned loader, not a second Assembly monitor')
    c=parent.config
    if not (c.done_slot and c.loop_bank and c.bank_size==1 and not c.tied and c.pos_max_index==256 and c.width==expected_width and c.input_seal==sealed and c.wire_rail and not c.cd_chart):raise ValueError('wrong standalone parent')
    H=cls.ng+cls.extras
    net=LFC(replace(c,cd_chart=tag,width=16*H,heads=H,wire_rail=False,port_skip=False,mask_skip=0,input_seal=False)).eval().requires_grad_(False)
    net.temperature=parent.temperature;net.train_streams=list(parent.train_streams)
    return dict(net=net,skills=skills,kind=tag,width=16*H,heads=H,gelus=net.blocks[0].mlp[0].gain.numel(),parameters=sum(v.numel() for v in net.parameters()),lanes={'paired_symbol':[0,18],'paired_position':[18,40],'post_O':[0,16*H],'local_address':[16*H,16*H+11]})


def compile(ctx):return lower(ctx,CountSort,'countsort.cd1',['count','sort'],640)


def check(canvas):
    from .countsort import check as original_check
    return original_check(canvas)
