"""Sealed v3 -> code-domain synchronous Bellman wave. A local rule, NOT a
Python DP replay. A scratch row consumes THREE observed parent prices; in
particular it cannot derive its cell if an interior parent is erased. Roots
are the fixed axes. The rank i+j-1 advances one level per tick. The two
answer slots project the actual corner on the following tick (or either
axis directly), with trailing EMPTY, not a padded leading zero. A second
local comparison checks the incoming grid, not a self-reported READY. If
ALL interior prices have parents, agree with the Bellman cost, and carry
the recipient CRC, the next grid is unchanged by acyclicity; this is enough
to permit the concurrently written answer. Never consume a prior STATUS.
A foreign seal clears the work file on this pass. A hard foreign primary
without a receipt is an erasure. Canonical output is plain Z; this build
does not retain alternative script trees. Old microtrace not claimed.

H0..32: 33 immutable pairs in 4+4-bit lanes; H33 header, H34 GET address,
H35 EQ address, H36 invalid predicate anywhere vs BOS, H37 actual corner
price/presence. D608=38x16, 73 main symbol GELUs (60 Z + 10 digits + 3
controls) and 96 nibble GELUs. Transport 466 masses, unit, 22 positional
chips. Extra serial prologue: CRC and all-field rejection as in chase_cd;
2 extent sums, 3 full-position equality/reductions for joint observed
predecessors, 2 immutable letter incidences for the local attestation.
These are additional cross-row operations, not absorbable in QKV. Extra
post-O/local bus: 11 own address bits, 24 CRC bits + reset, 18 price bits.
Use 63 to encode erasure (not zero cost). Each output's immutable character
reads come through the actual grouped V/O path, not through its attestation.
The header has a fixed index; stride, row, column, axes and parents are
recovered on each tick with the same weights at all shapes. Config loader
and independent proof-ABI adapter in the evidence directory.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import contract as C
from .countsort_cd import eq,ge,ibits,decimal2,lower
from .chase_cd import PacketBank


def coordinates(idx,n):
    multiples=n[...,None]*torch.arange(1,60,device=n.device)
    r=1+ge(idx[...,None],multiples).sum(-1);c=idx+1-(r-1)*n
    return r,c


def price(u,l,d,delta):
    usable=ge(62,u)*ge(62,l)*ge(62,d)
    return usable*torch.minimum(torch.minimum(u+1,l+1),d+delta)+(1-usable)*63


class EditDistance(PacketBank):
    start=1;ng=33;group=2;nbit=4;extras=5
    def __init__(self,c):
        super().__init__(c);self.analog['prices']=nn.Identity()

    def output_ids(self):
        from lfc import vocab as V,status_wire
        return sorted({V.MASK,V.EMPTY,status_wire.DONE,*V.DIGITS,*V.Z60})

    def field(self,ids):
        from lfc import vocab as V
        return C.ReaderBlock.bit_encode(eq(ids[...,None],torch.tensor(V.LETTERS,device=ids.device)),4,1)

    def entry(self,x):
        from lfc import vocab as V
        ids,p,context=super().entry(x);crc,reset,hard,formed,mass,primary=context;idx,role=self.geometry(p);fixed=role[...,1];sp=role[...,2]
        cut=(fixed*eq(ids,V.GET)*idx).sum(-1,True);end=(fixed*eq(ids,V.EQ)*idx).sum(-1,True);m=cut-2;n=end-cut-1;r,c=coordinates(idx,n)
        z=ids-V.Z60.start;have=ge(z,0)*ge(59,z)*hard*formed;z=z*have+(1-have)*63
        # Incidence tests, NOT an index from converting a float to int. Invalid
        # positions contribute no valid value (including the left edge).
        def read(loc,role,val,missing=0):
            sel=eq(loc[...,None],idx[:,None,:])*role[:,None,:]
            return (sel @ (val-missing)[...,None]).squeeze(-1)+missing
        top=eq(r,1);left=eq(c,1);up=top*c+(1-top)*read(idx-n,sp,z,63);lf=left*r+(1-left)*read(idx-1,sp,z,63);axis=C.bit(top+left)
        di=axis*(r+c-2)+(1-axis)*read(idx-n-1,sp,z,63)
        lhs=read(r+1,fixed,ids);rhs=read(c+cut,fixed,ids);cost=price(up,lf,di,1-eq(lhs,rhs));ok=eq(cost,z)*have
        pred=torch.stack((up,lf,di),-1);idx6=torch.arange(64,device=x.device);prices=eq(pred[...,None],idx6)@ibits(idx6,6).to(x.dtype)
        return ids,p,(crc,reset,sp*(1-ok),sp*eq(idx,m*n-1),z,prices.flatten(-2))

    def local(self,p,ctx,seq,cols):return torch.cat((super().local(p,ctx,seq,cols),ctx[-1][seq,cols]),-1)

    def additional(self,ids,p,idx,role,context):
        from lfc import vocab as V
        _,_,bad,corner,z,_=context;fixed=role[...,1];numbers=torch.arange(64,device=idx.device);val=eq(z[...,None],numbers)@ibits(numbers,6).to(idx.dtype)
        return [(fixed*eq(idx,1),eq(ids,V.LETTERS[-1])[...,None]),(fixed*eq(ids,V.GET),p[...,:8]),(fixed*eq(ids,V.EQ),p[...,:8]),(bad,torch.ones_like(idx[...,None])),(corner,torch.cat((val,torch.ones_like(idx[...,None])),-1))]

    def feedforward(self,y):
        from lfc import vocab as V,status_wire
        fields,a,p=self.unbus(y);idx,role=self.geometry(p);cut=C.ReaderBlock.number(a[:,1,:8]);end=C.ReaderBlock.number(a[:,2,:8]);m=cut-2;n=end-cut-1;r,c=coordinates(idx,n);cols=self.offsets.flatten();sym=C.ReaderBlock.number(fields)
        # Two ordered byte selects on real post-O bit votes. Restored parents
        # are integer-valued only within their measured code cells.
        lhs=(sym*eq(cols,r[:,None]+1)).sum(-1);rhs=(sym*eq(cols,c[:,None]+cut[:,None])).sum(-1)
        pr=self.analog['prices'](y[:,self.D+36:self.D+54]-.5);u,l,d=C.ReaderBlock.number(C.clip(.5+4*pr).reshape(-1,3,6)).unbind(1);proposal=price(u,l,d,1-eq(lhs,rhs))
        corner=C.ReaderBlock.number(a[:,4,:6]);on_axis=eq(m*n,0);dist=on_axis*(m+n)+(1-on_axis)*(corner*a[:,4,6]+63*(1-a[:,4,6]));hi,lo=decimal2(dist);single=ge(9,dist);first=V.DIGITS.start+hi*(1-single)+lo*single;second=V.EMPTY*single+(V.DIGITS.start+lo)*(1-single)
        answer=first*(1-p[:,0])+second*p[:,0];known=ge(59,dist);answer=known*answer+(1-known)*V.MASK;valued=ge(59,proposal);scratch=valued*(proposal+V.Z60.start)+(1-valued)*V.MASK
        crc=C.bit(y[:,self.D+11:self.D+35]);alarm=C.bit(y[:,self.D+35]);active=a[:,0,0]*ge(m,0)*ge(n,0)*(1-alarm);ready=active*(1-a[:,3,0])*known
        code=role[:,2]*scratch+role[:,3]*answer;code=code*active+V.MASK*(1-active);main=eq((code*(1-role[:,0])+(V.EMPTY+(status_wire.DONE-V.EMPTY)*ready)*role[:,0])[:,None],self.outids);side=C.put(active*(1-role[:,0]),self.nibbles(crc).flatten(-2));return F.pad(self.mlp(torch.cat((main,side),-1)),(0,self.D-self.V))


def compile(ctx):
    out=lower(ctx,EditDistance,'editdist.cd1',['editdist'],2688,sealed=True);out['lanes']={'mass+pilot':[0,467],'position_pairs':[467,489],'post_O':[0,608],'local_address_crc_reset':[608,644],'parents':[644,662]};return out


def check(canvas):
    from .editdist import check as original_check
    return original_check(canvas)
