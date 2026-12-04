"""Typed first return in code units; standalone post-pack (see countsort_cd).
H0..9 each fetch FOUR fixed positions into separate 3-bit lanes (1,2=open
of type 0,1; 3,4=close of type 0,1; zero=absent). H10 reads immutable
DYCK at index 1; H11 vetoes scratchful inputs. All have a unit pilot.
D192, paired 18+22 token/position entry, 11 local post-O bits, 13 symbol
GELUs. Compare prefix midpoint levels of restored steps, not differences
of almost equal softmax masses. Direction and type select candidates;
a prefix/suffix zero-test takes the FIRST in that direction. Prefix scans,
40 comparisons per output and decimal rendering are serial sublayers,
not extra recurrent passes. One post-tick permission on the public typed
well-formed, scratchless geometry; not a Dyck membership classifier.
No off-task executors, writable cursor, oracle endpoint or old-HL test.
"""
import torch
from . import contract as C
from .countsort_cd import FieldBank,eq,ge,decimal2,lower


class Dyck(FieldBank):
    start=2;ng=10;group=4;nbit=3;extras=2

    def field(self,ids):
        from lfc import vocab as V
        alphabet=torch.tensor((*V.OPENS,*V.CLOSES),device=ids.device)
        return C.ReaderBlock.bit_encode(eq(ids[...,None],alphabet),3,1)

    def additional(self,ids,p,idx,role,context):
        from lfc import vocab as V
        return [(role[...,1]*eq(idx,1),eq(ids,V.DYCK)[...,None]),(role[...,2],role[...,2:3])]

    def feedforward(self,y):
        from lfc import vocab as V
        bits,a,p=self.unbus(y);idx,role=self.geometry(p);f=C.ReaderBlock.number(bits);ord=self.offsets.flatten()-2
        up=eq(f,1)+eq(f,2);down=eq(f,3)+eq(f,4);step=up-down;level=2*step.cumsum(-1)-step
        site=C.ReaderBlock.number(p[:,1:9]);own=eq(ord,site[:,None]);item=(own*f).sum(-1);direc=(own*step).sum(-1);h=(own*level).sum(-1)
        side=ge(direc[:,None]*(ord-site[:,None]),1);typed=eq(f,item[:,None]+2*direc[:,None]);good=side*typed*eq(level,h[:,None])
        pre=good.cumsum(-1);before=pre-good;after=pre[:,-1:]-pre;first=good*eq((before*(1+direc[:,None])+after*(1-direc[:,None]))/2,0)
        partner=(first*ord).sum(-1);hi,lo=decimal2(partner);active=a[:,0,0]*(1-a[:,1,0]);return self.emit(V.DIGITS.start+hi*(1-p[:,0])+lo*p[:,0],role,active)


def compile(ctx):return lower(ctx,Dyck,'dyck.cd1',['dyck'],768)


def check(canvas):
    from .dyck import check as original_check
    return original_check(canvas)
