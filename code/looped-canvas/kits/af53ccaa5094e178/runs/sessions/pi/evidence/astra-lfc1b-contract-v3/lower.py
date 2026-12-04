"""Optional CPU lowering of PublicFold.step (not a model artifact).
Trace the SAME static arithmetic with symbolic float tensors, emit a small C
kernel. Fixed-address selects, no runtime ID/transition table or PC indexing.
No gold, masks, generator, callbacks to any other skill, file-state or labels.
Every gate runs 640 times even when the evaluator knows a row has been held.
Scratch and temporary compiler products stay under PROBE_OUT on the worker.
"""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
import torch


class Wire:
    __array_priority__=1000
    def __init__(self,g,z):self.g=g;self.z=np.atleast_1d(np.asarray(z,dtype=object))
    @property
    def shape(self):return self.z.shape
    def __getitem__(self,k):return Wire(self.g,self.z[k])
    @staticmethod
    def zexpr(v):return v.z if isinstance(v,Wire) else str(float(v))+'f'
    def bind(self,*args,fmt):
        def one(*zs):return self.g.emit(fmt.format(*zs))
        return Wire(self.g,np.frompyfunc(one,len(args),1)(*[Wire.zexpr(v) for v in args]))
    def __add__(self,v):return self.bind(self,v,fmt='({}+{})')
    def __sub__(self,v):return self.bind(self,v,fmt='({}-{})')
    def __rsub__(self,v):return self.bind(v,self,fmt='({}-{})')
    def __mul__(self,v):return self.bind(self,v,fmt='({}*{})')
    __rmul__=__mul__;__radd__=__add__
    def abs(self):return self.bind(self,fmt='fabsf({})')
    def clamp(self,a,b):return self.bind(self,a,b,fmt='fminf(fmaxf({},{}),{})')


class Graph:
    def __init__(self):self.body=[];self.cache={}
    def emit(self,text):
        if text in self.cache:return self.cache[text]
        label=f'z{len(self.body)}';self.body.append(f'const float {label}={text};');self.cache[text]=label;return label
    def inputs(self,fmt,js):return Wire(self,[fmt%j for j in js])


def source(root,full):
    g=Graph();c=lambda n:Wire(g,[str(float(v))+'f' for v in n]);cat=lambda v,k:Wire(g,np.concatenate([a.z for a in v],k))
    offsets=[(0,6),(6,16),(16,17),(17,18),(18,19),(19,20)]
    state=[g.inputs('s[%d]',range(a,b)) for a,b in offsets];rom=[g.inputs('in[%d]',range(i,192,3)) for i in range(3)]
    step,halt=root.step(rom,state,Wire(g,'gain'),[c(range(k)) for k in (64,6,10)]+[c(root.opcodes.tolist())],cat)
    write='\n'.join('s[%d]=%s;'%(i,x) for i,x in enumerate(cat([*step,halt],-1).z));depth=root.DEPTH if full else 1
    return '''#include <math.h>
#include <string.h>
#include <stddef.h>
void fold%s(const float *all, float gain, float *out, size_t n) {
 for (size_t r=0;r<n;r++){
  const float *in=all+208*r; float s[21]; memcpy(s,in+192,16*sizeof(float));
  s[16]=s[17]=-1.f; s[18]=s[19]=s[20]=0.f;
  for(int t=0;t<%d;t++){
%s
%s
  } memcpy(out+r*21,s,sizeof(s));
 }
}
'''%('' if full else '1',depth,'\n'.join(g.body),write)


_LIBS=[]
def install(out):
    from lfc.stage1b.rules.contract import PublicFold
    assert not hasattr(torch.ops.lfc1b_reader3,'public_fold_v1')
    root=PublicFold().eval();c=out/'lower.c';so=out/'lower.so';src=source(root,True)+source(root,False);c.write_text(src)
    subprocess.run(['cc','-shared','-fPIC','-O2','-fno-fast-math','-ffp-contract=off','-o',str(so),str(c),'-lm'],check=True)
    lib=ctypes.CDLL(str(so.resolve()));ptr=ctypes.c_void_p
    for f in (lib.fold,lib.fold1):f.argtypes=[ptr,ctypes.c_float,ptr,ctypes.c_size_t];f.restype=None
    def go(x,g,full=True):
        assert x.ndim==2 and x.shape[1]==208 and x.device.type=='cpu' and x.dtype==torch.float32 and len(g)==1
        src=x.contiguous();dst=src.new_empty(len(x),21);(lib.fold if full else lib.fold1)(src.data_ptr(),float(g.detach()[0]),dst.data_ptr(),len(x));return dst
    reg=torch.library.Library('lfc1b_reader3','DEF');reg.define('public_fold_v1(Tensor x, Tensor gain) -> Tensor');reg.impl('public_fold_v1',go,'CPU');_LIBS.extend([lib,reg])
    # Fractional as well as clean rows; wrong compiler or operator must fail closed.
    gen=torch.Generator().manual_seed(19651203)
    with torch.inference_mode():
        data=torch.rand(13,208,generator=gen)*7
        assert torch.equal(root.eager(data,1),go(data,root.contrast,False))
        # Distinct bounded instruction operands exercise the fixed-depth
        # graph on CPU, not just its dead/empty trace. No source model inputs.
        data=torch.randint(1,11,(8,208),generator=gen).float();data[:,:192:3]=torch.randint(11,19,(8,64),generator=gen).float();data[:,189]=18
        gold=root.eager(data);got=go(data,root.contrast);assert torch.equal(got,gold),(got-gold).abs().max()
    # Do not transfer a binary or mistake it for a model/state artifact.
    # The loaded temporary library on this worker survives unlink on Linux.
    so.unlink()
    import hashlib
    return dict(graph_sha=hashlib.sha256(src.encode()).hexdigest(),parity_one=13,parity_full=8,depth=root.DEPTH,root_ops=len(src.splitlines())//2)
