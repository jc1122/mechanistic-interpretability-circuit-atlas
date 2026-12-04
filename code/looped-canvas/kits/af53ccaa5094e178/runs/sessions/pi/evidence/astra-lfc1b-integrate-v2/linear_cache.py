"""Optional CPU evaluation cache for pure affine operations; NOT part of the block.

Never cache a tick, attention, norm, GELU, softmax, sampled tensor, observation
or DONE. Every public pass and route still runs. A hit copies the result of the
*original dense FP32 op*, on bit-identical entire operand, same sizes/strides,
weights and backend. No pruning, sparse GEMM, tolerance, row reordering or
state-based exit. Limit lifetime to one immutable eval-mode model per context.
"""
from collections import Counter, OrderedDict
from contextlib import contextmanager
from unittest.mock import patch
import torch
import torch.nn.functional as F

@contextmanager
def affine_cache(model,max_bytes=400<<20):
    if model.training or torch.get_num_threads()!=1 or any(p.requires_grad or p.dtype!=torch.float32 or p.device.type!='cpu' for p in model.parameters()):raise ValueError('only frozen one-thread native FP32')
    dense,mm=F.linear,torch.Tensor.__matmul__; params={id(v) for v in model.parameters()}; cache=OrderedDict(); stats=Counter();used=0
    def run(fn,x,w,b,mode):
        nonlocal used
        def actual():return fn(x,w,b) if mode=='affine' else fn(x,w)
        if id(w) not in params or not x.is_contiguous() or x.dtype!=torch.float32 or w.numel()<65536:return actual()
        key=(mode,id(w),w._version,id(b),None if b is None else b._version,tuple(x.shape),x.stride(),x.data_ptr()%64)
        old=cache.pop(key,None)
        if old is not None:
            if torch.equal(x.view(torch.int32),old[0].view(torch.int32)):
                stats['hits/'+mode]+=1;cache[key]=old;return old[1].clone()
            used-=old[2]
        stats['native/'+mode]+=1; y=actual();n=4*(x.numel()+y.numel())
        if n<=max_bytes:
            while used+n>max_bytes and cache:used-=cache.popitem(last=False)[1][2]
            cache[key]=x.clone(),y.clone(),n;used+=n
        return y
    with patch.object(F,'linear',lambda x,w,bias=None:run(dense,x,w,bias,'affine')),patch.object(torch.Tensor,'__matmul__',lambda x,w:run(mm,x,w,None,'feedback') if w is model.ends.embed.weight else mm(x,w)):
        yield stats

@torch.inference_mode()
def parity(model):
    """All output bits on a real table and ISA feedback/bypass before using the cache."""
    import numpy as np
    from lfc import gate,tasks,isa
    from lfc.stage1b import recovery as R
    stats=Counter();ticks=0
    for s,k,kw in [('s5_table','t4',{}),('isa','s2',dict(isa_config=isa.Config(length=16,registers=6,max_steps=16,isa_ops='v2')))]:
        b=tasks.make_batch(s,2,max_len=256,rng=np.random.default_rng(42),bin_weights={k:1},**kw);x,z,_=gate.tensors(b,model.config,'cpu');w=R.Wire(model,x,z)
        for skip in (False,True):
            rt=list(w.routes(6,1)); a=w.x0; references=[]
            for r in rt:
                a,l=w.tick(a,r,skip=skip);references.append((a,l))
            with affine_cache(model) as record:
                c=w.x0
                for r,(a,l) in zip(rt,references,strict=True):
                    c,y=w.tick(c,r,skip=skip)
                    if not torch.equal(c.view(torch.int32),a.view(torch.int32)) or not torch.equal(l.view(torch.int32),y.view(torch.int32)):raise RuntimeError('cached vs native FP32 mismatch')
                    ticks+=1
            stats.update(record)
    if not any(n for k,n in stats.items() if k.startswith('hits/')):raise RuntimeError('parity tested no actual cache reuse')
    return dict(compared=ticks,operations=dict(stats))
