"""Runner CPU only: source pin -> ordinary safetensors -> reload -> independent ABI witnesses.
Not a GPU gate. Keep the model on the artifact host; only the receipts travel back.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import checkpoint
from .handbuilt.single import compact_build, compact_done as D, compact_trace
from .test_compact_done import CompactDone


def intervals(ids):
    a=np.flatnonzero(ids); return [[int(v[0]),int(v[-1])] for v in np.split(a,np.flatnonzero(np.diff(a)>1)+1) if len(v)]


def inventory(m):
    # Exact equality of stored fp32 coefficients, not a closeness test or a quantization arm.
    out={}
    for key,v in m.state_dict().items():
        x=v.detach().cpu().numpy()
        if x.ndim!=2: continue
        peak=abs(x).max(1); zero=peak==0; exact=((x==0)|(abs(x)==peak[:,None])).all(1)&~zero
        out[key]=dict(rows=len(x),zero_n=int(zero.sum()),nonzero_exact_n=int(exact.sum()),mixed_n=int((~(zero|exact)).sum()),
                      zero_rows_inclusive=intervals(zero),nonzero_exact_rows_inclusive=intervals(exact))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('parent',type=Path); p.add_argument('out',type=Path)
    a=p.parse_args(); start=time.monotonic(); torch.set_num_threads(1)
    if compact_build.digest(a.parent)!=D.PARENT: raise ValueError('bad C5 parent SHA')
    dst=a.out/'C5-done-d384.safetensors'; a.out.mkdir(exist_ok=True,parents=True)
    for f in (dst,a.out/'cpu.json',a.out/'build.json'):
        if f.exists(): raise FileExistsError(f)
    dump=lambda name,x:(a.out/name).write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
    parent=checkpoint.load(a.parent); dump('c5-rows.json',dict(sha256=D.PARENT,weights=inventory(parent)))
    profiles=D.inherit_c5(parent); model=D.build(profiles); r=compact_build.save_checked(model,parent,dst)
    r.update(parent_sha256=D.PARENT,usage=model.usage,inherited_margins=profiles['margins']); dump('build.json',r)
    m=checkpoint.load(dst); tr=compact_trace.trace(m,'cpu',2,share_scan=True,latch_query=True,merge_string=True)
    dump('trace.json',tr); tests={}
    # Distinguish the old immutable H2 expectation from its C5 full-canvas replacement.
    chk=CompactDone(); chk.m=m
    for name in ('test_one_unfinished_and_aliases','test_last_transitions','test_unhalted_trace_and_consumption'):
        try: getattr(chk,name)()
        except AssertionError as e: tests[name]=str(e) or 'FAILED'
        else: tests[name]='PASS'
    # Run the *unmodified* H2 by-room assertion too. A negative is kept, not relabeled a pass.
    from .test_done_slot import DoneSlot
    try: DoneSlot.test_unhalted_trace_and_consumption(chk)
    except AssertionError as e: legacy=str(e) or 'FAILED'
    else: legacy='PASS'
    reads=sum(x['slot_reads'] for x in tr.values()); bad=sum(x['bad_cells'] for x in tr.values())
    sreads=sum(x['status_reads'] for x in tr.values()); sbad=sum(x['status_bad'] for x in tr.values())
    ok=len(tr)==18 and reads==40632 and not (bad or sbad) and all(t=='PASS' for t in tests.values())
    data=dict(canvas_ok=ok,unchanged_h2_by_room=legacy,all_requested_assertions_ok=ok and legacy=='PASS',
              parent_sha256=D.PARENT,sha256=r['sha256'],tests=tests,bins=len(tr),slot_reads=reads,bad_cells=bad,
              status_reads=sreads,status_bad=sbad,wall_s=time.monotonic()-start)
    dump('cpu.json',data); print(json.dumps(data),flush=True)
    if not ok: raise SystemExit(2)


if __name__=='__main__': main()
