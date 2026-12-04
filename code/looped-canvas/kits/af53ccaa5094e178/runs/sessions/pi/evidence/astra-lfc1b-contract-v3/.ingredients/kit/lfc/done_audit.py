"""Score the UNHALTED written status through the full budget. A first lucky answer is not final.
Both precision and recall count rows (not slots or repeated held events). Recast's G1 still counts
whole multi-query problems. Force neither the marker nor the automatic exit during the proof.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, gate, vocab
from .halt_audit import cases, flags, stock
from .handbuilt.single import core
from .handbuilt.single.general_done import PARENT, digest
from .measure import SkillReadout as Full
from .row_exit import SkillReadout
from .status_wire import DONE
from .trainer import tensors


def marker_counts(ids, original_kind, target, room):
    if ids.shape[2] != 1+target.shape[1]: raise ValueError('missing status lane')
    marks, ans = ids[:,:,0], original_kind == 3
    good = ((ids[:,:,1:]==target) | ~ans).all(-1)
    fired = marks == DONE
    past = np.logical_or.accumulate(fired)
    bad = (past & ~good).any(0)
    retract = (past & ~fired).any(0)
    at_room = fired[:room].any(0)
    n = len(original_kind)
    return Counter(rows=n,fired=int(past[-1].sum()),early=int(bad.sum()),by_room=int(at_room.sum()),
                   retract=int(retract.sum()),illegal=int(((marks!=vocab.EMPTY)&~fired).any(0).sum()),
                   wrong_room=int((~good[room-1]).sum()),wrong_hold=int((~good[-1]).sum())), bad


@torch.inference_mode()
def audit(a):
    if digest(a.base)!=PARENT or digest(a.net)!=a.sha:
        raise ValueError('wrong frozen artifact')
    opts = core.g1_args(flags(a)); base=checkpoint.load(a.base,device=a.device); m=checkpoint.load(a.net,device=a.device)
    if not m.config.done_slot or opts.eval_use_done or opts.eval_stable_k: raise ValueError('must observe the unhalted status generator')
    clock=gate.ReadClock.resolve(opts,m.train_streams)
    if clock.margin!=4 or clock.isa_clock!=4: raise ValueError('not the stage-1 clock')
    a.out.mkdir(parents=True,exist_ok=False)
    verdict=stock(m,opts,a.out); print('stock',json.dumps(verdict),flush=True)
    sums=defaultdict(Counter); records={}
    for key,skill,b,reads,seed,queries in cases(m,opts,clock):
        room,hold=reads
        record=dict(reads=reads,queries=queries); wrong_rows=[]
        for bypass in (False,True):
            c=Counter(); kw=dict(passes=hold,compact=True,bypass=bypass)
            ref, probe=Full(base,opts,**kw),SkillReadout(m,opts,**kw)
            for i in range(0,len(b['tokens']),a.batch):
                part={k:b[k][i:i+a.batch] for k in ('tokens','kind','target')}
                data=tensors(part,m.config,a.device); ans=part['kind']==3
                old=ref.predictions(data,seed+i)
                ids=probe.wire_predictions(data,seed+i)
                metrics,early=marker_counts(ids,part['kind'],part['target'],room)
                c.update(metrics)
                for name,p in [('room',room),('hold',hold)]:
                    c['vs_parent_'+name]+=int(((ids[p-1,:,1:]!=old[p-1]) & ans).any(1).sum())
                if not bypass and early.any() and len(wrong_rows)<4:
                    wrong_rows.extend([i+int(j) for j in np.flatnonzero(early)[:2]])
            record['bypass' if bypass else 'normal']=dict(c)
            if not bypass: sums[skill].update(c)
        record['early_examples']=wrong_rows
        records[key]=record
        print(key,json.dumps(record),flush=True)
    all_rows=sum(sums.values(),Counter()); s=all_rows
    precision=(s['fired']-s['early'])/s['fired'] if s['fired'] else None
    # Do not silently use a bin average or exclude rows that never fired.
    ok=(len(records)==204 and verdict['status']=='PASS' and not verdict['bypass_pass'] and not verdict['below_perfect']
        and precision==1. and s['by_room']==s['rows'] and not any(s[f] for f in ('retract','illegal','wrong_room','wrong_hold','vs_parent_hold','vs_parent_room'))
        and all(r['bypass']['wrong_room']/r['bypass']['rows']>.005 and r['bypass']['wrong_hold']/r['bypass']['rows']>.005
                and not (r['bypass']['fired'] or r['bypass']['vs_parent_room'] or r['bypass']['vs_parent_hold']) for r in records.values()))
    report=dict(ok=ok,gate=verdict,parent=PARENT,sha256=a.sha,seed=a.seed,rows_per_bin=a.rows,
                normal=all_rows,precision=precision,recall_by_room=s['by_room']/s['rows'],per_skill=sums,bins=records)
    (a.out/'done.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    if not ok: raise SystemExit(2)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('base',type=Path); p.add_argument('net',type=Path)
    p.add_argument('sha'); p.add_argument('bars',type=Path); p.add_argument('out',type=Path); p.add_argument('--seed',type=int,required=True)
    p.add_argument('--rows',type=int,required=True,choices=(256,1024));p.add_argument('--batch',type=int,default=32)
    p.add_argument('--device',default='cuda');a=p.parse_args();a.k=0; audit(a)


if __name__=='__main__': main()
