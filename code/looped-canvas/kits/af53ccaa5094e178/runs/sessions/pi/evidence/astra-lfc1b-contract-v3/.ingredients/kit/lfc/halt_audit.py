"""Runner-only row-paired witnesses. The gate verdict is gate.g1_skills(), not this counter.
Same example and route seeds as the official reads. Legacy OOD is a separate supplement.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from . import bench, checkpoint, gate, isa, isa_eval, mixture, tasks, vocab
from .handbuilt.single import core
from .handbuilt.single.general import TASKS
from .handbuilt.single.run import summary
from .measure import SkillReadout as Full
from .row_exit import SkillReadout as Exit
from .trainer import tensors
from unittest.mock import patch


def cases(model, a, clock):
    n = a.rows_per_bin
    for task in TASKS:
        if task == 'isa':
            continue
        for split in ('val', 'ood'):
            src = mixture.Source(vocab,tasks,None,split)
            for i,(name,b,_) in enumerate(gate.val_bins(src,task,a.max_len,n)):
                offset = n*len(tasks.bin_lengths(task)) if split == 'ood' and task in tasks.LANG_TASKS else 0
                yield f'{task}/{split}/{name}', task, b, clock.reads(tasks.pass_need(task,name)), a.seed+offset+i*n, 1
    trained = isa.trained_config(model.train_streams)
    fit = next(s for s in reversed(model.train_streams) if 'isa' in s)
    settle = fit.get('isa_settle',0)
    for tag in ('v1','v2'):
        cfg = replace(trained,isa_ops=tag)
        for split in ('val','ood'):
            for steps,length in cfg.sizes(split):
                spec = tasks.isa_bin(steps,length,cfg.registers,tag)
                seed = bench.split_seed(f'isa/v2/{steps}' if tag=='v2' else f'isa/{steps}',split)
                batch = tasks.make_batch('isa',n,rng=np.random.default_rng(seed),split=split,max_len=spec.length,
                                         bin_weights={spec.name:1},isa_config=cfg,isa_trace=True)
                yield f'isa/{tag}/{split}/s{steps}', f'isa/{tag}', batch, clock.reads(steps*clock.isa_clock,settle), a.seed, 1
    for task,(steps,regs) in isa_eval.RECAST.items():
        name = f'recast/{task}'
        yield (name, name, isa_eval.recast_batch(task,n,replace(trained,isa_ops='v1'),a.max_len),
               clock.reads(steps*clock.isa_clock,settle), a.seed, len(regs))


def describe(hist):
    n = hist.total()
    cumulative = 0
    for k in sorted(hist):
        cumulative += hist[k]
        if 100*cumulative >= 95*n:
            break
    return dict(rows=n,mean=sum(p*c for p,c in hist.items())/n,p95=k,histogram=dict(sorted(hist.items())))


def flags(a):
    return ['--checkpoint',str(a.net),'--g1-skills','--g1-bars',str(a.bars),'--tasks',','.join(TASKS),
            '--rows-per-bin',str(a.rows),'--batch-size',str(a.batch),'--seed',str(a.seed),'--device',a.device,
            '--eval-stable-k',str(a.k)]


def stock(model, opts, dst):
    rep = gate.g1_skills(model, opts)
    class Skip(Exit):
        def __init__(self, m, a, **kw):
            super().__init__(m,a,**(kw | {'bypass':True}))
    from copy import copy
    sub = copy(opts); sub.tasks = [t for t in TASKS if t != 'isa']
    with patch.object(gate, 'SkillReadout', Skip):
        skip = gate.g1_skills(model,sub)
    for name,obj in [('gate',rep),('parsing-bypass',skip)]:
        (dst/f'{name}.json').write_text(json.dumps(obj,allow_nan=False))
    bins = summary(rep, skip)
    return dict(status=rep['status'],bins=len(bins),below_perfect=[k for k,r in bins.items() if min(r['room'],r['hold'])<1.],
                bypass_pass=[k for k,r in bins.items() if r['bypass_max']>=.995])


def hypothetical(ref, wr, k):
    p,b,_ = ref.shape
    stops = np.full(b,p+1); streak = np.zeros(b,int)
    for j in range(1,p):
        streak = np.where(((ref[j]==ref[j-1]) | ~wr).all(-1),streak+1,0)
        stops = np.where((stops>p) & (streak>=k),j+1,stops)
    return stops


@torch.inference_mode()
def audit(a):
    opts = core.g1_args(flags(a))
    model = checkpoint.load(a.net, device=a.device)
    clock = gate.ReadClock.resolve(opts,model.train_streams)
    if clock.margin!=4 or clock.isa_clock!=4:
        raise ValueError(f'wrong stage-1 gate clock: {clock}')
    dst = a.out
    dst.mkdir(parents=True,exist_ok=False)
    verdict = stock(model,opts,dst)
    print('stock',json.dumps(verdict),flush=True)
    failed = verdict['status']!='PASS' or bool(verdict['bypass_pass']) or len(verdict['below_perfect'])>0
    hist = defaultdict(Counter)
    bins = {}
    for name,skill,b,reads,seed,queries in cases(model,opts,clock):
        room,hold = reads
        row = dict(n=len(b['tokens']),queries=queries,read_passes=reads)
        for bypass in (False,True):
            kw = dict(passes=hold,compact=True,bypass=bypass)
            ref, run = Full(model,opts,**kw), Exit(model,opts,**kw)
            counts = Counter(); examples = []
            for i in range(0,len(b['tokens']),a.batch):
                part = {k:b[k][i:i+a.batch] for k in ('tokens','kind','target')}
                data = tensors(part,model.config,a.device)
                ids = ref.predictions(data,seed+i)
                actual = run.predictions(data,seed+i)
                ans, wr = part['kind']==3, part['kind']>=2
                stop = run.last_stop.cpu().numpy()
                for key,r in [('room',room),('hold',hold)]:
                    bad = ((ids[r-1]!=actual[r-1]) & ans).any(-1)
                    counts['id_diff_'+key]+=int(bad.sum())
                    examples.extend((key,int(i+j)) for j in np.flatnonzero(bad)[:2] if len(examples)<4)
                    wrong = ((actual[r-1]!=part['target']) & ans).any(-1)
                    counts['wrong_'+key]+=int(wrong.sum())
                    if not bypass:
                        hist[skill,key].update(np.maximum(r-stop,0).tolist())
                if not bypass:
                    # Reject a lucky endpoint: also inspect every subsequent FULL-depth answer.
                    changed = ((ids != actual) & ans[None]).any(-1)
                    counts['answer_trajectory_diff']+=int(changed.any(0).sum())
                    for k in (1,2):
                        hk = hypothetical(ids,wr,k)
                        at = np.minimum(hk,hold)-1
                        delta = ((ids[at,np.arange(len(hk))] != ids[-1]) & ans).any(-1)
                        counts[f'offline_k{k}_wrong_vs_full']+=int(delta.sum())
                    counts['halt_by_room']+=int((stop<=room).sum())
            row['bypass' if bypass else 'normal'] = {**counts,'examples':examples}
            if bypass:
                failed |= any(1-counts['wrong_'+t]/row['n'] >= .995 for t in ('room','hold'))
            else:
                failed |= bool(counts['answer_trajectory_diff'] or counts['wrong_room'] or counts['wrong_hold'])
            failed |= bool(counts['id_diff_room'] or counts['id_diff_hold'])
        bins[name] = row
        print(name,json.dumps(row),flush=True)
    report = dict(gate=verdict,k=a.k,seed=a.seed,rows=a.rows,bins=bins,
                  saved={f'{s}@{t}':describe(h) for (s,t),h in hist.items()},ok=not failed and len(bins)==204)
    (dst/'paired.json').write_text(json.dumps(report,indent=1,allow_nan=False))
    if not report['ok']:
        raise SystemExit(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('net',type=Path); p.add_argument('bars',type=Path); p.add_argument('out',type=Path)
    p.add_argument('--k',type=int,required=True,choices=(1,2)); p.add_argument('--rows',type=int,required=True,choices=(256,1024))
    p.add_argument('--batch',type=int,default=32); p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    audit(p.parse_args())


if __name__ == '__main__': main()
