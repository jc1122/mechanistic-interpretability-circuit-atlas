"""Blank-only G1 v4. Do NOT judge a new scratch ABI by the old C5 microtrace.
Stock macro/cuts + paired whole-answer counts on the 135 official and 69 supplement bins.
Use run.py g1. Recovery/readiness are separate, mandatory gates.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .. import gate, isa, isa_eval, mixture, skills, tasks, vocab
from ..compact_done_gate import expected_keys
from ..handbuilt.single import core
from ..handbuilt.single.run import bypassed
from ..stage2 import gate2
from .recovery import load


@torch.inference_mode()
def read(model, opts):
    n = opts.rows_per_bin
    cfg = isa.trained_config(model.train_streams)
    if (cfg.length,cfg.registers,cfg.min_steps,cfg.max_steps) != (16,6,1,16):
        raise ValueError('not the certified ISA panel')
    parsers = (*gate.LEGACY_PARSING,*tasks.LANG_TASKS)
    rep = gate.g1_skills(model,opts)
    saved = opts.tasks
    try:
        opts.tasks = list(parsers)  # ISA v1/v2/recasts already include their full paired bypass
        skip = gate.g1_skills(bypassed(model),opts)['tasks']
    finally:
        opts.tasks = saved
    bins = {}
    def add(key,normal,bypass,reads):
        data = {}
        for name,r in [('normal',normal),('skip',bypass)]:
            if (r['n'] != n or len(r['exact_by_pass']) != reads[1]
                    or (r['room']['exact_pass'],r['exact_pass']) != reads):
                raise ValueError(f'{key}: short/unpaired blank read')
            data[name] = [round(r['room']['exact']*n), r['exact_count']]
        if key in bins:
            raise ValueError('duplicate cell '+key)
        bins[key] = dict(n=n,reads=reads,**data)

    clock = gate.ReadClock(4,4,True)
    for t in parsers:
        for b,r in rep['tasks'][t]['by_bin'].items():
            name = b if t in tasks.LANG_TASKS else f'val/{b}'
            add(f'{t}/{name}',r,skip[t]['by_bin'][b],clock.reads(tasks.pass_need(t,b)))
    isa_rep = rep['tasks']['isa']
    for version,v in [('v1',isa_rep),('v2',isa_rep['v2'])]:
        for s in ('val','ood'):
            for b,r in v[s]['by_steps'].items():
                add(f'isa/{version}/{s}/s{b}',r,r['bypass'],clock.reads(4*int(b)))
    for b,r in isa_rep['recast'].items():
        add(f'recast/{b}',r,r['bypass'],clock.reads(4*isa_eval.RECAST[b][0]))
    if len(bins) != 135:
        raise ValueError('incomplete stock G1')
    source = mixture.Source(vocab,tasks,None,'ood')
    for t in gate.LEGACY_PARSING:
        for j,(b,batch,_) in enumerate(gate.val_bins(source,t,256,n)):
            reads = clock.reads(tasks.pass_need(t,b)); curves = []
            for off in (False,True):
                probe = gate.SkillReadout(model,opts,compact=True,passes=reads[-1],bypass=off)
                hits = np.zeros(reads[-1],np.int64)
                for i in range(0,n,opts.batch_size):
                    part = {k:batch[k][i:i+opts.batch_size] for k in ('tokens','kind','target')}
                    pred = probe.predictions(gate.tensors(part,model.config,opts.device),opts.seed+j*n+i)
                    hits += skills.whole_answers(pred == part['target'],part['kind']).sum(-1)
                curves.append(skills.mark_reads(skills.exact_curve(hits,n),reads))
            add(f'{t}/ood/{b}',*curves,reads)
    if set(bins) != expected_keys(cfg):
        raise ValueError('incomplete blank panel')
    ok = rep['status'] == 'PASS' and all(min(b['normal']) == n and max(b['skip']) < .995*n for b in bins.values())
    return dict(observed_ok=ok, stock=rep['status'], checks=rep['checks'], bins=bins,
                chase_hops={k:{'normal':r,'skip':skip['chase']['by_hop'][k]} for k,r in rep['tasks']['chase']['by_hop'].items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--sha',required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--g1-bars',type=Path,required=True)
    p.add_argument('--rows',type=int,choices=(256,1024),default=1024)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--batch-size',type=int,default=32)
    a = p.parse_args(argv)
    v4 = '22279dc20858fb5fbf75a9263240d7c587604ba0ca8ee5417d7679789f5115f6'
    if a.out.exists() or gate2.digest(a.checkpoint) != a.sha or gate2.digest(a.g1_bars) != v4:
        raise ValueError('stale output, net or bars')
    m = load(a.checkpoint,a.device)
    if a.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    seeds = {}
    for seed in (1,2):
        opts = core.g1_args(['--checkpoint',str(a.checkpoint),'--g1-skills','--g1-bars',str(a.g1_bars),'--seed',str(seed),
              '--rows-per-bin',str(a.rows),'--batch-size',str(a.batch_size),'--device',a.device,
              '--depth-margin','4','--isa-clock','4','--isa-extra-passes','0','--answer-from','feasible'])
        seeds[seed] = read(m,opts)
    ok = all(r['observed_ok'] for r in seeds.values())
    with a.out.open('x') as out:
        json.dump(dict(ok=ok,deciding=a.rows>=1024,file_sha256=a.sha,bars_sha256=v4,seeds=seeds),out,allow_nan=False)
    return 0 if ok else 2
