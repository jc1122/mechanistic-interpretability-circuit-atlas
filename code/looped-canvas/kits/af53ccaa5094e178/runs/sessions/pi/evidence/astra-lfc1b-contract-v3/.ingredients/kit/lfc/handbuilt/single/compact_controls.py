"""Runner supplement to the UNMODIFIED official gate. All 69 legacy OOD bins, same clock/bypass."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import core
from .run import bypassed, summary
from .general import TASKS
from ... import checkpoint as ck, gate, mixture, skills, tasks, vocab
from ...measure import SkillReadout
from ...trainer import tensors


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path); p.add_argument('bars', type=Path); p.add_argument('normal', type=Path)
    p.add_argument('out', type=Path); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--batch-size', type=int, default=32); p.add_argument('--device', default='cuda')
    p.add_argument('--rows', type=int, required=True, choices=(256,1024))
    b = p.parse_args(); n=b.rows
    rep = json.loads(b.normal.read_text())
    assert rep['rows_per_bin']==n and rep['seed']==b.seed and rep['batch_size']==b.batch_size
    mod = ck.load(b.checkpoint, b.device)
    names = [name for name in TASKS if name != 'isa']
    args = core.g1_args(['--checkpoint', str(b.checkpoint), '--g1-skills', '--tasks', ','.join(names),
                         '--rows-per-bin',str(n),'--g1-bars',str(b.bars),'--seed',str(b.seed),
                         '--device',b.device,'--batch-size',str(b.batch_size)])
    skip = gate.g1_skills(bypassed(mod), args)
    (b.out/f'skip-{b.seed}.json').write_text(json.dumps(skip))
    official = summary({**rep,'tasks': {k:v for k,v in rep['tasks'].items() if k in TASKS}},skip)
    ood = {}; src = mixture.Source(vocab,tasks,None,'ood')
    for task in gate.LEGACY_PARSING:
        for i,(name, batch,_) in enumerate(gate.val_bins(src,task,256,n)):
            need=tasks.pass_need(task,name); row=dict(n=n,need=need); ood[f'{task}/ood/{name}']=row
            for off in (False,True):
                probe = SkillReadout(mod,args,passes=4*need,compact=True,bypass=off)
                hits = np.zeros(4*need,np.int64)
                for j in range(0,n,b.batch_size):
                    part={k:batch[k][j:j+b.batch_size] for k in ('tokens','kind','target')}
                    pred=probe.predictions(tensors(part,mod.config,b.device),b.seed+i*n+j)
                    hits+=skills.whole_answers(pred==part['target'],part['kind']).sum(-1)
                if off: row['bypass_max']=float(hits.max()/n)
                else: row.update(room=float(hits[2*need-1]/n),hold=float(hits[-1]/n),
                                 errors_by_pass=(n-hits).tolist())
    assert len(official)==135 and len(ood)==69 and all(d['n']==n for d in [*official.values(),*ood.values()])
    both={**{'official/'+k:v for k,v in official.items()},**ood}
    below={k:[int(round(n*(1-r[x]))) for x in ('room','hold')] for k,r in both.items() if min(r['room'],r['hold'])<1.}
    ok=(rep['status']=='PASS' and min(min(r['room'],r['hold']) for r in both.values())>=.995
        and all(r['bypass_max']<.995 for r in both.values()))
    out=dict(official=official,ood=ood,stock_status=rep['status'],all_bins_pass=ok,below_perfect=below)
    (b.out/f'controls-{b.seed}.json').write_text(json.dumps(out,indent=1))
    a=[*official.values(),*ood.values()]; print(rep['status'],len(official),len(ood), 'min 2x/4x, max skip:',
                                                 min(r['room'] for r in a),min(r['hold'] for r in a),max(r['bypass_max'] for r in a))
    if not ok: raise SystemExit(2)


if __name__=='__main__': main()
