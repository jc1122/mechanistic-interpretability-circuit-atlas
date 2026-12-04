"""Supplement (not a v3 bar): gate.G1 historically selects *val only* on its legacy parsers.
Use the same generator, SkillReadout, unhalted budgets, pairs and whole-answer scorer on their OOD bins.
"""
from types import SimpleNamespace
import numpy as np

from ... import gate, mixture, skills, tasks, vocab
from ...measure import SkillReadout
from ...trainer import tensors


def score(model, names, rows, seed=1, batch_size=16):
    out = {}
    source = mixture.Source(vocab, tasks, None, 'ood')
    args = SimpleNamespace(route_ensemble=1, eval_temperature=1.)
    for task in names:
        if task not in gate.LEGACY_PARSING:
            continue
        for b, (key, batch, _) in enumerate(gate.val_bins(source, task, 256, rows)):
            need = tasks.pass_need(task, key)
            result = {}
            for skip in (False, True):
                probe = SkillReadout(model, args, passes=4*need, compact=True, bypass=skip)
                hits = np.zeros(4*need, np.int64)
                for i in range(0, rows, batch_size):
                    part = {k: batch[k][i:i+batch_size] for k in ('tokens', 'kind', 'target')}
                    pred = probe.predictions(tensors(part, model.config, 'cpu'), seed+b*rows+i)
                    hits += skills.whole_answers(pred == part['target'], part['kind']).sum(-1)
                rates = hits/rows
                if skip:
                    result['bypass_max'] = float(rates.max())
                else:
                    last_wrong = np.flatnonzero(hits != rows)
                    result.update(n=rows, need=need, at_need=rates[need-1], room_pass=2*need, room=rates[2*need-1],
                                  hold_pass=4*need, hold=rates[-1], exact_from=int(last_wrong[-1])+2 if
                                  len(last_wrong) and last_wrong[-1]+1 < len(hits) else (None if len(last_wrong) else 1))
            out[f'{task}/ood/{key}'] = result
    return out
