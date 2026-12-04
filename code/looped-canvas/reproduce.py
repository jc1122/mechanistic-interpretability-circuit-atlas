"""One stock blank row per skill, same-input same-clock bank bypass. Not a gate run."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import DEFAULT, load_model, member, sha

SKILLS = set('copy reverse add_table s5_table z60_table isa bind count sort dyck chase editdist'.split())


def example(model, skill, label, split):
    from lfc import isa, tasks
    from lfc.bench import split_seed
    from lfc.stage2 import task_editdist
    opts = {}
    generator = tasks
    if skill == 'editdist':
        # ED is the companion G2 deck, not a stock G1 bin. Use the same public clock.
        generator = task_editdist
        seed = split_seed(f'g2/screen/{skill}/{label}', split)
    elif skill == 'isa':
        version, label = label.split('/')
        opts['isa_config'] = replace(isa.trained_config(model.train_streams), isa_ops=version)
        key = ('isa/v2/' if version == 'v2' else 'isa/') + label.removeprefix('s')
        seed = split_seed(key, split)
    else:
        seed = split_seed(skill, split)
    lengths = generator.bin_lengths(skill, split=split, **opts)
    rng = np.random.default_rng(seed)
    if skill not in ('editdist', 'isa'):
        # gate.val_bins draws one Philox key per preceding bin, even for one row.
        for _ in range(list(lengths).index(label)):
            rng.integers(1 << 63, dtype=np.uint64)
    data = generator.make_batch(skill, 1, rng=rng, max_len=lengths[label], split=split, bin_weights={label: 1}, **opts)
    return data, generator.pass_need(skill, label), seed


def row_hash(x, k):
    h = hashlib.sha256()
    h.update(np.asarray(x, dtype='<i8').tobytes()); h.update(k.astype('i1').tobytes())
    return h.hexdigest()


@torch.inference_mode()
def read(model, tokens, kinds, ticks, seed, bypass):
    # Model sees only the public tokens and kinds. It masks *all* writable slots.
    # No argmax feedback, early exit, trace targets, checker or per-skill callback.
    from lfc import status_wire
    x, k = status_wire.attach(torch.as_tensor(tokens).long(), torch.as_tensor(kinds).long())
    trace = model(x, k, stream=True, passes=ticks[-1], generator=torch.Generator().manual_seed(seed),
                  temperature=model.temperature, bypass=bypass, extrapolate=True, epsilon=0., eta=0.)
    reads = []
    for t, step in enumerate(trace, 1):
        if not torch.isfinite(step.logp).all():
            raise FloatingPointError(f'nonfinite lfc output at tick {t}')
        if t in ticks:
            ids = step.logp.argmax(-1)
            reads.append((ids[k == 3].tolist(), int(ids[0, 0].item()) == status_wire.DONE))
    if len(reads) != len(ticks):
        raise RuntimeError('short rollout')
    return reads


def smoke(path=DEFAULT):
    model = load_model(path)
    from lfc.clock import ReadClock
    path = Path(path).resolve()
    m = json.loads(path.read_text()); deck = json.loads(member(path.parent, m['deck']).read_text())
    if deck['version'] != 'blank-light/1' or set(deck['bins']) != SKILLS or deck['route_seeds'] != [1, 2]:
        raise ValueError('incomplete or incompatible light deck')
    rows = []
    for skill, label in deck['bins'].items():
        data, need, ds = example(model, skill, label, deck['split'])
        ticks = ReadClock(4, 4, True).reads(need)
        tok, kind = data['tokens'], data['kind']
        gold = data['target'][kind == 3].tolist()
        if not gold or not (tok[kind >= 2] == model.config.mask).all():
            raise ValueError('not a blank whole-answer row')
        row = dict(skill=skill, bin=label, split=deck['split'], suite='G2 companion' if skill == 'editdist' else 'G1 v4',
                   input_sha256=row_hash(tok, kind), data_seed=ds, batch_key=data['meta']['seed'], need=need,
                   read_ticks=ticks, answer_slots=len(gold), paired=[])
        for seed in deck['route_seeds']:
            normal, skip = [read(model, tok, kind, ticks, seed, b) for b in (False, True)]
            row['paired'].append(dict(route_seed=seed, exact=[p == gold for p, _ in normal],
                skip_exact=[p == gold for p, _ in skip], done=[d for _, d in normal], skip_done=[d for _, d in skip]))
        rows.append(row)
    ok = all(all(r['exact']) and not any(r['skip_exact']) for row in rows for r in row['paired'])
    return dict(ok=ok, manifest_sha256=sha(path), file_sha256=m['identity']['file_sha256'],
                deck_sha256=m['deck_sha256'], rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest', type=Path, default=DEFAULT)
    torch.set_num_threads(1)
    result = smoke(p.parse_args().manifest)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['ok'] else 2)
