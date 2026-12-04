"""Thin adapter from mixed-fit data recipes to Neon's bench split collector and scorer."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from . import bench, isa, mixture, tasks, vocab
from .trainer import check_vocab


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--split', choices=('val', 'test', 'ood'), required=True)
    mixture.task_args(p)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--max-len', type=int, default=256)
    p.add_argument('--n-examples', type=int, help='per task (val 1000, test/ood 5000)')
    p.add_argument('--epsilon', type=float, default=1e-3)
    p.add_argument('--eta', type=float, default=.5)
    p.add_argument('--eval-temperature', type=float, default=1., help='LFC readout/feedback T')
    p.add_argument('--per-hop', action='store_true', help='add per-query hop scores for chase')
    p.add_argument('--device', default='cpu')
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args(argv)
    model, info = bench.load_any_checkpoint(a.checkpoint, device=a.device)
    if info['format'] != 'lfc.v1' or not model.train_streams:
        raise ValueError('eval_mix needs an LFC fit with train-stream metadata; use lfc.bench for other fits')
    check_vocab(model.config, vocab)
    n = a.n_examples if a.n_examples is not None else (1000 if a.split == 'val' else 5000)
    if min(n, a.batch_size, a.max_len) < 1:
        raise ValueError('row count, batch size and canvas cap must be positive')
    names = mixture.task_names(a, tasks, model.train_streams[-1]['names'])
    train, evaluation = (mixture.Source(vocab, tasks, a.sudoku_cache, sp) for sp in ('train', a.split))
    paths = []
    for task in names:
        seed = bench.split_seed(task, a.split)
        finite = None
        if task == 'sudoku':
            fn = evaluation.puzzles.make_batch
            finite = evaluation.puzzles.iter_batches(a.batch_size, max_len=a.max_len, rng=np.random.default_rng(seed))
        else:
            kw = dict(isa_config=isa.trained_config(model.train_streams)) if task == 'isa' else {}
            fn = partial(tasks.make_batch, task, **kw)  # preserves split=, including generated OOD
            if max(tasks.bin_lengths(task, split=a.split, **kw).values()) > a.max_len:
                raise ValueError(f'{task} has {a.split} bins that exceed --max-len {a.max_len}')

        train_rows = 0
        def replay():
            nonlocal train_rows
            for batch in mixture.fit_batches(train, model, task):
                train_rows += len(batch['tokens'])
                yield batch

        # The finite_train_batches path consumes the iterator into a set of
        # input hashes. No fit canvases retained, no approximate single-task replay.
        budget = sum(s['steps'] * s['batch_size'] for s in model.train_streams if task in s['names'])
        batches, overlap, _ = bench.collect_split_batches(fn, task=task, split=a.split, n_examples=n,
            batch_size=a.batch_size, max_len=a.max_len, dedup_train_n=0 if a.split == 'val' else budget,
            finite_batches=finite, finite_train_batches=replay())
        torch.manual_seed(seed)  # also pair normal within-level draws for an unmerged final model
        res = bench.evaluate_model(model, batches, device=a.device, epsilon=a.epsilon, eta=a.eta,
                                  eval_temperature=a.eval_temperature, info=info, per_hop=a.per_hop and task == 'chase')
        res.update(ckpt=str(a.checkpoint), task=task, split=a.split, split_seed=seed, n_requested=n,
                   train_seed=model.train_streams[-1]['seed'], dedup_train_n=train_rows, overlap_count=overlap)
        path = a.out_dir / task / f'eval_{a.split}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, allow_nan=False, indent=2) + '\n')
        paths.append(str(path))
    print(json.dumps({'reports': paths}))
    return paths


if __name__ == '__main__':
    main()
