"""Task-homogeneous batches. A small data recipe suffices to replay the actual fit stream."""
import argparse
from functools import cached_property

import numpy as np

if __package__:
    from . import isa, sudoku
    from .buckets import canvas_length, length_buckets
    from .tasks import LANG_TASKS, bin_lengths
else:  # standalone bench.py
    import isa, sudoku
    from buckets import canvas_length, length_buckets
    from tasks import LANG_TASKS, bin_lengths


def csv(text):
    return [s.strip() for s in text.split(',')]


def task_args(p):
    g = p.add_mutually_exclusive_group()
    g.add_argument('--task', action='append', help='one task; repeatable (legacy sampler)')
    g.add_argument('--tasks', type=csv, help='comma-separated tasks, one task draw per batch')
    p.add_argument('--sudoku-cache', help='public Sudoku-Extreme cache outside the repo, required for sudoku')


def pass_range(text):
    try:
        lo, hi = map(int, text.split(':'))
        if 1 <= lo <= hi:
            return [lo, hi]  # JSON-native for resume matching
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected inclusive positive lo:hi')


def train_args(p):
    p.add_argument('--task-weights', type=csv, help='comma-separated relative weights in task order (default uniform)')
    p.add_argument('--curriculum', help='e.g. isa,copy,chase:linear (first half only)')
    p.add_argument('--isa-mix', type=float, metavar='P', help='ISA fraction of batches; --task-weights splits the rest')
    p.add_argument('--isa-ops', choices=('v1', 'v2'), help='ISA generator: v1 (default) or v2 with STI/CALL/RET')
    p.add_argument('--isa-registers', type=int, help='ISA register count 4..8 (default 4)')
    p.add_argument('--isa-length', type=int, metavar='L', help='ISA training program cap, 1..100 (default 8)')
    p.add_argument('--isa-steps', type=pass_range, metavar='LO:HI', help='executed steps including HALT (default 1:8)')
    p.add_argument('--isa-ramp-updates', type=int, metavar='N',
                   help='ramp ISA step and ROM caps from short to full over the first N optimizer updates')


def task_names(a, tasks, default=None):
    generated = getattr(tasks, 'DEFAULT_TASKS', tasks.TASKS)  # table tasks are opt-in
    names = a.tasks or a.task or default or (list(generated) + (['sudoku'] if a.sudoku_cache else []))
    if set(names) - {*tasks.TASKS, 'sudoku'} or (a.tasks and len(set(names)) != len(names)):
        raise ValueError(f'expected task names from {(*tasks.TASKS, "sudoku")} (no duplicates in --tasks)')
    mix = getattr(a, 'isa_mix', None)
    if mix is not None:
        others = [t for t in names if t != 'isa']
        if not 0 <= mix <= 1 or (not others and mix != 1):
            raise ValueError('--isa-mix needs a fraction in [0,1] and other tasks for any remaining mass')
        names = others + (['isa'] if mix else [])
    if 'sudoku' in names and not a.sudoku_cache:
        raise ValueError('sudoku requires --sudoku-cache DIR')
    return list(names)


GATE_ROWS = 256


def gate_ready_puzzles(cache, vocab, split):
    """Keep Neon's canonical 1k val; reserve only its per-givens-bin deficits.

    On a real split 4 x 256 distinct gate rows cannot fit in 1k. Select extra
    held-out rows by public givens alone, BEFORE training, never from test.csv.
    """
    csv_path = sudoku.ensure_split_csv('train', cache)
    q, a = sudoku.load_csv_grids(csv_path, cache_dir=cache)  # memory-mapped
    train, val = sudoku.val_holdout_indices(len(q))
    ds = sudoku.SudokuDataset(q, a, split='train', vocab=vocab, indices=train)
    _, lut = np.unique([sudoku.givens_bin(n) for n in range(sudoku.BOARD_CELLS + 1)], return_inverse=True)
    lut = lut.astype(np.int8)
    bin_id = lut[ds.givens]  # loader scans train in bounded chunks
    val_counts = np.bincount(lut[(q[val] > 0).sum(1)], minlength=int(lut.max()) + 1)
    extra = np.zeros(len(train), dtype=bool)
    rng = np.random.default_rng(sudoku.VAL_SPLIT_SEED + 1)
    for i, count in enumerate(val_counts):
        if count < GATE_ROWS:
            pool = np.flatnonzero(bin_id == i)
            # Like the canonical holdout, never take more than half a tiny pool.
            n = min(GATE_ROWS - count, len(pool) // 2)
            extra[rng.choice(pool, n, replace=False)] = True
    idx = train[~extra] if split == 'train' else np.concatenate((val, train[extra]))
    return sudoku.SudokuDataset(q, a, split='train' if split == 'train' else 'val', vocab=vocab, indices=idx)


class Source:
    def __init__(self, vocab, tasks, cache, split):
        self.vocab, self.tasks, self.cache, self.split = vocab, tasks, cache, split

    @cached_property
    def puzzles(self):
        if not self.cache:
            raise ValueError('sudoku requires --sudoku-cache DIR')
        if self.split in ('train', 'gate'):
            return gate_ready_puzzles(self.cache, self.vocab, self.split)
        return sudoku.SudokuDataset.from_cache(self.cache, split=self.split, vocab=self.vocab)

    def batch(self, task, n, *, rng, max_len, bin_weights=None, buckets=None, **task_options):
        if task == 'sudoku':
            length = canvas_length(sudoku.BOARD_CELLS, max_len, buckets)
            return self.puzzles.make_batch(n, rng=rng, max_len=length)
        # Keep the original three-argument INTERFACE usable without v2 options.
        kw = {} if bin_weights is None else {'bin_weights': bin_weights}
        if buckets is not None and hasattr(self.tasks, 'bin_lengths'):
            kw['buckets'] = buckets
        if self.split != 'train' and hasattr(self.tasks, 'bin_lengths'):
            kw['split'] = 'val' if self.split == 'gate' else self.split
        return self.tasks.make_batch(task, n, rng=rng, max_len=max_len, **kw, **task_options)


def recipe(a, names, *, baseline=False):
    weights = None
    mix = a.isa_mix
    nweighted = len(names) - int(bool(mix))  # ISA is last and its mass is already specified
    if a.task_weights is not None:
        w = np.array([float(s) for s in a.task_weights])
        if len(w) != nweighted or not len(w) or not np.isfinite(w).all() or (w < 0).any() or w.max() <= 0:
            raise ValueError('--task-weights needs one finite nonnegative weight per weighted task and positive total')
        w = w / w.max()
        weights = (w / w.sum()).tolist()
    if mix:
        relative = weights if weights is not None else ([1 / nweighted] * nweighted if nweighted else [])
        weights = [(1 - mix) * w for w in relative] + [mix]
    flagged = []
    if a.curriculum is not None:
        left, _, schedule = a.curriculum.partition(':')
        flagged = csv(left)
        eligible = {'isa', 's5', 'z60', 'chase', 'add', 'copy', 'reverse', 's5_table', 'z60_table', 'add_table', *LANG_TASKS}
        if schedule != 'linear' or set(flagged) - (eligible & set(names)):
            raise ValueError(f'--curriculum needs selected tasks from {sorted(eligible)} followed by :linear')
    if 'sudoku' in names and a.max_len < sudoku.BOARD_CELLS:
        raise ValueError(f'sudoku needs --max-len >= {sudoku.BOARD_CELLS}')
    spec = dict(names=names, weights=weights, curriculum=flagged, steps=a.steps, seed=a.seed,
                batch_size=a.batch_size, max_len=a.max_len, buckets=length_buckets(a.max_len),
                legacy=not (a.tasks or a.curriculum or a.task_weights or mix or 'sudoku' in names))
    if 'isa' in names:
        lo, hi = a.isa_steps or (isa.Config.min_steps, isa.Config.max_steps)
        cfg = isa.Config(isa.Config.length if a.isa_length is None else a.isa_length,
                         isa.Config.registers if a.isa_registers is None else a.isa_registers, lo, hi, a.isa_ops or 'v1')
        bin_lengths('isa', isa_config=cfg, split='ood')  # reject unrepresentable 4x bins before fitting
        need = max(bin_lengths('isa', isa_config=cfg).values())
        if need > max(spec['buckets']):
            raise ValueError(f'ISA training needs a canvas bucket >= {need}')
        mode = a.isa_mode or ('answer' if baseline else 'trace')
        if baseline and mode != 'answer':
            raise ValueError('baselines support only --isa-mode answer')
        if a.isa_answer_after is not None and (mode != 'trace' or not 0 <= a.isa_answer_after <= a.steps):
            raise ValueError('--isa-answer-after needs trace and an update boundary in [0, steps]')
        spec.update(isa=cfg.fields(), isa_mode=mode, isa_answer_after=a.isa_answer_after)
        if a.isa_ramp_updates is not None:
            # A shorter baseline fit can stop partway through the base's unchanged ramp.
            if a.isa_ramp_updates < 2 or (not baseline and a.isa_ramp_updates > a.steps):
                raise ValueError('--isa-ramp-updates needs N >= 2 (and N <= --steps for lfc train)')
            spec['isa_ramp_updates'] = a.isa_ramp_updates
    elif any(v is not None for v in (a.isa_ops, a.isa_steps, a.isa_length, a.isa_registers, a.isa_mode, a.isa_answer_after, a.isa_ramp_updates)):
        raise ValueError('ISA options require task isa or positive --isa-mix')
    return spec


def curriculum_weights(task, lengths, max_len, step, steps):
    """Advance a linear short-to-long tilt, then let make_batch draw uniformly."""
    warm = steps // 2
    if step >= warm:
        return None
    def difficulty(name):
        return int(name.split('/k')[1] if task == 'chase' else name.split('/')[0][1:])
    sizes = {b: difficulty(b) for b, cap in lengths.items() if cap <= max_len}
    levels = sorted(set(sizes.values()))  # wire order is NOT difficulty order
    t = step / max(1, warm - 1)
    # Weights range from 1 to number of sizes (equal within one size).
    tilt = {size: (1 - t) * (len(levels) - i) + t * (1 + i) for i, size in enumerate(levels)}
    return {b: tilt[s] for b, s in sizes.items()}


def batches(source, spec, only=None, *, rng=None, start=0, stop=None):
    """Sample absolute updates [start, stop); rng is already at `start` on resume."""
    names = spec['names']
    if rng is None:
        rng = np.random.default_rng(spec['seed'])
    if only is not None and only not in names:
        return
    curricula = {t: source.tasks.bin_lengths(t) for t in spec['curriculum'] if t != 'isa'}
    cfg = isa.Config(**spec['isa']) if 'isa' in spec else None
    end = spec['steps'] if stop is None else min(stop, spec['steps'])
    for step in range(start, end):
        p = spec['weights']
        task = names[rng.integers(len(names)) if p is None else rng.choice(len(names), p=p)]
        if spec['legacy']:
            data_rng = rng  # unchanged --task fits, including their sequence of RNG draws
        else:
            # Isolate row generation from task selection. Replay one task without
            # generating all the others, even across Sudoku and curriculum draws.
            key = rng.integers(1 << 63, dtype=np.uint64)
            if only is not None and only != task:
                continue
            data_rng = np.random.default_rng(key)
        w = (curriculum_weights(task, curricula[task], spec['max_len'], step, spec['steps'])
             if task in curricula else None)
        options = {}
        if task == 'isa':
            active = cfg
            warm = spec.get('isa_ramp_updates', spec['steps'] // 2 if 'isa' in spec['curriculum'] else 0)
            if step < warm:
                active = cfg.curriculum(step / max(1, warm-1))
            switch = spec['isa_answer_after']
            options = dict(isa_config=active, isa_trace=spec['isa_mode'] == 'trace' and (switch is None or step < switch))
        batch = source.batch(task, spec['batch_size'], rng=data_rng, max_len=spec['max_len'], bin_weights=w,
                             buckets=spec.get('buckets'), **options)
        if only is None or only == task:
            yield batch


def shard_rng(seed, k):
    return np.random.default_rng(np.random.SeedSequence([seed, k]))


def fit_batches(source, model, task):
    """Replay each stage's actual stream, without requiring its pregen cache."""
    for spec in model.train_streams:
        if task is not None and task not in spec['names']:
            continue
        stream = spec.get('stream', 'sequential')  # online and sequential DIR share the original RNG
        if stream in ('online', 'sequential'):
            yield from batches(source, spec, only=task)
            continue
        size = spec.get('shard_updates')
        if stream != 'sharded' or type(size) is not int or size < 1:
            raise ValueError('unsupported fit stream or shard size')
        # The boundary counts optimizer updates, NOT yielded batches matching `task`.
        for k, start in enumerate(range(0, spec['steps'], size)):
            yield from batches(source, spec, only=task, rng=shard_rng(spec['seed'], k), start=start, stop=start+size)
