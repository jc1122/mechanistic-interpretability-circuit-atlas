"""Static training canvases; the sampling cap is independent of the execution length."""
import argparse
from bisect import bisect_right
from collections import Counter
from itertools import accumulate
import math

DEFAULT_BUCKETS = (64, 128, 256)


def parse_buckets(text):
    if text.strip() == 'auto':
        return 'auto'  # resolved once, when the full data recipe is known
    parts = [s.strip() for s in text.split(',')]
    if not parts or any(not p for p in parts):
        raise argparse.ArgumentTypeError('expected comma-separated positive integers for --buckets')
    try:
        values = [int(p) for p in parts]
    except ValueError as e:
        raise argparse.ArgumentTypeError('expected comma-separated positive integers for --buckets') from e
    if any(v < 1 for v in values):
        raise argparse.ArgumentTypeError('--buckets values must be positive integers')
    return sorted(set(values))


def _validate_buckets(buckets):
    sizes = list(buckets)
    if not sizes or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in sizes):
        raise ValueError('buckets must be a non-empty sequence of positive integers')
    return sizes


def length_buckets(max_len, buckets=None):
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError('max_len must be a positive integer')
    sizes = DEFAULT_BUCKETS if buckets is None else _validate_buckets(buckets)
    # Respect smaller/nonstandard user caps without introducing an extra shape.
    return sorted({min(size, max_len) for size in sizes})


def resolve_buckets(max_len, buckets=None):
    if max_len is not None:
        return length_buckets(max_len, buckets)
    if buckets is not None:
        return sorted(set(_validate_buckets(buckets)))
    return None


def canvas_length(required, max_len, buckets):
    if buckets is None:  # original make_batch API / pre-bucket checkpoint replay
        return max_len
    length = min((b for b in buckets if required <= b <= max_len), default=None)
    if length is None:
        raise ValueError(f'no bucket in {buckets} fits schema length {required} under cap {max_len}')
    return length


def _bin_counts(task, lengths, cap, steps, warm):
    """Expected draws per fitting bin, conditional on always drawing this task."""
    counts = dict.fromkeys(lengths, (steps - warm) / len(lengths))
    if warm:
        from .mixture import curriculum_weights
        first, last = (curriculum_weights(task, lengths, cap, i, steps) for i in (0, warm - 1))
        s0, s1 = sum(first.values()), sum(last.values())
        # Raw weights interpolate linearly. Normalize at EACH update: different
        # difficulty levels need not contain the same number of fitting bins.
        if s0 == s1:
            a = b = warm / (2 * s0)  # also works for warm=1 (first == last)
        else:
            n = warm - 1
            a = math.fsum((n - i) / ((n - i) * s0 + i * s1) for i in range(warm))
            b = (warm - a * s0) / s1  # s0*a + s1*b = total probability mass
        for name in counts:
            counts[name] += a * first[name] + b * last[name]
    return counts


def _isa_phases(cfg, warm, steps):
    """(ROM width, updates). All executed-step bins at one ROM cap have the same schema."""
    def rom_at(i):
        return cfg.curriculum(i / max(1, warm - 1)).length

    ramp = range(min(warm, steps))
    i = 0
    while i < len(ramp):
        rom = rom_at(i)
        # Monotone curriculum. Use its actual rounding at boundaries, without
        # constructing a Config (and validating its step range) per fit update.
        j = bisect_right(ramp, rom, lo=i + 1, key=rom_at)
        yield rom, j - i
        i = j
    if steps > warm:
        yield cfg.length, steps - warm


def length_histogram(spec):
    """Expected training updates by live schema length. No rows, labels or RNG draws."""
    from . import isa, sudoku, tasks  # the samplers themselves import canvas_length
    steps, cap, names = spec['steps'], spec['max_len'], spec['names']
    if steps < 1:
        raise ValueError('--buckets auto needs positive --steps')
    hist = Counter()
    for task, p in zip(names, spec['weights'] or [1 / len(names)] * len(names), strict=True):
        if p == 0:
            continue
        warm = steps // 2 if task in spec['curriculum'] else 0
        if task == 'sudoku':
            hist[sudoku.BOARD_CELLS] += p * steps
        elif task == 'isa':
            cfg = isa.Config(**spec['isa'])
            for rom, count in _isa_phases(cfg, spec.get('isa_ramp_updates', warm), steps):
                hist[tasks.isa_bin(cfg.min_steps, rom, cfg.registers, cfg.isa_ops).length] += p * count
        else:
            lengths = {b: length for b, length in tasks.bin_lengths(task).items() if length <= cap}
            if not lengths:
                raise ValueError(f'no training bin for {task} fits --max-len {cap}')
            for b, count in _bin_counts(task, lengths, cap, steps, warm).items():
                hist[lengths[b]] += p * count
    return hist


def write_windows(spec):
    """Most writable (scratch + answer) slots per execution length. No rows, labels or RNG draws.

    >>> from lfc import mixture, profile_step, tasks, trainer
    >>> fit = profile_step.r1(256, 1000)
    >>> fit.buckets = parse_buckets('auto')
    >>> write_windows(trainer.data_spec(fit, mixture.task_names(fit, tasks)))
    {23: 2, 35: 10, 44: 32, 54: 32, 62: 32, 71: 32, 80: 10, 118: 15}
    """
    from dataclasses import replace
    from . import isa, sudoku, tasks
    steps, cap, names = spec['steps'], spec['max_len'], spec['names']
    widths = {}

    def note(length, writable):
        canvas = canvas_length(length, cap, spec['buckets'])
        widths[canvas] = max(widths.get(canvas, 0), writable)

    for task, p in zip(names, spec['weights'] or [1 / len(names)] * len(names), strict=True):
        if p == 0:
            continue
        if task == 'sudoku':
            note(sudoku.BOARD_CELLS, sudoku.BOARD_CELLS)  # blanks differ by row; no narrower static window
        elif task == 'isa':
            cfg = isa.Config(**spec['isa'])
            warm = steps // 2 if task in spec['curriculum'] else 0
            for rom, _ in _isa_phases(cfg, spec.get('isa_ramp_updates', warm), steps):
                # One bin per ROM cap, built from the config so that every schema option it carries applies.
                b, = tasks._specs(task, 'train', tasks._MUL_SCRATCH, replace(cfg, length=rom, max_steps=cfg.min_steps))
                note(b.length, b.scratch + b.answer)
        else:
            for b in tasks._specs(task, 'train', tasks._MUL_SCRATCH):
                if b.length <= cap:
                    note(b.length, b.scratch + b.answer)
    return dict(sorted(widths.items()))


def _optimal_buckets(hist, limit):
    """Minimize total allocated slots for a histogram of positive length masses.

    >>> _optimal_buckets({1: 9, 2: 1, 5: 1, 6: 1}, 2)
    [1, 6]
    """
    lengths = sorted(hist)
    if not lengths or limit < 1:
        raise ValueError('need at least one length and one bucket')
    if len(lengths) <= limit:
        return lengths
    mass = [0., *accumulate(hist[length] for length in lengths)]
    # Sorted bins assigned to a bucket are contiguous, and its tightest upper
    # bound is the last live length. DP over nonempty intervals; best[j] is
    # (minimum allocation, realizing bucket list) for the first j lengths.
    empty = [(math.inf, ())] * len(mass)
    best = empty.copy()
    best[0] = (0., ())
    for k in range(1, limit + 1):
        previous, best = best, empty.copy()
        for j in range(k, len(mass)):
            size = lengths[j - 1]
            cost, cut = min((previous[i][0] + size * (mass[j] - mass[i]), i) for i in range(k - 1, j))
            best[j] = cost, (*previous[cut][1], size)
    return list(best[-1][1])


def auto_buckets(spec):
    """Resolve once from the sampling recipe, not from observed rows or available devices.

    >>> from lfc import mixture, profile_step, tasks, trainer
    >>> fit = profile_step.r1(256, 1000)
    >>> fit.buckets = parse_buckets('auto')
    >>> trainer.data_spec(fit, mixture.task_names(fit, tasks))['buckets']
    [23, 35, 44, 54, 62, 71, 80, 118]
    """
    # Even late curriculum bins are covered; don't spend a shape on an unreachable cap.
    return _optimal_buckets(length_histogram(spec), 8)
