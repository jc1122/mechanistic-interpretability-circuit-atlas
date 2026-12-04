"""Long counted loops on the *existing* six-register LFC ISA v1 wire.

One fresh, replayable trip-count bin per batch. With trace=True the optional
trace_target is the frozen interpreter's per-microtick vocabulary (not the
architectural, per-instruction ISA teacher). No STATUS prefix or model I/O.
"""
import numpy as np

from .. import isa, tasks as T, vocab as V

TASK = 'isaloop'
REGISTERS = 6
LIVE_WORDS = 13  # at the back-edge destination through HALT, inclusive
PC_COUNT = 64  # isa_single.Tok.I; padding beyond this is never executed
SEGMENT_CAP = 256
_TOKENS = {text: i for i, text in enumerate(V.VOCAB)}


def _int(name, x, hi=None):
    if (not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < 1
            or (hi is not None and x > hi)):
        raise ValueError(f'{name} must be a positive integer' + (f' <= {hi}' if hi is not None else ''))
    return int(x)


def _steps(t):
    # Entry JMP, 4 body instructions/trip, then the units/tens carry chain and HALT.
    return 1 + 7*t + 2*((t + 9)//10)


def _trips(name):
    name = name.removeprefix('val/').removeprefix('ood/')
    if not name.startswith('t') or not name[1:].isascii() or not name[1:].isdecimal():
        raise ValueError(f'expected isaloop trip bin tN; got {name!r}')
    return _int('trips', int(name[1:]), 100)


def need(spec):
    """First final-answer tick of this native schedule. Accept a public bin or its name."""
    t = _trips(spec if isinstance(spec, str) else spec.name)
    # 1 init + 1 entry. Per trip: 10 data ticks and normally 6 counter ticks.
    # Units carry adds 4 ticks; the last saves 2, spent reading HALT's answer.
    return 2 + 16*t + 4*((t + 9)//10)


def pass_need(task, name):
    if task != TASK:
        raise ValueError(f'expected {TASK}, got {task!r}')
    return need(name)


def specs(*, split='train', sizes=None, rom_words=None):
    """Stock bins. Use one ROM width across the whole requested split (including when forcing a bin)."""
    if split not in ('train', 'val', 'test', 'ood'):
        raise ValueError(f'unknown split {split!r}')
    if sizes is None:
        sizes = range(33, 65) if split == 'ood' else range(1, 33)
    trips = tuple(_int('trips', t, 100) for t in sizes)
    if not trips or len(set(trips)) != len(trips):
        raise ValueError('sizes must contain distinct trip counts and cannot be empty')
    # Stock isa.solve executes at most BASE*ROM words. Pad ROM, not the trace;
    # this constant padding neither reveals the row trajectory nor widens a PC.
    minimum = max(1 + LIVE_WORDS, (_steps(max(trips)) + isa.BASE - 1)//isa.BASE)
    w = minimum if rom_words is None else _int('rom_words', rom_words, isa.MAX_LENGTH)
    if w < minimum:
        raise ValueError(f'this size set needs rom_words >= {minimum}, got {w}')
    bins = tuple(T.isa_bin(_steps(t), w, REGISTERS)._replace(name=f't{t}') for t in trips)
    if bins[0].fixed > SEGMENT_CAP:
        raise ValueError(f'ROM needs {bins[0].fixed} fixed slots, exceeds segment cap {SEGMENT_CAP}')
    return bins


def bin_lengths(task=TASK, *, split='train', sizes=None, rom_words=None):
    if task != TASK:
        raise ValueError(f'expected {TASK}, got {task!r}')
    return {s.name: s.length for s in specs(split=split, sizes=sizes, rom_words=rom_words)}


def _prompt(spec, rng):
    t = _trips(spec.name)
    lo, hi, one, x, y, k = rng.permutation(REGISTERS).tolist()
    regs = rng.integers(10, size=REGISTERS).tolist()
    regs[hi], regs[lo] = divmod((-t) % 100, 10)
    regs[one], regs[k] = 1, int(rng.integers(1, 10))
    # The walker y changes on *every* trip: either take a non-self successor
    # or add the nonzero k. In particular a long program can't just idle with
    # stationary data after its first table read.
    cycle = rng.permutation(isa.BASE)
    mem = np.empty_like(cycle)
    mem[cycle] = np.roll(cycle, -1)
    I = isa.Ins
    start = int(rng.integers(1, min(PC_COUNT, spec.width) - LIVE_WORDS + 1))
    code = [I('JMP', start)]
    code += [I('LOAD', int(a), int(b)) for a, b in
             zip(rng.integers(REGISTERS, size=start-1), rng.integers(10, size=start-1), strict=True)]
    addend = y if rng.integers(2) else k
    code.extend((
        I('ADD', x, y), I('JZ', start+4),                    # data-dependent branch, not the loop test
        I('LDI', y, y), I('JMP', start+6),                   # no carry: 2+4+1 ticks including JZ
        I('ADD', y, k), I('ADD', x, addend),                 # carry:    1+3+3
        I('ADD', lo, one), I('JZ', start+9), I('JMP', start),
        I('ADD', hi, one), I('JZ', start+12), I('JMP', start), I('HALT'),
    ))
    query = x if rng.integers(2) else y  # never a counter or a constant register
    return isa.encode(isa.Program(tuple(code), tuple(mem.tolist()), tuple(regs), query), spec.width)


def make_batch(task, n, *, rng, max_len, split='train', bin_weights=None, buckets=None,
               sizes=None, rom_words=None, trace=False, native=False):
    """trace=True adds trace_target[need,B,L]; native=True is the v0 integration alias."""
    if task != TASK:
        raise ValueError(f'expected {TASK}, got {task!r}')
    n, max_len = _int('n', n), _int('max_len', max_len)
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a numpy.random.Generator')
    bins = specs(split=split, sizes=sizes, rom_words=rom_words)
    if max_len < bins[0].length:  # every bin fits or none do: no solution-dependent truncation
        raise ValueError(f'{TASK} needs max_len >= {bins[0].length}, got {max_len}')
    if bin_weights is None:
        top = sorted(b.dose for b in bins)[-((len(bins) + 3)//4)]
        bin_weights = [4 if b.dose >= top else 1 for b in bins]
    p = T._probabilities(bin_weights, bins, list(range(len(bins))))
    seed = int(rng.integers(1 << 63, dtype=np.uint64))
    key = seed | (1 << 63)  # disjoint from stage 1's 63-bit draws under the ISA Philox key
    spec = bins[T._stream('isa', key, 0).choice(len(bins), p=p)]
    rows = list(range(1, n + 1))
    prompts = [_prompt(spec, T._stream('isa', key, c)) for c in rows]
    meta = dict(task=task, bin=spec.name, seed=seed, row_counters=rows, need=need(spec), rom_words=spec.width)
    batch = T._pack('isa', spec, prompts, meta, max_len, buckets)  # stock ISA solve, exact HALT count and final labels
    if trace or native:
        # Pure wire oracle used for C5 trace validation. No compiled block, weights or model forward.
        from ..handbuilt.single import isa_single as S
        teacher = np.full((meta['need'], *batch['tokens'].shape), -100, dtype=np.int64)
        live = slice(spec.fixed, spec.length)
        tk = S.Tok()
        for i, (x, k) in enumerate(zip(batch['tokens'], batch['kind'], strict=True)):
            states, _ = S.micro_trace(x[:spec.length], k[:spec.length], tk, len(teacher))
            teacher[:, i, live] = states[:, live]
        if not np.array_equal(teacher[-1, :, spec.length-1], batch['target'][:, spec.length-1]):
            raise RuntimeError('native HALT digit disagrees with stock ISA solve')
        batch['trace_target'] = teacher
    return batch


def to_text(tokens):
    """Space-separated stock vocabulary, including MASK/PAD when rendering the full canvas."""
    words = []
    for t in tokens:
        if not 0 <= t < V.size():
            raise ValueError(f'not an LFC token: {t!r}')
        words.append(V.VOCAB[t])
    return ' '.join(words)


def from_text(text):
    try:
        return tuple(_TOKENS[t] for t in text.split())
    except KeyError as exc:
        raise ValueError(f'not an LFC token: {exc.args[0]!r}') from exc
