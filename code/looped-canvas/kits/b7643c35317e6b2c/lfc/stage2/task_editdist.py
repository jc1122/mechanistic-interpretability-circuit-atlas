"""Levenshtein on the LFC canvas: one parallel DP anti-diagonal per pass.

Only interior cells occupy scratch. An optional trace labels the whole draft
*after* each pass; it is never an input. No stage-1 registry or vocab changes.
"""
import numpy as np

from .. import tasks as T, vocab as V

TASK = 'editdist'
SEGMENT_CAP = 256
_TAG = V.LETTERS[-1]  # contextual 'j' after BOS
_ALPHABET = ''.join(V.VOCAB[i] for i in V.LETTERS)
# The staircase covers every native horizon 1..32. Include wider aspect ratios;
# hold 16x8 out of training so G2 can test the stride change from 8x16.
_TRAIN = ((0, 1), (1, 0), *((k, k) for k in range(1, 17)),
          *((k, k+1) if k % 2 else (k+1, k) for k in range(1, 16)),
          (4, 12), (12, 4), (8, 16))
_OOD = ((16, 8), (2, 16), (16, 2), (8, 24), (24, 8))


def _int(name, x, lo):
    if not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < lo:
        raise ValueError(f'{name} must be an integer >= {lo}')
    return int(x)


def spec(m, n):
    """Stock bin: m,n are operand lengths; neither capacity nor clock uses the distance."""
    m, n = _int('m', m, 0), _int('n', n, 0)
    if max(m, n) >= len(V.Z60):
        raise ValueError('distance must fit one exact Z60 symbol (lengths 0..59)')
    s = T._Bin(f'{m}x{n}', m, n, m+n+4, m*n, 2)
    if max(s.fixed, s.scratch, s.answer) > SEGMENT_CAP:
        raise ValueError(f'{s.name} exceeds {SEGMENT_CAP} slots per segment (scratch={s.scratch})')
    return s


def need(s):
    """Minimum ticks for this synchronous trace, including decimal readout. Accepts bin or name."""
    if isinstance(s, str):
        m, n = s.removeprefix('val/').removeprefix('ood/').split('x')
        s = spec(int(m), int(n))
    return s.width + s.dose if s.scratch else 1


def pass_need(task, name):
    if task != TASK:
        raise ValueError(f'expected {TASK}, not {task!r}')
    return need(name)


def specs(*, split='train', sizes=None):
    if split not in ('train', 'val', 'test', 'ood'):
        raise ValueError(f'unknown split {split!r}')
    if sizes is None:
        sizes = _OOD if split == 'ood' else _TRAIN
    bins = tuple(spec(m, n) for m, n in sizes)
    if not bins or len(set(bins)) != len(bins):
        raise ValueError('sizes must contain distinct (m,n) pairs and cannot be empty')
    return bins


def bin_lengths(task=TASK, *, split='train', sizes=None):
    if task != TASK:
        raise ValueError(f'expected {TASK}, not {task!r}')
    return {s.name: s.length for s in specs(split=split, sizes=sizes)}


def _wire(x, y):
    return (V.BOS, _TAG, *x, V.GET, *y, V.EQ)


def encode(x, y):
    """Two strings over the stock letter alphabet -> fixed prompt tokens."""
    def letters(word):
        return (V.LETTERS[_ALPHABET.index(c)] for c in word)
    return _wire(letters(x), letters(y))


def decode(prompt):
    """The two operand strings, from kind-1 tokens only."""
    w = tuple(prompt)
    if w[:2] != (V.BOS, _TAG) or w[-1:] != (V.EQ,) or w.count(V.GET) != 1:
        raise ValueError('expected BOS j x GET y EQ')
    sep = w.index(V.GET)
    def word(ids):
        return ''.join(_ALPHABET[V.LETTERS.index(i)] for i in ids)
    return word(w[2:sep]), word(w[sep+1:-1])


def to_text(tokens):
    """Render a token row, including controls and distance symbols (not -100 labels)."""
    words = []
    for t in tokens:
        if not 0 <= t < V.size():
            raise ValueError(f'not an LFC token: {t}')
        words.append(V.VOCAB[t])
    return ' '.join(words)


def from_text(text):
    return tuple(map(V.VOCAB.index, text.split()))


def _draw(s, rng):
    m, n = s.width, s.dose
    ids = rng.integers(V.LETTERS.start, V.LETTERS.stop, size=m+n)
    x, y = ids[:m], ids[m:]
    if m and n and rng.integers(2):
        # Plant an ordered common subsequence on half the rows. Its length is
        # not an answer: accidental matches and cheaper alignments are legal.
        k = rng.integers(min(m, n)+1)
        src = np.sort(rng.choice(m, k, replace=False))
        dst = np.sort(rng.choice(n, k, replace=False))
        y[dst] = x[src]
    return _wire(x.tolist(), y.tolist())


def _labels(tokens, s, native):
    """Advance all rows of one public geometry together. Never read a planted edit script."""
    m, n = s.width, s.dose
    x, y = tokens[:, 2:2+m], tokens[:, 3+m:s.fixed-1]
    table = np.empty((len(x), m+1, n+1), dtype=np.int64)
    table[:, 0, :] = np.arange(n+1)
    table[:, :, 0] = np.arange(m+1)
    ticks = need(s)
    trace = None
    if native:
        trace = np.full((ticks, *tokens.shape), -100, dtype=np.int64)
        trace[:, :, s.fixed:s.length] = V.EMPTY
    for t in range(1, ticks):  # 1-based post-pass; i+j-1=t. No loop on an empty axis.
        i = np.arange(max(1, t+1-n), min(m, t)+1)
        j = t+1-i
        gap = np.minimum(table[:, i-1, j], table[:, i, j-1]) + 1
        sub = table[:, i-1, j-1] + (x[:, i-1] != y[:, j-1])
        values = np.minimum(gap, sub)
        table[:, i, j] = values
        if native:
            # Keep each write on every later tick, including the answer read.
            trace[t-1:, :, s.fixed + (i-1)*n + j-1] = V.Z60.start + values
    target = np.full_like(tokens, -100)
    ans = slice(s.fixed+s.scratch, s.length)
    target[:, ans] = V.EMPTY
    for row, d in zip(target[:, ans], table[:, m, n], strict=True):
        digits = T._digits(str(d))
        row[:len(digits)] = digits
    if native:
        trace[-1, :, ans] = target[:, ans]
    return target, trace


def make_batch(task, n, *, rng, max_len, split='train', sizes=None, bin_weights=None,
               buckets=None, trace=False):
    """One stock canvas bin per fresh batch; trace=True adds trace_target[need,B,L].

    sizes overrides the split with (left length, right length) pairs. By default
    draw uniformly over fitting bins 3/4 of the time and over max-need fitting
    bins 1/4. Explicit bin_weights uses the stock law instead (including force).
    """
    if task != TASK:
        raise ValueError(f'expected {TASK}, not {task!r}')
    n, max_len = _int('n', n, 1), _int('max_len', max_len, 1)
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a numpy.random.Generator')
    bins = specs(split=split, sizes=sizes)
    fitting = [i for i, b in enumerate(bins) if b.length <= max_len]
    if not fitting:
        raise ValueError(f'{TASK} needs max_len >= {min(b.length for b in bins)}, got {max_len}')
    seed = int(rng.integers(1 << 63, dtype=np.uint64))
    # Reuse the stock Philox counter partition without appending to T.TASKS.
    # Edit distance takes the unused high-seed half of the sort key.
    key = seed | (1 << 63)
    selector = T._stream('sort', key, 0)
    if bin_weights is None:
        if selector.integers(4) == 0:
            longest = max(need(bins[i]) for i in fitting)
            fitting = [i for i in fitting if need(bins[i]) == longest]
        p = None
    else:
        p = T._probabilities(bin_weights, bins, fitting)
    s = bins[selector.choice(fitting, p=p)]
    length = T.canvas_length(s.length, max_len, buckets)
    counters = list(range(1, n+1))
    # Stock _pack requires a registered row solver; our wavefront operates on
    # the whole batch. Construct the public canvas before computing any labels.
    tokens = np.full((n, length), V.MASK, dtype=np.int64)
    tokens[:, :s.fixed] = [_draw(s, T._stream('sort', key, c)) for c in counters]
    tokens[:, s.length:] = V.PAD
    kinds = np.repeat(np.array([1, 2, 3, 0], np.int8), [s.fixed, s.scratch, s.answer, length-s.length])
    kind = np.tile(kinds, (n, 1))
    meta = dict(task=task, bin=s.name, seed=seed, row_counters=counters, need=need(s))
    target, states = _labels(tokens, s, trace)
    batch = dict(tokens=tokens, kind=kind, target=target, meta=meta)
    if trace:
        batch['trace_target'] = states
    return batch
