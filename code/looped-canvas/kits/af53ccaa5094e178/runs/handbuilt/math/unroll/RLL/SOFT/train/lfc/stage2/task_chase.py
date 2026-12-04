"""Long pointer chase on a shuffled, fresh function table. CPU; no model/registry changes.

BOS (key successor)* GET (start hhh){2} EQ | (walker hhh){2} | dest dest.
The second query can be absent (EMPTY 000). Node names are opaque table symbols;
thought:r on a walker is a *physical record index*, never a node name. See chase.md.
"""
import numpy as np

from .. import tasks as T, vocab as V
from ..buckets import canvas_length

TASK = 'chase'
SEGMENT_CAP = 256
# 122 one-slot names cover the physical limit. Sample from the SAME alphabet
# at every size: OOD must not introduce symbols the specialist never saw.
_NAMES = (*V.S5, *V.Z60[:2])
_TEXT_IDS = {text: i for i, text in enumerate(V.VOCAB)}
_PLACES = (100, 10, 1)
_Q = 2
_FIELD = 1 + len(_PLACES)  # node (or pointer) and decimal count
# Inclusive upper hop bounds. Within each band, h changes but slot counts don't.
_LADDER = ((2, 8), (4, 12), (8, 20), (16, 32), (32, 52), (64, 88), (96, 112), (112, 117))
_TRAIN = tuple((next(m for hi, m in _LADDER if h <= hi), h) for h in range(1, _LADDER[-1][0] + 1))
_OOD = ((16, 8), (40, 24), (72, 48), (116, 96), (120, 114), (122, 118))


def _positive(x, name):
    if not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(x)


def spec(nodes, hops):
    """Stock bin layout. Reserve h+1 distinct path nodes, a 2-cycle and a decoy."""
    m, h = _positive(nodes, 'nodes'), _positive(hops, 'hops')
    b = T._Bin(f'm{m}/k{h}', m, h, 3 + 2*m + _Q*_FIELD, _Q*_FIELD, _Q)
    if b.fixed > SEGMENT_CAP:
        raise ValueError(f'{b.name} needs {b.fixed} fixed slots, above segment cap {SEGMENT_CAP}')
    if m < h + 4:
        raise ValueError(f'{b.name} needs at least hops+4 nodes for a distinct long path and distractors')
    return b


def specs(*, split='train', sizes=None):
    """Override the default split with public (nodes, hops) pairs, e.g. sizes=[[12,4]]."""
    if split not in ('train', 'val', 'test', 'ood'):
        raise ValueError(f'unknown split {split!r}')
    if sizes is None:
        sizes = _OOD if split == 'ood' else _TRAIN
    bins = tuple(spec(m, h) for m, h in sizes)
    if not bins or len(set(bins)) != len(bins):
        raise ValueError('sizes must be nonempty and contain distinct pairs')
    return bins


def _check_task(task):
    if task != TASK:
        raise ValueError(f'expected task {TASK!r}, got {task!r}')


def bin_lengths(task=TASK, *, split='train', sizes=None):
    _check_task(task)
    return {s.name: s.length for s in specs(split=split, sizes=sizes)}


def need(s):
    """First full-answer tick: init + (SEARCH, VALUE) per hop + commit."""
    if isinstance(s, str):
        name = s.removeprefix('val/').removeprefix('ood/')
        if not name.startswith('m'):
            raise ValueError(f'expected a chase bin mM/kH, got {name!r}')
        m, h = name[1:].split('/k')
        s = spec(int(m), int(h))
    return T.PASS_NEED[TASK](s.dose)


def pass_need(task, name):
    _check_task(task)
    return need(name)


def _prompt(b, rng):
    m, h = b.width, b.dose
    # A path into a cycle, a separate short cycle, then unreachable feeder records.
    # The long question NEVER wraps in its first h transitions, even at h=118.
    short = int(rng.integers(2, min(5, m-h-2) + 1))
    dead = int(rng.integers(1, min(max(1, m//8), m-h-short-1) + 1))
    n = m - short - dead
    names = rng.choice(_NAMES, size=m, replace=False)
    dst = np.empty_like(names)
    dst[:n-1], dst[n-1] = names[1:n], names[rng.integers(1, n)]
    ring = names[n:n+short]
    dst[n:n+short] = np.roll(ring, -1)
    dst[n+short:] = rng.choice(names[:n+short], size=dead)
    order = rng.permutation(m)  # physical record index carries no path/label order
    table = np.column_stack((names[order], dst[order])).ravel().tolist()
    qs = [(int(names[rng.integers(n-h)]), h)]
    if rng.integers(4):
        qs.append((int(rng.choice(ring)), int(rng.integers(1, h+1))))
        rng.shuffle(qs)
    else:
        qs.append((V.EMPTY, 0))
    fields = [t for node, hops in qs for t in (node, *T._fields((hops,), len(_PLACES)))]
    return (V.BOS, *table, V.GET, *fields, V.EQ)


def _labels(x, b, native):
    # Decode just the public wire, not the sampled graph or question roles. Stock
    # _pack hardwires its four-decimal-query solver; this wire has two opaque keys.
    rows = np.arange(len(x))[:, None]
    get = 1 + 2*b.width
    keys, values = x[:, 1:get:2], x[:, 2:get:2]
    record = np.full((len(x), V.size()), -1, dtype=np.intp)
    record[rows, keys] = np.arange(b.width)
    record[:, V.EMPTY] = b.width  # sentinel only for the unused trailing query
    values = np.column_stack((values, np.full(len(x), V.EMPTY)))
    qs = x[:, get+1:b.fixed-1].reshape(len(x), _Q, _FIELD)
    h = (qs[..., 1:] - V.DIGITS.start) @ _PLACES
    if not np.all(h.max(axis=1) == b.dose):
        raise ValueError('wire disagrees with public hop bin')

    path = np.stack(tuple(T.chase_path(lambda node: values[rows, record[rows, node]], qs[..., 0], b.dose)))
    col = np.arange(_Q)
    dest = path[h, rows, col]
    cut = b.fixed + b.scratch
    target = np.full_like(x, -100)
    target[:, cut:b.length] = dest  # EMPTY sentinel is a fixed point
    if not native:
        return {'target': target}

    trace = np.full((need(b), *x.shape), -100, dtype=np.int64)
    age = np.arange(len(trace))[:, None, None]  # 0 = just initialized
    visited = np.minimum(age//2, h)
    node = path[visited, rows, col]
    left = h - visited
    search = (age % 2 == 1) & (left > 0)
    scratch = trace[:, :, b.fixed:cut].reshape(len(trace), len(x), _Q, _FIELD)
    scratch[..., 0] = np.where(search, V.THOUGHT.start + record[rows, node], node)
    scratch[..., 1:] = np.where(h[..., None] > 0, V.DIGITS.start + left[..., None]//_PLACES % 10, V.EMPTY)
    trace[..., cut:b.length] = np.where(age > 2*h, dest, V.EMPTY)  # individual commit/hold
    return {'target': target, 'trace_target': trace}


def make_batch(task, n, *, rng, max_len, split='train', sizes=None, bin_weights=None, buckets=None, trace=False):
    """One fitting bin per batch. trace=True adds labels [need,B,L], never inputs.

    Default mix: 3/4 uniform on fitting sizes, 1/4 uniform on the maximum
    fitting need. Explicit bin_weights override this, with stock validation.
    """
    _check_task(task)
    n, max_len = _positive(n, 'n'), _positive(max_len, 'max_len')
    if not isinstance(rng, np.random.Generator):
        raise TypeError('rng must be a numpy.random.Generator')
    bins = specs(split=split, sizes=sizes)
    fit = [i for i, b in enumerate(bins) if b.length <= max_len]
    if not fit:
        raise ValueError(f'{task} ({split}) needs max_len >= {min(b.length for b in bins)}, got {max_len}')
    if bin_weights is None:
        hi = max(bins[i].dose for i in fit)
        longest = [i for i in fit if bins[i].dose == hi]
        bin_weights = np.ones(len(bins))
        bin_weights[longest] += len(fit)/(3*len(longest))
    p = T._probabilities(bin_weights, bins, fit)
    seed = int(rng.integers(1 << 63, dtype=np.uint64))
    key = seed | (1 << 63)  # disjoint from all stock chase draws
    b = bins[T._stream(task, key, 0).choice(fit, p=p)]
    length = canvas_length(b.length, max_len, buckets)
    counters = list(range(1, n+1))
    x = np.full((n, length), V.PAD, dtype=np.int64)
    x[:, :b.fixed] = [_prompt(b, T._stream(task, key, c)) for c in counters]
    x[:, b.fixed:b.length] = V.MASK
    layout = np.repeat(np.array([1, 2, 3, 0], dtype=np.int8), (b.fixed, b.scratch, b.answer, length-b.length))
    kind = np.broadcast_to(layout, x.shape).copy()
    meta = dict(task=task, bin=b.name, seed=seed, row_counters=counters, need=need(b))
    return dict(tokens=x, kind=kind, meta=meta, **_labels(x, b, trace))


def to_text(tokens):
    """Space-separated stock tokens; includes MASK/PAD if passed a full canvas row."""
    words = []
    for t in tokens:
        if t not in range(V.size()):
            raise ValueError(f'not an LFC token: {t!r}')
        words.append(V.VOCAB[t])
    return ' '.join(words)


def from_text(text):
    return tuple(_TEXT_IDS[word] for word in text.split())
