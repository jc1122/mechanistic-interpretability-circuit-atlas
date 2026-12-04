"""Fresh CPU problems for the LFC canvas; no stored examples or fit imports.

One bin per batch. Only bins whose entire schema fits max_len are eligible.
A single draw from the caller's RNG keys Philox for this batch.
The key is returned as meta['seed'] (not the initial seed of the caller's RNG).
Counter 0 selects the bin; counters 1..n independently generate the rows.
"""
from collections.abc import Mapping
from functools import partial
from typing import NamedTuple

import numpy as np

if __package__:
    from . import isa, vocab as V
    from .buckets import canvas_length
else:  # Also usable from scripts launched in lfc/.
    import isa
    import vocab as V
    from buckets import canvas_length

# Append only: the index is part of the Philox task key.
DEFAULT_TASKS = ("add", "s5", "chase", "copy", "reverse", "mul", "z60")
TABLE_TASKS = ("s5_table", "z60_table", "add_table")
LANG_TASKS = ('dyck', 'count', 'sort', 'bind')
TASKS = DEFAULT_TASKS + TABLE_TASKS + ('isa',) + LANG_TASKS
_D0 = V.DIGITS.start
_MUL_SCRATCH = 24


# Room estimates, not model inputs or a schedule of transitions. For chase the
# size argument is the hop count of ONE question (max hops for a whole bin);
# for ISA it is the number of executed instructions, including HALT.
ISA_PASSES = 4
HOP_PASSES = 2
PASS_NEED = {
    'copy': lambda n: 1, 'reverse': lambda n: 1,
    **dict.fromkeys(TABLE_TASKS, lambda n: 3),                 # query -> record -> value
    'chase': lambda h: 2 + HOP_PASSES*h, 'isa': lambda s: ISA_PASSES*s,
    'dyck': lambda n: n+1, 'count': lambda n: n+1,           # initialize then scan the word
    'sort': lambda n: n+1, 'bind': lambda n: 3,              # parallel exchanges; key -> last match -> value
    'add': lambda n: n+1, 'mul': lambda n: n*n+n,            # serial carry / schoolbook allowance
    's5': lambda n: (n-1).bit_length(), 'z60': lambda n: (n-1).bit_length(),  # TREE levels
    'sudoku': lambda n: 1,                                   # no stronger established lower bound
}


def pass_need(task, bin_name):
    """Full-answer budget from public bin metadata only; also accepts val/ and ood/ gate keys."""
    name = bin_name.removeprefix('val/').removeprefix('ood/')
    if task == 'chase':
        n = int(name.split('/k')[1])
    elif task == 'sudoku':
        n = 0  # its batch metadata may not be bin-homogeneous
    elif task == 'mul':
        n = int(name.split('x')[0])
    else:
        n = int(name.split('/')[0][1:])
    return PASS_NEED[task](n)


class _Bin(NamedTuple):
    name: str
    width: int  # operand width / word length / number of nodes
    dose: int   # planted carry depth / number of nonidentity factors / max hops
    fixed: int
    scratch: int
    answer: int

    @property
    def length(self):
        return self.fixed + self.scratch + self.answer


def _bins(*, add, group, chase, sequence, mul):
    strings = tuple(_Bin(f"n{w}", w, 0, w + 3, 0, max(sequence)) for w in sequence)
    words = tuple(_Bin(f"n{w}/active{k}", w, k, w + 2, w - 2, 1)
                  for w in group for k in range(max(1, w//4), w + 1, max(1, w//4)))
    graphs = []
    for m, k in chase:
        places = len(str(m - 1))  # one fixed-width decimal field per node or hop
        graphs.append(_Bin(f"m{m}/k{k}", m, k, 3 + places*(2*m + 8), k - 1, 4*places))
    return {
        "add": tuple(_Bin(f"d{w}/" + (f"carry{k}" if k else "iid"), w, k,
                          2*w + 3, w//2, max(add) + 1)
                     for w in add for k in (0, w//2)),
        "s5": words, "z60": words,
        "chase": tuple(graphs),
        "copy": strings, "reverse": strings,
        "mul": tuple(_Bin(f"{w}x{w}", w, 0, 2*w + 3, _MUL_SCRATCH, 2*max(mul)) for w in mul),
    }


# Keep v1 specs first. For the four long-hop bins use the SAME 20-cycle
# (+ fixed point): 9/10 hops on the old 9-cycle would just be 0/1 hops.
_BINS = _bins(add=(4, 12, 16), group=(8, 12, 16, 2, 4, 24, 32),
              chase=((7, 4), (8, 4), (10, 5), (10, 6), (21, 7), (21, 8)),
              sequence=range(4, 33), mul=(2, 4, 6))
_OOD_BINS = _bins(add=range(21, 41), group=(48, 64), chase=((21, 9), (21, 10)),
                  sequence=range(33, 65), mul=(8,))


# Each record maps two operand symbols to one group symbol or two digits
# (carry, units). The query and answer widths do not depend on the product.
for bins, sizes in ((_BINS, (4, 8, 16)), (_OOD_BINS, (32,))):
    for task in TABLE_TASKS:
        ans = 2 if task == 'add_table' else 1
        bins[task] = tuple(_Bin(f't{n}', n, 0, n*(2 + ans) + 5, 0, ans) for n in sizes)


for bins, sizes, peaks in ((_BINS, (4, 8, 16), ((8, 2), (12, 3), (16, 4))),
                           (_OOD_BINS, (24, 32), ((24, 5), (32, 6)))):
    bins['dyck'] = tuple(_Bin(f'n{n}/d{d}', n, d, n+3, 0, 2*n) for n, d in peaks)
    bins['count'] = tuple(_Bin(f'n{n}', n, 0, n+5, 0, 2) for n in sizes)
    bins['sort'] = tuple(_Bin(f'n{n}', n, 0, n+3, 0, n) for n in sizes)
    bins['bind'] = tuple(_Bin(f'n{n}', n, 0, 2*n+5, 0, 1) for n in sizes)


def isa_bin(steps, length, registers, isa_ops='v1'):
    # BOS ROM GET memory GET initial-regs GET result-reg EQ | regs [v2 workspace] IP(2) F | answer
    workspace = isa.WORKSPACE if isa_ops == 'v2' else 0
    return _Bin(f's{steps}', length, steps, 3*length + 16 + registers, registers + workspace + 3, 1)


def _isa_bins(config, split):
    return tuple(isa_bin(k, length, config.registers, config.isa_ops) for k, length in config.sizes(split))


_BINS['isa'] = _isa_bins(isa.Config(), 'train')
_OOD_BINS['isa'] = _isa_bins(isa.Config(), 'ood')


class _Labels(NamedTuple):
    answer: tuple[int, ...]
    scratch: tuple[int, ...] = ()  # no teacher: leave all scratch targets ignored


def _stream(task, seed, counter):
    # Disjoint task keys. Reserve 2**128 Philox blocks per public counter:
    # variable work on one row can never advance the next row's stream.
    key = (TASKS.index(task) + 1) << 64 | seed
    return np.random.Generator(np.random.Philox(key=key, counter=counter << 128))


def _string_prompt(op, spec, rng):
    letters = rng.integers(V.LETTERS.start, V.LETTERS.stop, size=spec.width)
    return (V.BOS, op, *letters.tolist(), V.EQ)


def _number(ids):
    return int("".join(str(i - _D0) for i in ids))


def _digits(s):
    return tuple(_D0 + int(c) for c in s)


# Retain the v1 MSB-first addition wire, including its planted carry law.
_GENERATE = tuple((a, b) for a in range(10) for b in range(10) if a + b >= 10)


def _add_prompt(spec, rng):
    a, b = rng.integers(10, size=(2, spec.width))  # zero-padded operands
    k = spec.dose
    if k:
        # Generate at j, then propagate into k-1 successively higher places.
        j = int(rng.integers(k - 1, spec.width))
        a[j], b[j] = _GENERATE[rng.integers(len(_GENERATE))]
        b[j-k+1:j] = 9 - a[j-k+1:j]
    return (V.BOS, *(a + _D0).tolist(), V.PLUS, *(b + _D0).tolist(), V.EQ)


def _add_labels(prompt):
    plus = prompt.index(V.PLUS)
    total = _number(prompt[1:plus]) + _number(prompt[plus+1:-1])
    return _Labels(_digits(str(total)))


def _mul_prompt(spec, rng):
    # Two BOS-prefixed, equal-width numeral segments. Both operands and the
    # product are LSB first. A w-digit operand has a nonzero last digit.
    ab = rng.integers(10, size=(2, spec.width))
    ab[:, -1] = rng.integers(1, 10, size=2)
    a, b = (ab + _D0).tolist()
    return (V.BOS, *a, V.BOS, *b, V.EQ)


def _mul_labels(prompt):
    mid = prompt.index(V.BOS, 1)
    product = _number(prompt[1:mid][::-1]) * _number(prompt[mid+1:-1][::-1])
    return _Labels(_digits(str(product)[::-1]))


# Port of skiphard_v1's nonidentity bins and programs_s5_v1.trace(TREE).
# Z60 changes only the alphabet and group operation, not the teacher layout.
_RANK = dict(zip(V.PERMS, V.S5, strict=True))


def _group_prompt(group, spec, rng):
    word = np.full(spec.width, group.start)  # identity
    occupied = rng.choice(spec.width, spec.dose, replace=False)
    word[occupied] = rng.integers(group.start + 1, group.stop, size=spec.dose)
    return (V.BOS, *word.tolist(), V.EQ)


def _s5_join(a, b):
    p, q = V.PERMS[a - V.S5.start], V.PERMS[b - V.S5.start]
    return _RANK[tuple(q[i] for i in p)]  # left first, then right


def _s5_interval(word):
    points = range(5)
    for sid in word:
        p = V.PERMS[sid - V.S5.start]
        points = [p[x] for x in points]
    return _RANK[tuple(points)]


def _z60_join(a, b):
    return V.Z60[(a + b - 2*V.Z60.start) % 60]


def _table_prompt(alphabet, spec, rng):
    # A fresh codebook per example: the same pair of wire IDs need not have
    # the same product in two prompts. Only the queried excerpt needs to fit.
    code = rng.permutation(alphabet).tolist()
    size = len(code)
    keys = rng.choice(size * size, spec.width, replace=False)
    records = []
    for key in keys.tolist():
        a, b = divmod(key, size)
        if alphabet == V.S5:
            value = (_s5_join(alphabet[a], alphabet[b]) - alphabet.start,)
        elif alphabet == V.Z60:
            value = ((a + b) % size,)
        else:
            value = divmod(a + b, 10)
        records.append(tuple(code[x] for x in (a, b, *value)))
    query = records[rng.integers(spec.width)][:2]
    return (V.BOS, *(x for row in records for x in row), V.GET, *query, V.EQ)


def _table_labels(prompt, *, answer):
    # Solve ONLY from the wire; neither the codebook nor canonical arithmetic
    # is available to the interpreter.
    cut = prompt.index(V.GET)
    table = {prompt[i:i+2]: prompt[i+2:i+2+answer] for i in range(1, cut, 2 + answer)}
    return _Labels(table[prompt[cut+1:-1]])


def _z60_interval(word):
    return V.Z60[sum(x - V.Z60.start for x in word) % 60]


def _tree_records(word, join):
    level, records = list(word), []
    while len(level) > 1:
        parents = [join(a, b) for a, b in zip(level[::2], level[1::2])]
        records.extend(parents)
        level = parents + (level[-1:] if len(level) % 2 else [])
    return records


def _tree_labels(prompt, *, join, interval):
    word = prompt[1:-1]
    records = _tree_records(word, join)
    # Independent interval check against original factors, not teacher records.
    checked = []
    stride = 1
    while stride < len(word):
        for lo in range(0, len(word) - stride, 2*stride):
            checked.append(interval(word[lo:lo+2*stride]))
        stride *= 2
    if records != checked:
        raise RuntimeError("invalid TREE teacher record")
    return _Labels((checked[-1],), tuple(records[:-1]))  # root only in answer


_s5_labels = partial(_tree_labels, join=_s5_join, interval=_s5_interval)
_z60_labels = partial(_tree_labels, join=_z60_join, interval=_z60_interval)


# Explicit RBT chase. Table, four (start, hops) questions, four destinations.
# New 21-node bins use two decimal places throughout: never alias hop 10 to GET
# or make the answer layout depend on whether a destination is >= 10.
def _fields(values, places):
    return _digits("".join(f"{x:0{places}d}" for x in values))


def _chase_prompt(spec, rng):
    m = spec.width
    places = len(str(m - 1))
    p = rng.permutation(m)
    nxt = np.empty(m, dtype=np.int64)
    nxt[p[0]] = p[0]
    nxt[p[1:]] = np.roll(p[1:], -1)
    order = rng.permutation(m)
    table = np.column_stack((order, nxt[order])).ravel()
    queries = []
    for k in rng.permutation((1, 2, 3, spec.dose)):
        # Old train/seen law: three-hop starts are in the upper half.
        start = int(rng.integers(m//2 if k == 3 else 0, m))
        queries.extend((start, k))
    return (V.BOS, *_fields(table, places), V.GET, *_fields(queries, places), V.EQ)


def chase_path(successor, node, hops):
    """Oracle at k=0..hops. Works on scalar nodes or batches of independent questions."""
    yield node
    for _ in range(hops):
        node = successor(node)
        yield node


def _chase_labels(prompt):
    q = prompt.index(V.GET)
    places = len(prompt[q+1:-1]) // 8  # four questions of two fields each

    def pairs(ids):
        fields = [_number(ids[i:i+places]) for i in range(0, len(ids), places)]
        return zip(fields[::2], fields[1::2], strict=True)

    nxt = dict(pairs(prompt[1:q]))
    answers = []
    for node, hops in pairs(prompt[q+1:-1]):
        *_, dest = chase_path(nxt.__getitem__, node, hops)
        answers.append(dest)
    return _Labels(_fields(answers, places))


def _dyck_prompt(spec, rng):
    # A bounded walk with an exact peak, without rejection. Until the first
    # peak, reserve enough opens to climb there even if the next step closes.
    stack, word = [], []
    left, peaked = spec.width // 2, False
    for _ in range(spec.width):
        d = len(stack)
        must_open = not d or (not peaked and left == spec.dose - d)
        if left and d < spec.dose and (must_open or rng.integers(2)):
            bracket = int(rng.integers(2))
            stack.append(bracket)
            word.append(V.OPENS[bracket])
            left -= 1
            peaked |= len(stack) == spec.dose
        else:
            word.append(V.CLOSES[stack.pop()])
    return (V.BOS, V.DYCK, *word, V.EQ)


def _dyck_labels(prompt):
    stack, partner = [], [0] * (len(prompt) - 3)
    for i, t in enumerate(prompt[2:-1]):
        if t in V.OPENS:
            stack.append((i, V.CLOSES[V.OPENS.index(t)]))
        else:
            if not stack or stack[-1][1] != t:
                raise ValueError('mismatched Dyck closer')
            j, _ = stack.pop()
            partner[i], partner[j] = j, i
    if stack:
        raise ValueError('unclosed Dyck pair')
    return _Labels(_fields(partner, 2))  # fixed two-digit, zero-based indices


def _count_prompt(spec, rng):
    # Balance the requested count (including 0 and n); iid letters alone would
    # mostly train 0/1 and almost never teach a two-digit answer.
    n = spec.width
    q = int(rng.integers(len(V.LETTERS)))
    word = rng.integers(len(V.LETTERS) - 1, size=n)
    word += word >= q
    word[rng.choice(n, rng.integers(n + 1), replace=False)] = q
    return (V.BOS, V.COUNT, *(word + V.LETTERS.start).tolist(), V.GET, V.LETTERS[q], V.EQ)


def _sort_prompt(spec, rng):
    digits = rng.integers(V.DIGITS.start, V.DIGITS.stop, size=spec.width)
    return (V.BOS, V.SORT, *digits.tolist(), V.EQ)


def _bind_prompt(spec, rng):
    keys, values = rng.integers(10, size=(2, spec.width))
    q = int(rng.integers(10))
    a, b, distractor = rng.choice(spec.width, 3, replace=False)
    keys[a] = keys[b] = q
    keys[distractor] = (q + rng.integers(1, 10)) % 10
    writes = np.flatnonzero(keys == q)
    values[writes[-1]] = (values[writes[0]] + rng.integers(1, 10)) % 10  # first write is always wrong
    return (V.BOS, V.BIND, *_fields(np.column_stack((keys, values)).ravel(), 1), V.GET, V.DIGITS[q], V.EQ)


def _bind_labels(prompt):
    cut = prompt.index(V.GET)
    latest = dict(zip(prompt[2:cut:2], prompt[3:cut:2], strict=True))
    return _Labels((latest[prompt[cut+1]],))


_DRAW = {'dyck': _dyck_prompt, 'count': _count_prompt, 'sort': _sort_prompt, 'bind': _bind_prompt,
         "isa": isa.prompt, "add": _add_prompt, "s5": partial(_group_prompt, V.S5), "chase": _chase_prompt,
         "copy": partial(_string_prompt, V.COPY), "reverse": partial(_string_prompt, V.REVERSE),
         "mul": _mul_prompt, "z60": partial(_group_prompt, V.Z60)}
_SOLVE = {'dyck': _dyck_labels, 'count': lambda p: _Labels(_fields((p[2:-3].count(p[-2]),), 2)),
          'sort': lambda p: _Labels(tuple(sorted(p[2:-1]))), 'bind': _bind_labels,
          "isa": isa.solve, "add": _add_labels, "s5": _s5_labels, "chase": _chase_labels,
          "copy": lambda p: _Labels(p[2:-1]), "reverse": lambda p: _Labels(p[2:-1][::-1]),
          "mul": _mul_labels, "z60": _z60_labels}
for task, alphabet in zip(TABLE_TASKS, (V.S5, V.Z60, V.DIGITS), strict=True):
    _DRAW[task] = partial(_table_prompt, alphabet)
    _SOLVE[task] = partial(_table_labels, answer=2 if task == 'add_table' else 1)


def _specs(task, split, scratch_len, isa_config=None):
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")
    if split not in ("train", "val", "test", "ood"):
        raise ValueError(f"unknown split {split!r}; expected train, val, test or ood")
    if not isinstance(scratch_len, (int, np.integer)) or isinstance(scratch_len, bool) or scratch_len < 0:
        raise ValueError("scratch_len must be a nonnegative integer")
    if isa_config is not None:
        if task != 'isa':
            raise ValueError('isa_config requires task isa')
        return _isa_bins(isa_config, split)
    specs = _OOD_BINS.get(task) if split == "ood" else _BINS[task]
    if not specs:
        raise ValueError(f"no {split} bins for {task}")
    if task == "mul" and scratch_len != _MUL_SCRATCH:
        specs = tuple(b._replace(scratch=int(scratch_len)) for b in specs)
    return specs


def bin_lengths(task: str, *, split="train", scratch_len=_MUL_SCRATCH, isa_config=None) -> dict[str, int]:
    """Ordered bin names -> required max_len. max(values) fits the whole split."""
    return {b.name: b.length for b in _specs(task, split, scratch_len, isa_config)}


def _probabilities(weights, specs, fitting):
    if isinstance(weights, Mapping):
        unknown = weights.keys() - {b.name for b in specs}
        if unknown:
            raise ValueError(f"unknown bin_weights keys: {unknown}")
        weights = [weights.get(b.name, 0) for b in specs]
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (len(specs),) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("bin_weights must give one finite nonnegative weight per split bin")
    w = w[fitting]
    peak = w.max()
    if peak == 0:
        raise ValueError("no positive bin_weights on fitting bins")
    w = w / peak  # avoid overflow of sum for large but finite weights
    return w / w.sum()


def _plan(task, rng, max_len, split, bin_weights, scratch_len, isa_config):
    specs = _specs(task, split, scratch_len, isa_config)
    fitting = [i for i, b in enumerate(specs) if b.length <= max_len]
    if not fitting:
        need = min(b.length for b in specs)
        raise ValueError(f"{task} ({split}) needs max_len >= {need}, got {max_len}")
    p = None if bin_weights is None else _probabilities(bin_weights, specs, fitting)
    seed = int(rng.integers(1 << 63, dtype=np.uint64))
    selector = _stream(task, seed, 0)
    i = selector.integers(len(fitting)) if p is None else selector.choice(len(fitting), p=p)
    return seed, specs[fitting[i]]


def make_batch(task: str, n: int, *, rng: np.random.Generator, max_len: int,
               split: str = "train", bin_weights=None, scratch_len: int = _MUL_SCRATCH, buckets=None,
               isa_config=None, isa_trace=False) -> dict:
    """Draw one fitting bin, then n fresh rows. Never truncate.

    train/val/test have identical laws (use independent caller RNGs); only ood
    switches bins. bin_weights=None is uniform. Pass a mapping from bin name
    to weight (omitted = 0), or a vector in bin_lengths(task, split=...) order.
    Weights are restricted to fitting bins then normalized. scratch_len sets
    only mul's unsupervised workspace, including when zero. Optional buckets
    change only allocation, after the original draw using max_len. For ISA,
    isa_config sets ROM/register/step bounds and isa_trace adds label-only
    trace_target[step, row, slot]; neither targets nor metadata are model inputs.
    """
    for name, value in (("n", n), ("max_len", max_len)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if isa_trace and task != 'isa':
        raise ValueError('isa_trace requires task isa')
    seed, spec = _plan(task, rng, max_len, split, bin_weights, scratch_len, isa_config)
    counters = list(range(1, n + 1))
    isa_ops = isa_config.isa_ops if isa_config else 'v1'
    draw = partial(_DRAW[task], isa_ops=isa_ops) if task == 'isa' else _DRAW[task]
    prompts = [draw(spec, _stream(task, seed, c)) for c in counters]

    meta = dict(task=task, bin=spec.name, seed=seed, row_counters=counters)
    return _pack(task, spec, prompts, meta, max_len, buckets, isa_trace=isa_trace, isa_ops=isa_ops)


def _pack(task, spec, prompts, meta, max_len, buckets, *, isa_trace=False, isa_ops='v1'):
    # Build the entire public side before calling any solver. L, answer width
    # and scratch capacity do not consult even len(answer) or teacher presence.
    n = len(prompts)
    length = canvas_length(spec.length, max_len, buckets)  # same schema cap as bin_lengths()
    tokens = np.full((n, length), V.PAD, dtype=np.int64)
    kind = np.zeros(tokens.shape, dtype=np.int8)
    cut = spec.fixed + spec.scratch
    tokens[:, :spec.fixed] = prompts
    tokens[:, spec.fixed:spec.length] = V.MASK
    kind[:, :spec.fixed] = 1
    kind[:, spec.fixed:cut] = 2
    kind[:, cut:spec.length] = 3

    target = np.full(tokens.shape, -100, dtype=np.int64)
    target[:, cut:spec.length] = V.EMPTY
    trace = np.full((spec.dose, n, length), -100, dtype=np.int64) if isa_trace else None
    # Even a HALT-only row on a v2 canvas has memory/stack trace slots.
    solve = partial(_SOLVE[task], workspace=True) if isa_ops == 'v2' else _SOLVE[task]
    for row, prompt in enumerate(prompts):
        gold = solve(prompt)
        if task == 'isa' and len(gold.states) != spec.dose:
            raise ValueError('ISA step bin disagrees with executed instructions')
        if trace is not None:
            trace[:, row, spec.fixed:spec.length] = [s.labels(gold.query) for s in gold.states]
        if len(gold.scratch) not in (0, spec.scratch) or not 1 <= len(gold.answer) <= spec.answer:
            raise ValueError("labels outside the fixed canvas schema")
        if gold.scratch:
            target[row, spec.fixed:cut] = gold.scratch
        target[row, cut:cut+len(gold.answer)] = gold.answer
    batch = dict(tokens=tokens, kind=kind, target=target, meta=meta)
    if trace is not None:
        batch['trace_target'] = trace  # label side only, [executed steps, rows, canvas]
    return batch
