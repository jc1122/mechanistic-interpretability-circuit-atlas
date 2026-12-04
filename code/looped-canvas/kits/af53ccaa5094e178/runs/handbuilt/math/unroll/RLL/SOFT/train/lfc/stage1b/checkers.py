"""Terminal relations on LFC wires. Judge only: no labels, model, pass index or solver traces.

The ABI is a projection: where there is no physical scratch, private intermediate facts
are existential, NOT evidence that the net computed them. Every physical scratch and answer
slot gets a predicate. `c5` changes only the legacy chase terminal encoding. `proof` stores
the longest old-chase question's interior nodes in its k-1 slots. Editdist supports tied
backpointers as well as plain distances on the unmodified public layout.
"""
from dataclasses import dataclass
from functools import cached_property
from typing import Callable, NamedTuple

import numpy as np

from .. import isa, vocab as V


@dataclass(frozen=True)
class Rule:
    parents: tuple[int, ...]  # physical scratch then answer indices, dependency order
    accepts: Callable  # (token, *ACTUALLY OBSERVED parent tokens) -> bool
    literal: int | None = None


@dataclass(frozen=True)
class Verdict:
    local: tuple[bool, ...]
    grounded: tuple[bool, ...]

    @property
    def violations(self):
        return self.grounded.count(False)


class Floor:
    def __init__(self, ns, na):
        self.ns, self.na = ns, na
        self.rules = []

    def add(self, parents, accepts, *, literal=None):
        i = len(self.rules)
        if any(not 0 <= j < i for j in parents):
            raise ValueError('cyclic or missing premise')
        self.rules.append(Rule(tuple(parents), accepts, literal))
        return i

    def at(self, token):
        return self.add((), lambda got: got == token, literal=token)

    @cached_property
    def floor_parents(self):
        # Judge only. In THESE schemas all accepted reps of each parent have
        # the same meaning for this child (node, distance, match/not, etc.).
        # Evaluate the predicates on anchored premises too, to protect a lucky
        # correct field even when its incoming premise has been corrupted. Not
        # a product-of-marginals test of whether an observed CANVAS is coherent.
        values, args = [], []
        for rule in self.rules:
            p = tuple(values[j] for j in rule.parents)
            args.append(p)
            v = rule.literal if rule.literal is not None else next((t for t in range(V.size()) if rule.accepts(t,*p)),None)
            if v is None:
                raise ValueError('unsatisfiable anchored predicate')
            values.append(v)
        return args

    def supported(self, writable):
        return tuple(rule.accepts(t,*p) for t,rule,p in zip(writable,self.rules,self.floor_parents,strict=True))

    def check(self, writable):
        # STATUS has a separate readiness predicate; PAD and fixed keys are not facts.
        if len(writable) != self.ns + self.na or len(writable) != len(self.rules):
            raise ValueError('missing or surplus writable cells')
        raw, ground = [], []
        for i, (rule, token) in enumerate(zip(self.rules, writable, strict=True)):
            ok = token in range(V.size()) and rule.accepts(token, *(writable[p] for p in rule.parents))
            raw.append(bool(ok))
            ground.append(bool(ok and all(ground[p] for p in rule.parents)))
        return Verdict(tuple(raw), tuple(ground))


def decimal(value, width, *, trailing=False):
    s = str(value) if trailing else str(value).zfill(width)
    if value < 0 or len(s) > width:
        raise ValueError('unrepresentable decimal field')
    return tuple(V.DIGITS[int(c)] for c in s) + (V.EMPTY,) * (width-len(s))


def integer(ids):
    n = 0
    for t in ids:
        n = n*10 + V.DIGITS.index(t)
    return n


def _table(f, p, alphabet):
    cut = p.index(V.GET)
    q = p[cut+1:-1]
    stride = 2+f.na
    if len(q) != 2 or (cut-1) % stride or not all(t in alphabet for t in p[1:cut]+q):
        raise ValueError('malformed key/value fields')
    rows = [p[i:i+stride] for i in range(1, cut, stride)]
    hits = [i for i,r in enumerate(rows) if r[:2] == q]
    if len(hits) != 1:
        raise ValueError('query must identify exactly one pre-GET record')
    if not f.ns:
        for t in rows[hits[0]][2:]:
            f.at(t)
        return
    # Optional public witness layout: MATCH or one true reason for exclusion
    # (left differs / right differs). A double mismatch admits either reason.
    if f.ns != len(rows):
        raise ValueError('one table witness per record required')
    hit, left, right = V.THOUGHT[:3]
    for r in rows:
        allowed = {hit} if r[:2] == q else ({left} if r[0] != q[0] else set()) | ({right} if r[1] != q[1] else set())
        f.add((), lambda t, allowed=allowed: t in allowed)
    for j in range(f.na):
        f.add(range(len(rows)), lambda t, *proof, j=j: proof.count(hit) == 1 and t == rows[proof.index(hit)][2+j])


def _chase(f, p, abi):
    cut = p.index(V.GET)
    w = f.na//4
    if w not in (1, 2) or f.na != 4*w or len(p)-cut != 8*w+2:
        raise ValueError('expected four decimal start/hops questions')

    def pairs(ids):
        if len(ids) % (2*w):
            raise ValueError('incomplete chase field')
        return [(integer(ids[i:i+w]), integer(ids[i+w:i+2*w])) for i in range(0, len(ids), 2*w)]

    records, qs = pairs(p[1:cut]), pairs(p[cut+1:-1])
    edge = dict(records)
    if len(edge) != len(records) or set(edge.values()) - edge.keys():
        raise ValueError('not a function on node names')
    qlong = max(range(4), key=lambda q: qs[q][1])
    if qs[qlong][1] != f.ns+1:
        raise ValueError('chase capacity mismatch')

    # Disjoint physical proofs of node x: its name, or a reference to a key column.
    dec = {V.THOUGHT[x]: x for x in edge} | {V.S5[r]: x for r, (x, _) in enumerate(records)}
    start = qs[qlong][0]
    for i in range(f.ns):
        if abi == 'c5':
            f.at(V.THOUGHT[37])  # Schedule.clocks[-1]; not a path certificate!
        elif i == 0:
            f.add((), lambda t: dec.get(t) == edge[start])
        else:
            f.add((i-1,), lambda t, prev: prev in dec and dec.get(t) == edge[dec[prev]])
    for q, (x, h) in enumerate(qs):
        if abi == 'proof' and q == qlong and f.ns:
            for j in range(w):
                f.add((f.ns-1,), lambda t, prev, j=j: prev in dec and t == decimal(edge[dec[prev]], w)[j])
        else:
            # Short paths are virtual anchored edges. Not four invented physical tapes.
            for _ in range(h):
                x = edge[x]
            for t in decimal(x, w):
                f.at(t)


def _dyck(f, p):
    word = p[2:-1]
    h = [0]
    for t in word:
        if t not in (*V.OPENS, *V.CLOSES):
            raise ValueError('not a bracket')
        h.append(h[-1] + (1 if t in V.OPENS else -1))
    # Interior prefixes strictly ABOVE the height before open, not merely balanced
    # endpoints (which would accept crossing pairs or skipping an earlier return).
    arcs = {}
    for i, t in enumerate(word):
        if t not in V.OPENS:
            continue
        j = next((k for k in range(i+1, len(word)) if h[k+1] <= h[i]), None)
        if j is None or h[j+1] != h[i] or word[j] != V.CLOSES[V.OPENS.index(t)]:
            raise ValueError('no typed first return')
        arcs[i], arcs[j] = j, i
    if len(arcs) != len(word):
        raise ValueError('incomplete matching')
    if f.ns:
        if f.ns != len(word):
            raise ValueError('one prefix height per bracket required')
        for i,tok in enumerate(word):
            step = 1 if tok in V.OPENS else -1
            if i == 0:
                f.at(V.THOUGHT[step])
            else:
                f.add((i-1,), lambda t, prev, s=step: t in V.THOUGHT and prev in V.THOUGHT and t == prev+s)
    for i in range(len(word)):
        if not f.ns:
            for t in decimal(arcs[i], 2):
                f.at(t)
            continue
        # First forward/backward return to this arc's base height, using the
        # candidate prefix heights (including type and minimality of the arc).
        for j in range(2):
            def partner(t, *proof, i=i, j=j):
                if any(c not in V.THOUGHT for c in proof):
                    return False
                heights = [0, *(c-V.THOUGHT.start for c in proof)]
                if word[i] in V.OPENS:
                    r = next((v for v in range(i+1,len(word)) if heights[v+1] <= heights[i]), None)
                    valid = r is not None and heights[r+1] == heights[i] and word[r] == V.CLOSES[V.OPENS.index(word[i])]
                else:
                    r = next((v for v in range(i-1,-1,-1) if heights[v] <= heights[i+1]), None)
                    valid = r is not None and heights[r] == heights[i+1] and word[r] == V.OPENS[V.CLOSES.index(word[i])]
                return valid and t == decimal(r,2)[j]
            f.add(range(f.ns), partner)


class Machine(NamedTuple):
    pc: int                  # keep the HALT instruction's address on commit
    regs: tuple
    flag: int
    mem: tuple
    stack: tuple
    halted: bool = False


def initial(program):
    return Machine(0, program.regs, 0, program.memory, ())


def isa_edge(program, state):
    """One architectural instruction, not a C5 microstate or a call to isa.solve."""
    pc, regs, flag, mem, stack, halted = state
    if halted:
        return state
    op, a, b = program.code[pc]
    nxt = pc+1
    regs, mem = list(regs), list(mem)
    if op == 'HALT':
        return state._replace(halted=True)
    if op == 'LOAD':
        regs[a] = b
    elif op == 'MOV':
        regs[a] = regs[b]
    elif op == 'LDI':
        regs[a] = mem[regs[b]]
    elif op == 'STI':
        mem[regs[a]] = regs[b]
    elif op == 'ADD':
        flag, regs[a] = divmod(regs[a]+regs[b], 10)
    elif op == 'CMP':
        flag = int(regs[a] == regs[b])
    elif op in ('JZ', 'JMP'):
        nxt = a if op == 'JMP' or flag else nxt
    elif op == 'CALL':
        if len(stack) >= isa.STACK_DEPTH or nxt >= len(program.code):
            raise ValueError('illegal CALL')
        stack, nxt = (*stack, nxt), a
    elif op == 'RET':
        if not stack:
            raise ValueError('illegal RET')
        stack, nxt = stack[:-1], stack[-1]
    else:
        raise ValueError(op)
    if not 0 <= nxt < len(program.code):
        raise ValueError('illegal instruction address')
    return Machine(nxt, tuple(regs), flag, tuple(mem), stack)


def isa_log_ok(program, records):
    """Optional explicit witness: (logical step, state), any storage order, no gaps/dupes.
    Absorbing HALT permits stutters. A self-consistent suffix without init is not proof.
    """
    states = dict(records := list(records))
    n = len(states)
    if (len(records) != n or set(states) != set(range(n)) or states.get(0) != initial(program)
            or n > 1+isa.BASE*len(program.code)):
        return False
    return all(states[i] == isa_edge(program, states[i-1]) for i in range(1, n)) and states[n-1].halted


def _machine(f, p):
    from ..handbuilt.single.isa_single import Tok
    tk = Tok()
    prog = isa.decode(p)
    state = initial(prog)
    for _ in range(isa.BASE*len(prog.code)):  # public bound; prefix has no slots in C5
        state = isa_edge(prog, state)
        if state.halted:
            break
    else:
        raise ValueError('no anchored HALT')
    r = len(prog.regs)
    for val in state.regs:
        f.at(V.DIGITS[val])
    if f.ns == r+isa.WORKSPACE+3:
        for val in state.mem:
            f.at(V.DIGITS[val])
        for i in range(isa.STACK_DEPTH):
            f.at(tk.I[state.stack[i]] if i < len(state.stack) else V.EMPTY)
            f.at(V.EMPTY)
    elif f.ns != r+3:
        raise ValueError('bad machine workspace')
    f.at(tk.I[state.pc]); f.at(tk.S['HL']); f.at(tk.FL[state.flag])
    f.add((prog.query,), lambda t, reg: t in V.DIGITS and t == reg)


def _editdist(f, p):
    from ..stage2.task_editdist import decode
    a, b = decode(p)
    m, n = len(a), len(b)
    if (f.ns, f.na) != (m*n, 2):
        raise ValueError('editdist layout mismatch')
    # Z60[d], or THOUGHT[3*d+w] for an ACTUAL minimizing predecessor w
    # (up, left, diagonal). The latter encodes an optimal script forest, ties allowed.
    bound = max(m, n)
    decode_id = {V.Z60[d]: d for d in range(bound+1)}
    decode_id.update({V.THOUGHT[3*d+w]: d for d in range(bound+1) for w in range(3)})

    def slot(i, j):
        return (i-1)*n+j-1
    for i in range(1, m+1):
        for j in range(1, n+1):
            coords = ((i-1, j), (i, j-1), (i-1, j-1))
            parents = [slot(u, v) for u, v in coords if u and v]
            def cell(t, *args, coords=coords, mismatch=int(a[i-1] != b[j-1])):
                live = iter(args)
                vals = [decode_id.get(next(live)) if u and v else u+v for u, v in coords]
                if None in vals:
                    return False
                costs = (vals[0]+1, vals[1]+1, vals[2]+mismatch)
                d = decode_id.get(t)
                return d == min(costs) and (t in V.Z60 or costs[(t-V.THOUGHT.start)%3] == d)
            f.add(parents, cell)
    for j in range(2):
        if f.ns:
            f.add((f.ns-1,), lambda t, prev, j=j: prev in decode_id and t == decimal(decode_id[prev], 2, trailing=True)[j])
        else:
            f.at(decimal(m+n, 2, trailing=True)[j])


def compile_row(skill, tokens, kind, *, abi='proof'):
    """Compile judge predicates from the immutable public wire. Never inspect a draft here."""
    if abi not in ('proof', 'c5'):
        raise ValueError('unknown scratch ABI')
    k = np.asarray(kind)
    if k.ndim != 1 or len(tokens) != len(k) or not np.isin(k, (0,1,2,3)).all():
        raise ValueError('expected one unmarked public row')
    p = tuple(int(t) for t in np.asarray(tokens)[k == 1])
    ns, na = int((k == 2).sum()), int((k == 3).sum())
    if p[:1] != (V.BOS,) or p[-1:] != (V.EQ,) or not na:
        raise ValueError('bad public wire')
    if abi == 'c5' and ns and skill not in ('chase','isa','editdist'):
        raise ValueError('unexpected scratch on stock parser wire')
    f = Floor(ns, na)
    if skill in ('copy', 'reverse'):
        word = p[2:-1] if skill == 'copy' else p[2:-1][::-1]
        if len(word) > na:
            raise ValueError('answer truncated')
        if ns:
            if ns != len(word):
                raise ValueError('one source witness per live item required')
            for j,t in enumerate(word):
                src = j if skill == 'copy' else len(word)-1-j
                # Either the value at this index, or the index itself.
                f.add((), lambda got, t=t, src=src: got in (t,V.THOUGHT[src]))
        for j,t in enumerate(word+(V.EMPTY,)*(na-len(word))):
            if ns and j < ns:
                f.add((j,), lambda got, w: got == (p[2+w-V.THOUGHT.start] if w in V.THOUGHT[:ns] else w))
            else:
                f.at(t)
    elif skill in ('s5_table', 'z60_table', 'add_table'):
        _table(f, p, {'s5_table': V.S5, 'z60_table': V.Z60, 'add_table': V.DIGITS}[skill])
    elif skill == 'count':
        cut = p.index(V.GET)
        word, q = p[2:cut], p[cut+1]
        if ns:
            if ns != len(word):
                raise ValueError('one prefix total per item required')
            for i,c in enumerate(word):
                if i == 0:
                    f.at(V.THOUGHT[int(c == q)])
                else:
                    f.add((i-1,), lambda t,prev,b=int(c==q): prev in V.THOUGHT and t in V.THOUGHT and t == prev+b)
            for j in range(2):
                f.add((ns-1,), lambda t,last,j=j: last in V.THOUGHT[:ns+1] and t == decimal(last-V.THOUGHT.start,2)[j])
        else:
            for t in decimal(sum(t == q for t in word), 2):
                f.at(t)
    elif skill == 'sort':
        word = p[2:-1]
        lo = {d: sum(x < d for x in word) for d in V.DIGITS}
        hi = {d: lo[d]+word.count(d) for d in V.DIGITS}
        if ns:
            if ns != 10:
                raise ValueError('ten CDF bins required')
            for d in V.DIGITS:
                i = d-V.DIGITS.start
                if i == 0:
                    f.at(V.THOUGHT[word.count(d)])
                else:
                    f.add((i-1,), lambda t,prev,n=word.count(d): prev in V.THOUGHT and t in V.THOUGHT and t == prev+n)
        for j in range(len(word)):
            if ns:
                def rank(t,*bins,j=j):
                    if t not in V.DIGITS or not all(b in V.THOUGHT for b in bins):
                        return False
                    i = t-V.DIGITS.start
                    return (0 if i==0 else bins[i-1]-V.THOUGHT.start) <= j < bins[i]-V.THOUGHT.start
                f.add(range(ns),rank)
            else:
                f.add((), lambda t, j=j: t in lo and lo[t] <= j < hi[t])
    elif skill == 'bind':
        cut = p.index(V.GET)
        keys = range(2, cut, 2)
        # Last-write-wins prefix fold (only key columns can qualify).
        ptr = None
        for i in keys:
            ptr = i if p[i] == p[cut+1] else ptr
        if ptr is None:
            raise ValueError('unbound query')
        if ns:
            if ns != len(keys):
                raise ValueError('one last-write witness per record required')
            for j,i in enumerate(keys):
                if p[i] == p[cut+1]:
                    f.at(V.THOUGHT[j])
                elif j == 0:
                    f.at(V.EMPTY)
                else:
                    f.add((j-1,), lambda got,prev: got == prev)
            f.add((ns-1,), lambda t,last: last in V.THOUGHT[:ns] and t == p[3+2*(last-V.THOUGHT.start)])
        else:
            f.at(p[ptr+1])
    elif skill == 'dyck':
        _dyck(f, p)
    elif skill == 'chase':
        _chase(f, p, abi)
    elif skill == 'isa':
        _machine(f, p)
    elif skill == 'editdist':
        _editdist(f, p)
    else:
        raise ValueError(f'no checker for {skill}')
    if len(f.rules) != ns+na:
        raise ValueError(f'{skill}: incomplete checker coverage')
    return f
