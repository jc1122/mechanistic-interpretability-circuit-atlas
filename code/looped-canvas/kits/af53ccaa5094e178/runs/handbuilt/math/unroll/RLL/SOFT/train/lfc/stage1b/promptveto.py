"""Prompt-validity DONE vetoes on the merged switch block (opus-lfc1b-promptveto-v1, row 211). CPU; no optimizer.

Neon's OOD decks (oodaxes/1) show silent false DONE on prompts the block cannot solve. Each frame reads the prompt
through a field encoder that maps an unseen symbol to code 0, and its DONE reads only the header; on a mixed canvas
PAD restarts `segment_index`, so `Switch.scope` selects two frames and their readouts are summed. Three gold-free
checks of the IMMUTABLE prompt (kind-1 cells) remove those DONEs. They read where the frames read: the scope
selectors (one_skill) and the fixed cells each frame's field encoder takes (alphabet, one_op).

  one_skill  guard on `blocks[0].scope` (an instance override, removed on exit): a row whose selector has more than
             one nonzero entry gets all zeros, so no frame runs on it and nothing is summed; the union coda then gates
             every frame off, the logits are flat and STATUS cannot read DONE. Rows with at most one nonzero selector
             keep g bit for bit (torch.where, no arithmetic).
  alphabet   every fixed cell holds a symbol of the dispatched frame's vocabulary for its segment position: lead
             (segment index 0) BOS, head (index 1) the frame's header or first field, body the frame's data symbols
             plus its structure marks (GET, EQ). Two field-level clauses: count's field shares codes 1..10 between
             LETTERS and DIGITS, so a count prompt's data cells use one alphabet; chase.cd2 knows nodes 0..30, so every
             node field (all table fields, the four query starts) is <= 30, read with 1 or 2 decimal places
             ((EQ - GET - 1) / 8, chase.cd2's own `one`/`two` test).
  one_op     at most one op token per fixed segment: the frame's header op (copy, bind, count, sort, dyck) plus any
             op token (COPY REVERSE DYCK COUNT SORT BIND) that is not one of the frame's data symbols (DYCK..BIND
             alias the letters a..d, which are data for copy, count, isa and editdist).

The STATUS veto (doneveto's convention): at a row's STATUS cell, where DONE outranks EMPTY, DONE and EMPTY swap when
the row's prompt fails alphabet or one_op for the frame the block dispatched it to in this call (frame read from the
guarded selector), or when no single frame was dispatched. STATUS then reads EMPTY with DONE's mass and the loop runs
on. Nothing else changes: when no row fires, logp returns the readout's own tensor.

Countsort is one frame with two rule rows (count, sort), picked by the header at the first segment's index 1.
The rule is integer lookups and sums over vocabulary maps stored as pv.* (int64) in a safetensors file:
  pv.allow   [9, 3, V]  symbol allowed at lead/head/body, per rule row (RULES)
  pv.op      [9, 3, V]  op token counted by one_op at lead/head/body
  pv.alpha   [V]        LETTERS -> 1, DIGITS -> 2 (count's one-alphabet clause)
  pv.single  [9]        1 where the one-alphabet clause applies (count)
  pv.digit   [V]        DIGITS[d] -> d, else -1 (chase's node fields)
  pv.node    [9]        largest node id (chase: 30), else -1 (no node clause)
  pv.rule    [8, V]     frame (integrate4.ORDER) x header symbol -> rule row, -1 = none (the prompt fails alphabet)
Compose (opus-lfc1b-vetoint-v1 05:30 interface): install frameveto first, then this module on the same ExitStack;
the readout then runs raw -> ISA gate -> ISA monitor -> prompt veto. A readout without a block call (bypass) passes
through. Wires are bound by autobind (it chains to the Wire.__init__ it finds, e.g. frameveto's).
rules ABI (rules/README.md): `check(canvas)` is the judge-only adapter below; `compile(ctx)` does not apply (it
targets the D480 rail Assembly, not the Switch block).
"""
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import json
import weakref

import torch

from .. import status_wire, vocab as V
from ..positions import segment_index
from . import recovery as R

SCHEMA = 'lfc.promptveto/1'
NAME = 'promptveto/1'
DONE = status_wire.DONE
ORDER = ('copy', 'tables', 'isa', 'bind', 'countsort', 'dyck', 'chase', 'editdist')  # integrate4.ORDER
RULES = ('copy', 'tables', 'isa', 'bind', 'count', 'sort', 'dyck', 'chase', 'editdist')
LEAD, HEAD, BODY = range(3)
OPS = (V.COPY, V.REVERSE, V.DYCK, V.COUNT, V.SORT, V.BIND)
TERMS = ('claims', 'vetoed', 'alphabet', 'one_op', 'unscoped', 'scope_calls', 'guarded_rows', 'guard_changed')
KEYS = ('allow', 'op', 'alpha', 'single', 'digit', 'node', 'rule')


def spec():
    """rule -> (head symbols, data symbols, body marks, header is an op). The stock prompt formats (tasks.py, isa.py,
    stage2/task_editdist.py); data = the symbols the frame's field encoder gives a nonzero code."""
    L, D, S5, Z = list(V.LETTERS), list(V.DIGITS), list(V.S5), list(V.Z60)
    tags = list(V.LETTERS[:8])  # ISA v1 opcode tags a..h; v2 reuses DIGITS 0..2 in opcode position
    return {
        'copy': ([V.COPY, V.REVERSE], L, [V.EQ], True),             # BOS COPY|REVERSE w EQ
        'tables': (S5 + Z + D, S5 + Z + D, [V.GET, V.EQ], False),   # BOS (a b v..)* GET qa qb EQ
        'isa': (tags + D, tags + D, [V.GET, V.EQ], False),          # BOS (op a b)* GET mem GET regs GET q EQ
        'bind': ([V.BIND], D, [V.GET, V.EQ], True),                 # BOS BIND (k v)* GET q EQ
        'count': ([V.COUNT], L + D, [V.GET, V.EQ], True),           # BOS COUNT w GET q EQ
        'sort': ([V.SORT], D, [V.EQ], True),                        # BOS SORT d EQ
        'dyck': ([V.DYCK], [*V.OPENS, *V.CLOSES], [V.EQ], True),     # BOS DYCK brackets EQ
        'chase': (D, D, [V.GET, V.EQ], False),                      # BOS fields GET 8 fields EQ
        'editdist': ([V.LETTERS[-1]], L, [V.GET, V.EQ], False),     # BOS j x GET y EQ
    }


class Rules:
    """The prompt rule: vocabulary maps (int64) and the integer circuit over a prompt (see the module docstring)."""
    def __init__(self, allow, op, alpha, single, digit, node, rule):
        self.allow, self.op, self.alpha, self.single, self.digit, self.node, self.rule = (
            torch.as_tensor(x, dtype=torch.long) for x in (allow, op, alpha, single, digit, node, rule))

    @classmethod
    def build(cls, n=None):
        n = V.size() if n is None else n; s = spec(); nr = len(RULES)
        allow = torch.zeros(nr, 3, n, dtype=torch.long); op = torch.zeros(nr, 3, n, dtype=torch.long)
        single = torch.zeros(nr, dtype=torch.long); node = torch.full((nr,), -1, dtype=torch.long)
        for r, name in enumerate(RULES):
            head, data, marks, hop = s[name]
            allow[r, LEAD, V.BOS] = 1; allow[r, HEAD, head] = 1; allow[r, BODY, data + marks] = 1
            if hop: op[r, HEAD, [x for x in head if x in OPS]] = 1
            op[r, BODY, [x for x in OPS if x not in data]] = 1
        single[RULES.index('count')] = 1; node[RULES.index('chase')] = 30
        alpha = torch.zeros(n, dtype=torch.long); alpha[list(V.LETTERS)] = 1; alpha[list(V.DIGITS)] = 2
        digit = torch.full((n,), -1, dtype=torch.long); digit[list(V.DIGITS)] = torch.arange(10)
        rule = torch.full((len(ORDER), n), -1, dtype=torch.long)
        for f, name in enumerate(ORDER):
            if name == 'countsort': rule[f, V.COUNT], rule[f, V.SORT] = RULES.index('count'), RULES.index('sort')
            else: rule[f] = RULES.index(name)
        return cls(allow, op, alpha, single, digit, node, rule)

    def tensors(self):
        return {f'pv.{k}': getattr(self, k).contiguous() for k in KEYS}

    def chase_bad(self, ids, fixed, start, b, r):
        """Node clause on row b (first fixed segment): places from (EQ - GET - 1) / 8 in {1, 2}; every table field and
        query start <= pv.node[r]. Unparsable -> True."""
        cols = torch.nonzero(fixed[b]).flatten().tolist(); seg = []
        for c in cols:
            if seg and bool(start[b, c]): break
            seg.append(int(ids[b, c]))
        if V.GET not in seg or V.EQ not in seg[seg.index(V.GET):]: return True
        g = seg.index(V.GET); e = g + seg[g:].index(V.EQ); q = e - g - 1
        if q % 8 or q // 8 not in (1, 2): return True
        p = q // 8; dig = [int(self.digit[x]) for x in seg[1:g] + seg[g + 1:e]]
        if min(dig, default=0) < 0 or (g - 1) % p: return True
        val = [int(''.join(map(str, dig[i:i + p]))) for i in range(0, len(dig), p)]
        ntab = (g - 1) // p; nodes = val[:ntab] + val[ntab::2]
        return max(nodes, default=0) > int(self.node[r])

    def table(self, ids, kind):
        """-> (alphabet, one_op): bool [B, 8], True = the row's prompt fails that term for frame ORDER[f]."""
        ids, kind = ids.long(), kind.long(); B, T = ids.shape
        fixed = kind == 1; sidx = segment_index(kind, T); cls = sidx.clamp_max(2)
        start = fixed & (sidx == 0); run = start.long().cumsum(1) * fixed
        hc = fixed & (sidx == 1) & (run == 1)
        head = torch.where(hc.any(1), ids.gather(1, hc.long().argmax(1, keepdim=True))[:, 0], torch.full((B,), V.PAD))
        a = self.alpha[ids] * (fixed & (cls == BODY))
        mixed = (a == 1).any(1) & (a == 2).any(1)
        alph = torch.zeros(B, len(ORDER), dtype=torch.bool); one = torch.zeros_like(alph)
        for f in range(len(ORDER)):
            r = self.rule[f][head]; rr = r.clamp_min(0)[:, None]
            bad = (fixed & (self.allow[rr, cls, ids] == 0)).any(1) | (r < 0) | ((self.single[rr[:, 0]] == 1) & mixed)
            for b in torch.nonzero((r >= 0) & (self.node[rr[:, 0]] >= 0)).flatten().tolist():
                bad[b] |= self.chase_bad(ids, fixed, start, b, int(r[b]))
            cnt = torch.zeros(B, T + 1, dtype=torch.long).scatter_add_(1, run, self.op[rr, cls, ids] * fixed)
            alph[:, f] = bad; one[:, f] = cnt[:, 1:].amax(1) > 1
        return alph, one


def save(rules, path, meta=None):
    from safetensors.torch import save_file
    md = dict(schema=SCHEMA, rules=NAME, order=json.dumps(ORDER), rule_rows=json.dumps(RULES), terms=json.dumps(TERMS),
              vocab_size=str(int(rules.alpha.numel())), **({} if meta is None else {k: str(v) for k, v in meta.items()}))
    save_file(rules.tensors(), str(path), metadata=md)
    return sha256(path)


def load(path):
    from safetensors import safe_open
    with safe_open(str(path), 'pt') as f:
        meta = dict(f.metadata())
        if meta.get('schema') != SCHEMA: raise ValueError('not a promptveto file')
        if json.loads(meta['order']) != list(ORDER) or json.loads(meta['rule_rows']) != list(RULES):
            raise ValueError('promptveto: frame order or rule rows differ')
        t = {k: f.get_tensor(f'pv.{k}') for k in KEYS}
    return Rules(**t), meta


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


class PromptVeto:
    """The guard and the STATUS veto on a Switch model m (`with PromptVeto(m, rules):`, entered AFTER any other logp
    veto, e.g. frameveto's). Wires are looked up by their `valid` tensor (autobind() or bind() first); only their
    prompt ids and kinds are kept (weakly keyed), the verdict tables are computed at the first DONE claim."""
    def __init__(self, m, rules, *, fired=None):
        self.m, self.rules = m, rules; self.b = m.blocks[0]
        if not hasattr(self.b, 'frames') or tuple(self.b.frames) != ORDER: raise ValueError('promptveto: not a Switch block')
        self.fired = Counter() if fired is None else fired
        self.wires = {}; self.rc = self.g = None

    def bind(self, w):
        for k in [k for k, e in self.wires.items() if e[0]() is None]: del self.wires[k]
        self.wires[id(w.valid)] = [weakref.ref(w.valid), w.init_ids, w.k, None]
        return self

    def __enter__(self):
        self.hook = self.b.register_forward_pre_hook(self._block)
        self.prev = vars(self.b).get('scope'); base = self.b.scope
        def scope(z, valid):
            g = base(z, valid); n = (g != 0).sum(-1, keepdim=True)
            out = torch.where(n <= 1, g, torch.zeros_like(g)); self.g = out
            k = int((n > 1).sum()); self.fired['scope_calls'] += 1
            if k: self.fired['guarded_rows'] += k; self.fired['guard_changed'] += 1
            return out
        self.b.scope = scope
        self.had = 'logp' in vars(self.m.ends); self.orig = self.m.ends.logp; self.m.ends.logp = self.logp
        return self

    def __exit__(self, *exc):
        self.hook.remove()
        if self.prev is None: del self.b.scope
        else: self.b.scope = self.prev
        if self.had: self.m.ends.logp = self.orig
        else: del self.m.ends.logp

    def _block(self, _, args):
        self.rc = (args[1], args[2], args[3]); self.g = None

    def verdict(self, valid):
        e = self.wires.get(id(valid))
        if e is None or e[0]() is not valid: raise KeyError('promptveto: unbound wire (use autobind or bind)')
        if e[3] is None: e[3] = self.rules.table(e[1], e[2])
        return e[3]

    def logp(self, h, temperature):
        lp = self.orig(h, temperature)
        if self.rc is None: return lp  # no block call for this readout (bypass): no frame ran, nothing to veto
        valid, rows, cols = self.rc; g = self.g; self.rc = self.g = None
        B, T = lp.shape[:2]; bi = torch.arange(B)
        first = torch.full((B,), T, dtype=torch.long).scatter_reduce(0, rows.long(), cols.long(), 'amin')
        sc = first.clamp_max(T - 1)
        claim = (first < T) & (lp[bi, sc, DONE] > lp[bi, sc, V.EMPTY]).detach()
        if not bool(claim.any()): return lp
        fr = torch.full((B,), -1, dtype=torch.long)
        if g is not None:
            seqs = rows.unique_consecutive().long(); nz = g != 0
            fr[seqs] = torch.where(nz.sum(-1) == 1, nz.long().argmax(-1), torch.full_like(seqs, -1))
        alph, one = self.verdict(valid); f = fr.clamp_min(0)
        a = alph[bi, f] & (fr >= 0); o = one[bi, f] & (fr >= 0); u = fr < 0
        fire = claim & (a | o | u)
        self.fired['claims'] += int(claim.sum())
        if not bool(fire.any()): return lp
        self.fired['vetoed'] += int(fire.sum()); self.fired['alphabet'] += int((fire & a).sum())
        self.fired['one_op'] += int((fire & o).sum()); self.fired['unscoped'] += int((fire & u).sum())
        out = lp.clone(); r, c = bi[fire], sc[fire]
        x, y = lp[r, c, DONE], lp[r, c, V.EMPTY]
        out[r, c, DONE], out[r, c, V.EMPTY] = y, x
        return out


@contextmanager
def autobind(mon):
    """Bind every recovery.Wire built on mon.m while active; chains to the Wire.__init__ it finds."""
    init = R.Wire.__init__

    def wrapped(w, model, *a, **k):
        init(w, model, *a, **k)
        if model is mon.m: mon.bind(w)
    R.Wire.__init__ = wrapped
    try:
        yield mon
    finally:
        R.Wire.__init__ = init


def install(m, path=None, *, rules=None, fired=None, stack=None):
    """The prompt vetoes on m for good: (ExitStack, monitor). stack: push onto an existing ExitStack (frameveto's, so
    one close() unwinds both, LIFO)."""
    if rules is None: rules = load(path)[0]
    st = ExitStack() if stack is None else stack
    mon = PromptVeto(m, rules, fired=fired); st.enter_context(mon)
    return st, mon


def check(canvas, rules=None):
    """rules ABI v1 adapter (judge only): prompt-validity violations of one unmarked row, for the frame serving
    canvas['skill'] (integrate4.FRAME_OF): alphabet + one_op, 0 or 1 each. An unknown skill counts as one violation."""
    from . import integrate4 as I
    rules = Rules.build() if rules is None else rules; f = I.FRAME_OF.get(canvas['skill'])
    if f is None: return 1
    ids, kind = status_wire.attach(torch.as_tensor(canvas['tokens'])[None].long(), torch.as_tensor(canvas['kind'])[None].long())
    alph, one = rules.table(ids, kind); i = ORDER.index(f)
    return int(alph[0, i]) + int(one[0, i])
