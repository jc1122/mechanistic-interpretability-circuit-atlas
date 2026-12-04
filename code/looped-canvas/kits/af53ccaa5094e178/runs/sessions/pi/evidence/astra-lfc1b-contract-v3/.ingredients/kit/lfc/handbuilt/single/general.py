"""One stock shared block; addressing and state transitions come entirely from E[token], P[kind,index].

Schema detectors read the wire, not metadata. With three GETs a BOS/GET pool returns zero; with
one GET it returns one. A second head reads the task header *unless a scratch segment exists*,
in which case it reads scratch[0]. Thus an ISA opcode that aliases a language header cannot start
a parser, and chase workspace cannot start the ISA. Its first scratch token is also chase's clock.
"""
from pathlib import Path
import numpy as np

from .general_compiler import Assembly, ANS, SCR, PROMPT, ONE, J, pos, token
from . import core, isa_single as S
from ... import vocab as V, tasks as T

OUT = Path('/tmp/lfc_handbuilt_general')
TASKS = ('isa', 'copy', 'reverse', *T.TABLE_TASKS, 'chase', *T.LANG_TASKS)


def relative(c, name, delta):
    """delta[j] columns back from answer slot j. pre-rotate the per-slot query."""
    h = c.head(name)
    for i, w in enumerate(S.REL_W):
        a = core.THETA[i]*delta
        h.q[i], h.q[i+8] = pos(3, 32*w*np.cos(a)), pos(3, -32*w*np.sin(a))
        h.k[i] = ONE
    return h


def address(c, name, target, center, nominal):
    """Parabolic fixed-column address; cancel the key's RoPE exactly. Only the small
    difference of TWO slow cosines at (query - nominal) perturbs the peak."""
    h = c.head(name)
    for f, q, k, reject in [(7, 2*(target-center*ONE), J-center, 0), (6, -ONE, (J-center)**2, 1e5)]:
        a, b = core.THETA[f]*J, core.THETA[f]*nominal
        h.k[f] = pos(1, k*np.cos(a)) + reject*(ONE-PROMPT)
        h.k[f+8] = pos(1, -k*np.sin(a))
        h.q[f], h.q[f+8] = 120*np.cos(b)*q, -120*np.sin(b)*q
    return h


def assemble(*, fixed_profiles=None, share_wire=False, share_key=False, hop_residue=False,
             share_scan=False, latch_query=False, share_hist=False, merge_string=False):
    from . import general_tables as tables, general_chase as chase, general_lang as lang
    c = Assembly(fixed_profiles=fixed_profiles)
    wire = c.head('BOS/GET multiplicity')
    # Zero keys (NOT identically positive RoPE keys) tie at every distance. The others score -100.
    wire.q[7], wire.k[7] = -100*ONE, ONE-token([V.BOS, V.GET])
    if merge_string:
        wire.k[7]=ONE-token([V.BOS,V.GET,V.EQ])
        count=wire.read(token([V.BOS,V.GET],[4.5,-1.5]))
        end=2*wire.read(pos(1,J))     # BOS+EQ on a string, EQ column = word length+2
    else: count = wire.read(token([V.BOS, V.GET], [3, -1]))
    header = c.head('header or scratch[0]')
    header.q[7], header.k[7] = 100*ONE, pos(1, J == 1) + 2*pos(2, J == 0)
    s = header.read(SCR)
    symbols = dict(copy=[V.COPY], reverse=[V.REVERSE], dyck=[V.DYCK], count=[V.COUNT], sort=[V.SORT], bind=[V.BIND],
                   s5_table=V.S5, z60_table=V.Z60, add_table=V.DIGITS)
    hdr = {name: header.read(token(ids)) for name, ids in symbols.items()}
    # gate = 0 on the named parser's answer slots; <= -1 elsewhere.
    gates = {name: value-ONE - 4*s + ANS-ONE for name, value in hdr.items()}
    gates['chase'] = 4*(s-ONE) + count-ONE
    gates['tables'] = sum(hdr[name] for name in T.TABLE_TASKS)-ONE - 4*s + ANS-ONE
    c.inhibit(range(220), -20000*count)  # exactly zero on the ISA, including its answer
    c.inhibit(range(220, 241), 200*(hdr['copy']+hdr['reverse']-ONE-4*s))
    # Stable state alphabet shared by the search heads, disjoint *on a given wire*.
    schedule = chase.Schedule(tables.TAU_IDS)
    shared = tables.install(c, gates, schedule,share_scan=share_scan)
    chase.install(c, gates, header, schedule, shared, wire_pool=wire if share_wire else None, share_key=share_key,
                  hop_residue=hop_residue,wire_size=3 if merge_string else 2)
    lang.install(c, gates, shared, latch_query=latch_query, share_hist=share_hist)
    if merge_string:
        from . import compact_string
        compact_string.install(c,gates,end)
    return c


def build(mult=1, depth=16, width=512, positions='learned'):
    if positions != 'learned':
        raise ValueError('general uses the inherited ISA segment-role/ROM table; not a FormulaPositions checkpoint')
    return assemble().compile(width=width, mult=mult, depth=depth)
