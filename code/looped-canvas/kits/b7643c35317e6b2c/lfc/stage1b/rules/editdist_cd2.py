"""Edit-distance Bellman wave, code-domain chart v2 (`editdist.cd2`).

Standalone post-pack lowering from the sealed v3 parent (same adapter as
editdist.cd1). The wave, heads, bus and coda are editdist.cd1's; the
inter-tick token code is chase.cd2's `Packet2` (see chase_cd2 for the root
cause and the three changes: PinnedU, DyadicSeal and PilotSnap, and
presence in units of the row's own primary). cd1 failed shifted ternary 1703
by the same first cause: U x1.4967 shrank every CRC tag below the absolute
1/32 floor, `formed` fell at tick 2, and `have = ... * formed` turned every
parent price into erasure 63.

Restore before the min-plus step (unchanged, structural): each scratch row
reads its THREE actual parents (up, left, diagonal) at entry from restored
primaries via eq-incidence, encodes them as 18 price bits on the pre-FF bus,
and the FF restores those bits (`clip(.5+4v)`) before `price(u,l,d,delta)`.
The letter equality `delta` compares restored symbols from the grouped V/O
bus (pilot lane 15 through the same gains). 63 encodes erasure, never zero
cost; an erased interior parent leaves the output unresolved. The proposal
is consumed only through flat-core comparators (`eq` against the output
centres, `ge` for validity), and PilotSnap snaps the written voltages after
this composition, before U.

Heads (16-wide): H0..32 33 immutable letter pairs in 4+4-bit lanes, H33
header, H34 GET address, H35 EQ address, H36 invalid predicate anywhere vs
BOS, H37 actual corner price/presence. D = 38 x 16 = 608 core = physical.
Entry lanes: 466 mass axes + 1 sum electrode + 22 position chips. Pre-FF bus
D+54: 11 own address bits, 24 CRC bits + reset, 18 parent-price bits.
GELUs: 169 = 73 main (60 Z + 10 digits + MASK/EMPTY/DONE) + 96 nibble
memberships. Additional charged combinational work (not GELUs): CRC and
all-field rejection as in chase, 2 extent sums, 3 full-position equality
reductions for the observed parents, 2 immutable letter incidences, signed
local feasibility, integer minimum, decimal coda and the PilotSnap
comparators (row-min over 466 axes + 932 clipped ramps per writable row).
Canonical output is plain Z; alternative scripts are not retained.
"""
from .countsort_cd import lower
from .editdist_cd import EditDistance
from .chase_cd2 import Packet2


class EditDistance2(EditDistance,Packet2):
    pass


def compile(ctx):
    out=lower(ctx,EditDistance2,'editdist.cd2',['editdist'],2688,sealed=True)
    out['lanes']={'mass+sum_electrode':[0,467],'position_pairs':[467,489],'post_O':[0,608],'local_address_crc_reset':[608,644],'parents':[644,662],'voltages_to_PilotSnap':[0,466]}
    return out


def check(canvas):
    from .editdist import check as original_check
    return original_check(canvas)
