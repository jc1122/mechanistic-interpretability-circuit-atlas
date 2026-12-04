"""Input-bound chase v3. Joint receipt = native terminal/column check plus
seal/1 on each field packet. See isa_seal.SealRail for every lane and stage.
The order-sensitive input sum includes both shuffled records and requests;
a permutation does not drop out of the checksum. On foreign receipt replay
from the immutable keys, never use its (genuine) terminal-URI colour alone.
D768: serial transport time-shares the core, zero extra slots, bank heads
or parallel GELUs. Post-pack ABI, opt-in loader; monitor remains sole writer.
"""
from .isa_seal import wrap

PARENT = '6cf4cd0bd350f0267249cd4512433a1acb8e2339142fd749a1ef5c1c7c1b39ee'


def compile(ctx):
    return wrap(ctx,'chase')


def check(canvas):
    from .chase import check as check_chase
    return check_chase(canvas)
