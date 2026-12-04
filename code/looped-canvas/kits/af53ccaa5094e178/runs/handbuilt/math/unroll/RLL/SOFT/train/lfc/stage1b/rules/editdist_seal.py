"""Input-bound editdist v3. Joint receipt = the two local corner limbs plus
seal/1 in EACH scratch and decimal packet. The fixed A, separator and B
occupy different polynomial columns. Thus same corner need not mean same
seal. A single foreign packet is rejected before the next Bellman update.
D2688: no additional physical width, slot, head or parallel GELU; see the
shared serial prologue/coda and lane costs in isa_seal.SealRail. Post-pack
ABI, opt-in marked kit. No alternate verifier in the judge or STATUS hook.
"""
from .isa_seal import wrap

PARENT = 'c22d27e3e9dd8b1338824746fe41c97cab5f5143aa99913874984da7a9a08b6f'


def compile(ctx):
    return wrap(ctx,'editdist')


def check(canvas):
    from .editdist import check as check_ed
    return check_ed(canvas)
