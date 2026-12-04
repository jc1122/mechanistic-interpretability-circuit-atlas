"""One writer for STATUS. Compile last; never call a Python checker in a tick.

Rule ABI v1: include **ports(skill, active=A, violations=V, unstable=U) in
compile(ctx)['lanes']. These are three logical linear forms evaluated *at
STATUS* from the incoming soft wire. No free post-attention reduction: a
skill must pay for its reads. A = 1 on its covered immutable geometry, <=0
otherwise. V,U >= 0 (including off-wire); on-wire V = 0 iff **all post-tick
scratch and answer factors** are grounded, >=1 on failure. U = 0 iff that
post-tick canvas is a decoded fixed point under another clean tick, >=1
otherwise. Stability excludes STATUS itself. Sum violations, don't average
one wrong slot into a subthreshold leak. Counts needn't be clipped. An
unresolved/absent premise is not success. Ports must not read old HL, a
self-attested OK token, a gold answer, a timer, or a judge. In a one-tick
input-only projection a postcondition can follow from the common writer's
guards (name the proof and test it); alphabet membership is not a guard.
A repair may finish on THIS tick. Comparing to the damaged incoming IDs
would introduce spurious WAITs on first completion (recovery.Judge).

Inactive skills cannot authorize. Missing rule -> WAIT on its wire (NOT a
recovery pass); partial/duplicate reports -> compile error. Only this module
writes STATUS; other rules gate their outputs off this role. For N reporters,
sat(t)=2*(GELU_s(t-.25)-GELU_s(t-.75)), s=64. Score in permission units:
 sum((N+1)*sat(A-V-U) - N*sat(A)); at an active failure its veto outweighs
ALL other permissions. Thus even overlapping applicable checks cannot OR a
failure away. The status-only positional enable suppresses both hinges on
payload slots. One fixed-address head supplies a snapped STATUS role and
unit (2 V, gains 32 and 8 before O with reciprocal reads). No report
counters persist. One default WAIT GELU, four per reporter, two existing
logit directions (EMPTY, HL). Replaces
only the retired Route-A STATUS writes, not the ISA's payload HL transition.
"""

FIELDS = ('active', 'violations', 'unstable')
PREFIX = 'status__'


def ports(skill, *, active, violations, unstable):
    """Publish a whole-skill receipt in the integrator's local lane namespace."""
    from ..compile1b import SKILLS
    if skill not in SKILLS:
        raise ValueError(f'not a public skill: {skill!r}')
    return {f'{PREFIX}{skill}__{k}': v for k, v in
            zip(FIELDS, (active, violations, unstable), strict=True)}


def _reports(lanes):
    from ..compile1b import SKILLS
    grouped = {}
    for key, form in lanes.items():
        owner, local = key.split('.', 1)
        if not local.startswith(PREFIX):
            continue
        skill, field = local[len(PREFIX):].split('__')
        if skill not in SKILLS or field not in FIELDS:
            raise ValueError(f'malformed status port: {key}')
        row = grouped.setdefault(skill, (owner, {}))
        if row[0] != owner or field in row[1]:
            raise ValueError(f'conflicting status authority: {key}')
        row[1][field] = form
    for skill, (_, fields) in grouped.items():
        if fields.keys() != set(FIELDS):
            raise ValueError(f'{skill}: incomplete status report (need {FIELDS})')
    return [fields for _, fields in grouped.values()]


def amplified_read(h, source, gain):
    """Private V lane in natural units with reciprocal consumer scale (build only)."""
    from lfc.handbuilt.single.general_compiler import NT, NP
    scale = max(1., abs(source[:NT]).max() + abs(source[NT:NT+NP]).max())
    port = h.read(source)
    h.v[-1] *= gain*scale
    return port/(gain*scale)


def geometry(ctx):
    """Snap STATUS versus other roles with two immutable keys (no HL test)."""
    from lfc.handbuilt.single.general_compiler import J, ONE, PROMPT, pos
    h = ctx.head('fixed STATUS or header')
    mon, bos, hdr = pos(0, J==0), pos(1, J==0), pos(1, J==1)
    h.q[7], h.k[7] = 100*(2*mon-ONE), bos-hdr
    # The input shock includes the temporary port file. Increase contrast
    # before O and invert it at FC1; otherwise a true one-hot selection can
    # become an indeterminate A/WAIT race on the identity skip.
    return amplified_read(h,bos,32.), amplified_read(h,PROMPT,8.)


def compile(ctx):
    import numpy as np
    from lfc import status_wire, vocab as V
    from lfc.handbuilt.single.general_compiler import logit

    reports = _reports(ctx.rule_lanes)
    mon, unit = geometry(ctx)
    # Removing their output vectors is exact everywhere the old units were
    # closed, irrespective of how large their (no longer relevant) slopes are.
    retired = 0
    for j, (owner, x, y) in enumerate(ctx.units):
        if owner in ('whole-canvas DONE', 'endpoint cancel'):
            if set(np.flatnonzero(y)) - {V.EMPTY, status_wire.DONE}:
                raise ValueError(f'unexpected Route-A STATUS write at {j}')
            ctx.units[j] = owner, x, np.zeros_like(y)
            retired += 1
    if retired != 12:  # pinned compact_done: WAIT + 10 HL units + endpoint cancel
        raise ValueError(f'wrong Route-A monitor ({retired} units)')

    ctx.ramp(mon - .5*unit, logit([V.EMPTY], 16384.))
    hl = logit([status_wire.DONE], 32768.)
    n = len(reports)
    for r in reports:
        for form, weight in ((r['active'], -n), (r['active'] - r['violations'] - r['unstable'], n+1)):
            z = form + 4*(mon - unit)
            ctx.ramp(z - .25*unit, 2*weight*hl)
            ctx.ramp(z - .75*unit, -2*weight*hl)
    return {'skills': [], 'lanes': {}}


def check(canvas):
    """Grounded payload violations (judge only); STATUS never proves itself."""
    from ..checkers import compile_row
    return compile_row(canvas['skill'], canvas['tokens'], canvas['kind']).check(canvas['writable']).violations
