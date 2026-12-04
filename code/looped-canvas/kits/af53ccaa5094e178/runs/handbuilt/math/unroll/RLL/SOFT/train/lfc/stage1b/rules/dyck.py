"""One-tick repair on the stock typed Dyck wires (2n digits, n<=40, no scratch).

Let h[i] be the height halfway across bracket i. From an open walk right,
from a close walk left: the first opposite-parity j with h[j]<=h[i] is the
partner. Before the first return h[j]>=h[i]+1. Types follow from the fixed
valid typed prompt, not from either proposed digit. This is not a recognizer
for malformed inputs. No counter, pointer hold or register in feedback.

Every live operand in the *GELU decision* is an attention value from a fixed
key. In particular neither the field-enable nor the subtracted unit is an
analogue positional projection on the noisy answer residual. Ledger:
* 1 field/schema head / 6 V. The four answer classes (i parity x field)
  select p=2..5, STATUS selects BOS. Header mismatch, scratch[0] or p=43
  outranks either. A reads the winning POSITION, not its token. A separate
  veto covers both non-Dyck and STATUS: an unguarded zero/zero vote bank
  at STATUS otherwise overwrites HL with a digit after a state shock.
* 3 identical OPEN+BOS heads, 43 V total. Eligible keys all have ZERO K,
  so the tied mass u=1/(1+#opens) does not depend on the query scale. Fixed
  position V_j counts earlier opens twice, the current open once and gives
  BOS -(j+.5); that port is h[j]*u. Two other V's indicate an open at the
  final two possible sites, one measures u. No prefix becomes a model input.
* 19 switched copies of that pool, 5 V each: if i//2 is the group's index
  read the same equiweighted set, else select the fixed zero-valued header.
  Two height differences and two opener differences relative to group 19,
  plus the non-header mass. Adding the default group gives the two possible
  h[i]*u and open[i]*u; opposite parity of j picks the right one. Group votes
  supply normalized side-of-i masks. Arbitrary incoming letters in writable
  slots cannot change the denominator or impersonate the header.
* Digit race: a pair of GELUs per candidate/field casts exactly .5u iff
  eligible and h[j]<=h[i]. Units priority falls by 1.5 per pair; votes for
  any single rival digit recur only every 5 pairs (max relative mass .769).
  Tens priority falls by 8 per decade (<=5 voters per decade); default is
  the last possible decade in the search direction. 156 units-field hinges,
  116 tens-field hinges, 4 default-tens GELUs. No private HL writer. Post-
  tick literals depend only on the fixed prompt/slot, so reapplication is a
  decoded fixed point in the ideal discrete calculation. On this geometry
  simultaneous repair never destroys a correct literal or raises the number
  of broken factors. V natural-unit gains (inverse at FC1): A 64, veto 32,
  field/group bits 2048, heights 1024, opening/BOS masses 16384. Without
  these, entry noise in the residual skip outweighs correctly addressed V.
  On other wires the high-gain pools select zero-valued fixed/role sinks so
  their magnitudes need not be paid in the old pre-MLP LayerNorm.
"""

import numpy as np

CAP = 40


def compile(ctx):
    from lfc import vocab as V
    from lfc.handbuilt.single.general_compiler import ANS, J, ONE, PROMPT, logit, pos, token, zero
    from lfc.handbuilt.single import core
    from .monitor import amplified_read as read, ports

    header, bos = pos(1,J==1), pos(1,J==0)
    schema = ctx.head('covered field or veto')
    # A true DYCK header must lose by a *strict* gap. At score zero
    # (position-token cancellation), noise in a query row can select the
    # header instead of its field despite every fixed operand being correct.
    sink = header + 3*(pos(2,J==0)+pos(1,J==CAP+3)) - token([V.DYCK])
    schema.q[5], schema.k[5] = 512*ONE, sink-token([V.DYCK])
    # ONLY the field selector excludes the true header. The switched height
    # pools below need a zero header K so they can select it on inactive groups.
    mon = pos(0,J==0)
    schema.q[7], schema.k[7] = 256*mon, bos
    a = (J%4)*np.pi/2 - core.THETA[6]*(27+J)
    b = (J-2)*np.pi/2 - core.THETA[6]*J
    use = (J>=2)&(J<6)
    schema.q[6], schema.q[14] = pos(3,192*np.cos(a)), pos(3,192*np.sin(a))
    schema.k[6], schema.k[14] = pos(1,use*np.cos(b)), pos(1,use*np.sin(b))
    active = read(schema, bos+pos(1,use), 64.)
    off = read(schema, bos+header+pos(2,J==0)+pos(1,J==CAP+3), 32.)
    cls = [read(schema,pos(1,J==2+k),2048.) for k in range(4)]
    ctx.gate_base(-1e5*active)

    def pool(name, group=None):
        h = ctx.head(name)
        # On admitted keys this entire K is zero, independent of signed query
        # variation. Only the HEADER has a nonzero switching K; its V is zero.
        # High-contrast V must stay QUIET on old wires as well as being
        # gated at FC1: old rules also consume the pre-MLP residual norm.
        h.q[5], h.k[5] = 640*ONE, sink
        h.q[6] = 96*ONE
        h.k[6] = PROMPT + token([V.BOS,*V.OPENS]) + header - 2*ONE
        h.k[7] = header
        h.q[7] = 96*(ONE-2*ANS) if group is None else 96*(ONE-2*pos(3,J//4==group))
        return h

    def height(j):
        p = J-2
        v = 2*((p>=0)&(p<j)) + (p==j).astype(float)
        v[J==0] = -(j+.5)
        return pos(1,v)

    last = CAP-2
    levels, opened = [], []
    for j in range(CAP):
        if j%16 == 0:
            h = pool(f'grounded level {j//16}')
        levels.append(read(h,height(j),1024.))
    u = read(h,bos,16384.)
    for p in (0,1):
        opened.append(read(h,pos(1,J==last+p+2),16384.))

    mid, group_on = list(levels[last:]), []
    for g in range(CAP//2-1):
        h = pool(f'prefix pair {g}', g)
        for p in (0,1):
            j = 2*g+p
            # Never mutate a levels[] form: its same j is also a candidate.
            mid[p] = mid[p] + read(h,height(j)-height(last+p),1024.)
            opened[p] = opened[p] + read(h,pos(1,J==j+2)-pos(1,J==last+p+2),16384.)
        # Never charge scratch[0] or p=43 as an active group.
        group_on.append(read(h,pos(1,(J<43)&(J!=1)),2048.))
    # cls is exactly one-hot on a covered answer. All substantial new V
    # writes are zero on other skills, including their STATUS slot.
    unit = sum(cls)
    group_on.append(unit-sum(group_on))

    def enable(p, field, d):
        op = opened[p]
        return -.125*off + 8*(cls[2*p+field] - unit) + 40*(op-u if d==1 else -op)

    amp = 2.**22
    for p in (0,1):
        for d in (-1,1):
            ctx.ramp(.5*u+enable(p,0,d), logit([V.DIGITS[3 if d==1 else 0]], amp), sharp=65536.)
    for j,b in enumerate(levels):
        p = 1 - j%2  # parity of i for ANY return at j
        less = sum(group_on[:(j+1)//2], start=zero())  # i<j on the admitted parity
        for d in (-1,1):
            if (j==0 and d==1) or (j==CAP-1 and d==-1):
                continue
            side = less if d==1 else unit-less
            for field in (0,1):
                if field==0 and j//10==(3 if d==1 else 0):
                    continue  # default covers this last decade
                if field:
                    weight = 1.5**((CAP-1-j)//2 if d==1 else j//2)
                    digit = j%10
                else:
                    weight = 2.*8.**(2-j//10 if d==1 else j//10-1)
                    digit = j//10
                z = mid[p]-b+enable(p,field,d)+8*(side-unit)
                y = logit([V.DIGITS[digit]], amp*weight)
                ctx.ramp(z+.75*u, y, sharp=65536.)
                ctx.ramp(z+.25*u, -y, sharp=65536.)

    return {'skills':['dyck'], 'lanes':{'unit_mass':u,'mid_even':mid[0],'mid_odd':mid[1],
            **ports('dyck',active=active,violations=zero(),unstable=zero())}}


def check(canvas):
    from ..checkers import compile_row
    if canvas['skill'] != 'dyck':
        raise ValueError('expected a Dyck canvas')
    return compile_row('dyck',canvas['tokens'],canvas['kind']).check(canvas['writable']).violations
