"""Decimal register machine. The assembler, generator and bounded interpreter use no model code."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import NamedTuple

if __package__:
    from . import vocab as V
else:
    import vocab as V

V1_OPS = ('LOAD', 'MOV', 'LDI', 'ADD', 'CMP', 'JMP', 'JZ', 'HALT')
OPS = V1_OPS + ('STI', 'CALL', 'RET')
OP_TAGS = (*V.LETTERS[:8], *V.DIGITS[:3])  # ROM tags a..h, then 0..2; no new token or ISA-range change
BASE = 10
STACK_DEPTH = 2
WORKSPACE = BASE + 2 * STACK_DEPTH  # writable memory + two decimal digits per return address
MAX_LENGTH = 100  # two decimal address digits; halted IP is EMPTY EMPTY, not 99


class Ins(NamedTuple):
    op: str
    a: int = 0
    b: int = 0


class Program(NamedTuple):
    code: tuple[Ins, ...]
    memory: tuple[int, ...]
    regs: tuple[int, ...]
    query: int


def encode(p, length):
    """Right-fill unused ROM with HALT. No operand, output width or slot kind comes from execution."""
    if not 1 <= len(p.code) <= length <= MAX_LENGTH:
        raise ValueError('program does not fit the ISA segment')
    words = []
    for op, a, b in p.code + (Ins('HALT'),) * (length - len(p.code)):
        if op in ('JMP', 'JZ', 'CALL'):
            a, b = divmod(a, BASE)
        words.extend((OP_TAGS[OPS.index(op)], V.DIGITS[a], V.DIGITS[b]))
    return (V.BOS, *words, V.GET, *(V.DIGITS[i] for i in p.memory), V.GET,
            *(V.DIGITS[i] for i in p.regs), V.GET, V.DIGITS[p.query], V.EQ)


def decode(prompt):
    """Decode/validate the public wire alone (no seed, bin, step count or targets)."""
    rom, mem, regs = (i for i, t in enumerate(prompt) if t == V.GET)
    if (prompt[0] != V.BOS or prompt[-1] != V.EQ or not 1 <= (rom-1)//3 <= MAX_LENGTH or
            (rom-1) % 3 or mem-rom != BASE+1 or not 4 <= regs-mem-1 <= 8 or len(prompt)-regs != 3):
        raise ValueError('invalid ISA segment layout')
    digit = V.DIGITS.index
    initial = tuple(map(digit, prompt[mem+1:regs]))
    query = digit(prompt[regs+1])
    if query >= len(initial):
        raise ValueError('invalid result register')
    code = []
    for i in range(1, rom, 3):
        op = OPS[OP_TAGS.index(prompt[i])]
        a, b = map(digit, prompt[i+1:i+3])
        if op in ('JMP', 'JZ', 'CALL'):
            a, b = BASE*a+b, 0
            if a >= (rom-1)//3:
                raise ValueError('jump outside ISA segment')
        elif op == 'RET':
            if a or b:
                raise ValueError('RET takes no operands')
        elif op != 'HALT' and (a >= len(initial) or (op != 'LOAD' and b >= len(initial))):
            raise ValueError('invalid register operand')
        code.append(Ins(op, a, b))
    return Program(tuple(code), tuple(map(digit, prompt[rom+1:mem])), initial, query)


def _state_labels(state, query, workspace=()):
    ip = (V.EMPTY, V.EMPTY) if state.ip is None else tuple(V.DIGITS[i] for i in divmod(state.ip, BASE))
    answer = V.DIGITS[state.regs[query]] if state.ip is None else V.EMPTY
    return (*(V.DIGITS[i] for i in state.regs), *workspace, *ip, V.DIGITS[state.flag], answer)


class State(NamedTuple):  # keep the v1 oracle's public three-tuple, not just its packed labels
    regs: tuple[int, ...]
    ip: int | None
    flag: int

    def labels(self, query):
        return _state_labels(self, query)


class StateV2(NamedTuple):
    regs: tuple[int, ...]
    ip: int | None
    flag: int
    memory: tuple[int, ...]
    stack: tuple[int, ...]  # bottom first; immutable snapshots, not the next tick's live machine

    def labels(self, query):
        used = tuple(V.DIGITS[d] for pc in self.stack for d in divmod(pc, BASE))
        workspace = tuple(V.DIGITS[v] for v in self.memory) + used + (V.EMPTY,) * (2*STACK_DEPTH - len(used))
        return _state_labels(self, query, workspace)


def execute(p, budget, *, workspace=None):
    """Post-instruction states through HALT. Workspace controls trace projection only, never execution."""
    if workspace is None:
        workspace = any(op not in V1_OPS for op, _, _ in p.code)
    regs, ip, flag = list(p.regs), 0, 0
    memory, stack = p.memory, ()
    states = []
    for _ in range(budget):
        if not 0 <= ip < len(p.code):
            raise ValueError('instruction pointer outside program')
        op, a, b = p.code[ip]
        ip += 1
        if op == 'LOAD':
            regs[a] = b
        elif op == 'MOV':
            regs[a] = regs[b]
        elif op == 'LDI':
            regs[a] = memory[regs[b]]
        elif op == 'STI':
            i = regs[a]
            memory = (*memory[:i], regs[b], *memory[i+1:])
        elif op == 'ADD':
            flag, regs[a] = divmod(regs[a] + regs[b], BASE)
        elif op == 'CMP':
            flag = int(regs[a] == regs[b])
        elif op == 'JMP' or op == 'JZ':
            if op == 'JMP' or flag:
                ip = a
        elif op == 'CALL':
            if len(stack) == STACK_DEPTH:
                raise ValueError('return stack overflow')
            if ip >= len(p.code):
                raise ValueError('return address outside program')
            stack, ip = (*stack, ip), a
        elif op == 'RET':
            if not stack:
                raise ValueError('return stack underflow')
            ip, stack = stack[-1], stack[:-1]
        elif op == 'HALT':
            ip = None
        else:
            raise ValueError(f'unknown opcode {op!r}')
        states.append(StateV2(tuple(regs), ip, flag, memory, stack) if workspace else State(tuple(regs), ip, flag))
        if ip is None:
            return states
    raise ValueError(f'ISA program did not HALT within {budget} steps')


class Labels(NamedTuple):
    answer: tuple[int, ...]
    states: list[State | StateV2]
    query: int
    scratch = ()  # standard 2-D target: answer only


def solve(prompt, *, workspace=None):
    p = decode(prompt)
    states = execute(p, BASE * len(p.code), workspace=workspace)  # all generated loops/call plans fit this bound
    return Labels((V.DIGITS[states[-1].regs[p.query]],), states, p.query)


class Loop(NamedTuple):
    trips: int
    body: int

    @property
    def cost(self):
        # Two LOADs, then body/ADD/JZ/JMP; exit omits the final JMP.
        return 1 + self.trips * (self.body + 3)

    def length(self, steps):
        return steps - self.cost + self.body + 5  # includes straight-line work and HALT


@lru_cache(maxsize=1024)
def _loops(steps):
    return tuple(Loop(n, b) for n in range(2, BASE+1)
                 for b in range(min(MAX_LENGTH-6, (steps-2)//n-3) + 1))


@lru_cache(maxsize=1024)
def min_length(steps):
    if not 1 <= steps <= BASE * MAX_LENGTH:
        raise ValueError('ISA step count out of representable range')
    return min((loop.length(steps) for loop in _loops(steps)), default=steps)


@dataclass(frozen=True)
class Config:
    length: int = 8
    registers: int = 4
    min_steps: int = 1
    max_steps: int = 8
    isa_ops: str = 'v1'

    def fields(self):
        fields = asdict(self)
        if self.isa_ops == 'v1':  # keep old recording hashes, resume recipes and report JSON
            del fields['isa_ops']
        return fields

    def __post_init__(self):
        if self.isa_ops not in ('v1', 'v2'):
            raise ValueError('expected ISA ops v1 or v2')
        if not 4 <= self.registers <= 8 or not 1 <= self.length <= MAX_LENGTH:
            raise ValueError('ISA needs 4..8 registers and 1..100 program slots')
        if not 1 <= self.min_steps <= self.max_steps <= BASE*MAX_LENGTH:
            raise ValueError('invalid ISA step-count range')
        need = max(map(min_length, range(self.min_steps, self.max_steps+1)))
        if self.length < need:
            raise ValueError(f'ISA step range needs --isa-length >= {need}')

    def curriculum(self, fraction):
        """Ramp both upper bounds; never ask the sampler for an impossible (length, steps)."""
        hi = self.min_steps + int(fraction * (self.max_steps - self.min_steps))
        lo = min_length(self.min_steps)
        required = max(map(min_length, range(self.min_steps, hi+1)))
        length = max(required, lo + int(fraction * (self.length - lo)))
        return replace(self, length=length, max_steps=hi)

    def sizes(self, split):
        if split == 'ood':
            for scale in (2, 3, 4):
                k, length = self.max_steps * scale, min(MAX_LENGTH, self.length * scale)
                if min_length(k) > length:
                    raise ValueError(f'OOD {k} steps do not fit the ISA address space')
                yield k, length
        else:
            for k in range(self.min_steps, self.max_steps+1):
                yield k, self.length


def trained_config(streams):
    """Use the most recent ISA distribution, including after a stage handoff."""
    return Config(**next((s['isa'] for s in reversed(streams) if 'isa' in s), {}))


@lru_cache(maxsize=1024)
def _call_plans(length, steps):
    # Calling the same body n times saves (n-1)*body_len ROM words vs unrolling.
    # Cost per call: CALL ADD RET (3), or CALL CALL ADD RET RET (5).
    return tuple((ticks, n) for ticks in (3, 5) for n in range(2, (steps-1)//ticks + 1)
                 if steps - (n-1)*(ticks-1) <= length)


def _v2_program(rng, length, steps, registers, data):
    plans = _call_plans(length, steps)
    if plans:
        ticks, calls = plans[rng.integers(len(plans))]
    elif 3 <= steps <= length:
        ticks, calls = 0, 0  # too short to call twice: exercise a store followed by a read
    else:
        return None  # regular bounded block generator handles even the tightest loop bins
    acc, inc, addr, out = rng.choice(registers, 4, replace=False).tolist()
    spare = steps - calls*ticks - 1
    store = spare >= 2
    code = [data() for _ in range(spare - 2*store)]
    sub = len(code) + calls + 2*store + 1  # immediately after main's HALT
    code.extend([Ins('CALL', sub)] * calls)
    if store:
        code.extend((Ins('STI', addr, acc), Ins('LDI', out, addr)))
    code.append(Ins('HALT'))
    if calls:
        if ticks == 5:
            code.extend((Ins('CALL', sub+2), Ins('RET')))  # nested wrapper, both frames live
        code.extend((Ins('ADD', acc, inc), Ins('RET')))
    return Program(tuple(code), tuple(rng.integers(BASE, size=BASE).tolist()),
                   tuple(rng.integers(BASE, size=registers).tolist()), out if store else acc)


def generate(rng, length, steps, registers, *, isa_ops='v1'):
    """Compose blocks with known dynamic cost. No rejection, unbounded search or timeout fallback."""
    if not 4 <= registers <= 8 or not min_length(steps) <= length <= MAX_LENGTH:
        raise ValueError('infeasible ISA program dimensions')
    def draw(n):
        return int(rng.integers(n))

    if isa_ops not in ('v1', 'v2'):
        raise ValueError('expected ISA ops v1 or v2')
    data_ops = OPS[:5] + (('STI',) if isa_ops == 'v2' else ())
    pool = range(registers)
    def data(writable=pool):
        op = data_ops[draw(len(data_ops))]
        return Ins(op, writable[draw(len(writable))], draw(BASE if op == 'LOAD' else registers))

    if isa_ops == 'v2' and rng.random() < .5:
        p = _v2_program(rng, length, steps, registers, data)
        if p is not None:
            return p

    loop = None
    if steps > length or rng.random() < .35:
        choices = [lp for lp in _loops(steps) if lp.length(steps) <= length]
        if choices:
            loop = choices[draw(len(choices))]
    straight = steps - 1 - (loop.cost if loop else 0)
    spare = length - (loop.length(steps) if loop else steps)
    code = []

    def emit(count):
        nonlocal spare
        while count:
            i = len(code)
            if count >= 3 and spare >= 2 and rng.random() < .35:
                # Data-dependent diamond: either arm costs two more ticks.
                code.extend((Ins('JZ', i+3), data(), Ins('JMP', i+5), data(), data()))
                count -= 3
                spare -= 2
            elif spare and rng.random() < .2:
                gap = 1 + draw(min(spare, 3))
                code.append(Ins('JMP', i+gap+1))
                code.extend(data() for _ in range(gap))
                count -= 1
                spare -= gap
            else:
                code.append(data())
                count -= 1

    if loop:
        prefix = draw(straight + 1)
        emit(prefix)
        straight -= prefix
        ctr, one = rng.choice(registers, 2, replace=False).tolist()
        other = [i for i in pool if i not in (ctr, one)]
        code.extend((Ins('LOAD', ctr, BASE-loop.trips), Ins('LOAD', one, 1)))
        start = len(code)
        code.extend(data(other) for _ in range(loop.body))
        code.extend((Ins('ADD', ctr, one), Ins('JZ', len(code)+3), Ins('JMP', start)))
    emit(straight)
    code.append(Ins('HALT'))
    return Program(tuple(code), tuple(rng.integers(BASE, size=BASE).tolist()),
                   tuple(rng.integers(BASE, size=registers).tolist()), draw(registers))


def prompt(spec, rng, *, isa_ops='v1'):
    registers = spec.scratch - 3 - (WORKSPACE if isa_ops == 'v2' else 0)
    return encode(generate(rng, spec.width, spec.dose, registers, isa_ops=isa_ops), spec.width)
