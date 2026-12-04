"""certfinal-v3 kit 6: bar 4 on the `stack` scope with railquant-v1's full guard deck (reviewer 22:35 CET 2026-12-03).

Every quant.jobs() setting (51: nearest / shift / stochastic / jitter, seeds 1701-1703, row8 / ternary, act8 on/off) at
kit 5's guarded Q bins, 1,024 rows, with the WHOLE stack projected by railquant-v1's rules, extended to the variants:
  * block gains (named_parameters): frame-local role groups (frame, owner type.leaf: railquant's A4b repair), one row
    per group, quant.rounded with the setting's variant; named draws seed_for(seed, 'weight-grid', G), G = the
    parameter's own name for a one-member group (exactly kit 5's draw for that scalar), else the group key;
  * block buffers and guard files (part, veto, pv, sv): digital constants are bit electrodes (integers: two's
    complement; dyadic floats: bits of 8x; powers of two: sign, exponent and nonzero bits), each bit +-1 on the
    setting's grid and variant (named draws per tensor), decoded by sign; the decode must equal the original, else the
    unit fails. A float block buffer that is none of these is analog: the grid per row, the variant, named draws;
  * analog guard values: gate.thresholds, one role group per finite threshold, the variant (named draws per role);
    kat.*.soft is the known-answer case's recorded canvas (state, reviewer 22:35: re-record on the deployed grid): FP32.
    Any other analog guard tensor fails the unit;
  * executing literals: the dyadic ones are exact rails (a4b_stack.LITERALS). The two non-dyadic ones, VoltageNorm's 8/7
    and the reading (Shared)Electrodes' read gain 8 ln 8 / sqrt(r), in the block and in the part (frame-veto twin), are
    carried as ROW SCALES (LITERAL_RULE, reviewer GO 01:23 CET 12-04, certfinal-v3 fix route): an explicit FP32 scale
    with no code, like every row's scale in railquant's codec4 pack, so no one-value ternary role is left and the
    value is exact on every grid and variant (the stock code path). kit 6t's rule ('role': one-value role group per frame
    instance, literal_label, the variant, named draws) failed bar 4 on isa grids 9/10/15/19/20/44/45;
  * certfinal.on_device also copies the float buffers (certfinal-v2 22:40 CET bug) and the projected literals, and
    asserts every device buffer equals the projected CPU buffer.
Activation INT8 (block seams and the twin) is certfinal.q_unit's, unchanged. The FP32 baseline (grid 0) runs first per
frame (part) on the original files; each grid runs with its projected guard files swapped into certfinal.NET.

Actions (certfinal.py stays unchanged and is imported from the stage root, the cwd):
    python a4c.py census STAGE.json NETS.json          (CPU job: the projection census of all 51 settings, no eval)
    python a4c.py smoke STAGE.json NETS.json ROWS FRAMES GRIDS   (CPU job: a4 units at ROWS rows, a screen only)
    python a4c.py run ...                              (the kit-6 cell: certfinal.py run with unit kind a4)
    python a4c.py run --cf CF --engine E ...           (kit 6t, reviewer 23:16 CET: certspeed-v2's driver under the a4
                                                       units; per unit, engine memo for the isa frame (kit 5m's engine)
                                                       and E (tmemo) for every other unit, par included)
    python a4c.py runcpu STAGE.json NETS.json ARGS...  (CPU job: the stage and nets unpacked, then `run ARGS`; smoke)
"""
import base64
import collections
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time

KIT5 = 'runs/sessions/pi/evidence/opus-lfc1b-certfinal-v1/kit5'
STAGE5_SHA = 'af53ccaa5094e1781235865d850f32160d913659530d0b49e58f00b8d4ab47c0'
DROP7_SHA = '1d78759d5cb1d6d894e6d01d54e2359df6b7241b111a27f63f002481fb36c90e'   # certspeed-v2 drop7: kit 5's files + tmemo
CS2 = 'runs/sessions/pi/evidence/fable-lfc1b-certspeed-v2'
NETS_SHA = 'b7e145339b883577865fc38dd5535664e5028f2b1ecc10fb2fb107c6537bec04'
FILES = dict(block='block.safetensors', part='part.safetensors', veto='veto.safetensors', pv='pv.safetensors', sv='sv.safetensors')
GUARDS = ('part', 'veto', 'pv', 'sv')
FRAMES = ('copy', 'tables', 'isa', 'bind', 'countsort', 'dyck', 'chase', 'editdist')
DRAW_KEY = 'opus-lfc1b-certfinal-v1'
# the kit-6 grids: census2 (receipts/census2, Condor 60478): the 24 settings whose projected stack differs from kit 5's
GRIDS = [7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 37, 38, 39, 40, 42, 43, 44, 45, 47, 48, 49, 50]
LITERAL_RULE = 'row_scale'   # 'row_scale' (kit 6f) or 'role' (kit 6t, failed isa): see the module docstring
cf = None
ORIG = {}
_GUARD, _BLOCKREP = {}, {}


# ------------------------------------------------------------------ the projection

def qmax(mode):
    return 1 if mode == 'ternary' else 127


def gen(seed, label):
    import torch
    from lfc.stage1b import corrupt
    return torch.Generator().manual_seed(corrupt.seed_for(seed, 'weight-grid', label))


def frame_of(name):   # a4b_stack.py's frame-local role groups (74 groups for the 77 gains)
    return next((p for p in name.split('.') if p in FRAMES), 'shared')


def cls_of(model, name):
    return type(model.get_submodule(name.rsplit('.', 1)[0])).__name__ + '.' + name.rsplit('.', 1)[1]


def bits_ok(v, mode, variant, seed, label):
    """Integers v (int64) as bit electrodes: two's complement over nb bits, each +-1, quant.rounded with the variant (one
    row per value), decoded by sign. -> decode equals v."""
    import torch
    from lfc.stage1b import quant as Q
    v = v.reshape(-1).to(torch.int64)
    if v.numel() == 0:
        return True
    nb = max(1, int(v.abs().max()).bit_length() + 1)
    k = torch.arange(nb, dtype=torch.int64)
    b = ((v[:, None] >> k) & 1).to(torch.float32)*2 - 1
    g = Q.rounded(b, qmax(mode), variant, gen(seed, 'bits:' + label))
    d = ((g > 0).to(torch.int64) << k).sum(1)
    d = torch.where(d >= (1 << (nb-1)), d - (1 << nb), d)
    return bool(torch.equal(d, v))


def kind_of(x):
    """int / dyadic / pow2 / analog for a float tensor (its finite entries)."""
    import torch
    f = x[x.isfinite()].double()
    if bool((f.round() == f).all()):
        return 'int'
    if bool(((f*8).round() == f*8).all()):
        return 'dyadic'
    nz = f[f != 0]
    if bool((torch.frexp(nz).mantissa.abs() == .5).all()):
        return 'pow2'
    return 'analog'


def digital_ok(x, kind, mode, variant, seed, label):
    """A digital float tensor as bit electrodes; True iff every decode equals x (finite entries; sentinels kept)."""
    import torch
    f = x[x.isfinite()].double()
    if kind == 'int':
        return bits_ok(f.round().to(torch.int64), mode, variant, seed, label)
    if kind == 'dyadic':
        v8 = (f*8).round().to(torch.int64)
        return bits_ok(v8, mode, variant, seed, label) and bool(torch.equal(v8.double()/8, f))
    if kind == 'pow2':
        m, e = torch.frexp(f)
        sign, nz = (m < 0).to(torch.int64), (f != 0).to(torch.int64)
        ok = all(bits_ok(t, mode, variant, seed, label + ':' + n) for t, n in ((sign, 's'), (e.to(torch.int64), 'e'), (nz, 'z')))
        back = torch.where(nz.bool(), torch.ldexp((1 - 2*sign).double()*.5, e), torch.zeros_like(f))
        return ok and bool(torch.equal(back, f))
    raise ValueError(kind)


def grid_rows(t, mode, variant, g):
    """The grid per row on the finite entries (NaN/inf sentinels kept), with the variant."""
    from lfc.stage1b import quant as Q
    if t.numel() == 0:
        return t.clone()
    if t.dim() == 0:
        return grid_rows(t.reshape(1), mode, variant, g).reshape(())
    fin = t.isfinite()
    if bool(fin.all()):
        return Q.rounded(t, qmax(mode), variant, g)
    o = t.clone(); o[fin] = Q.rounded(t[fin].reshape(-1), qmax(mode), variant, g)
    return o


def _patch_class(cls):
    """Per-instance literal override on a literal-bearing class (idempotent); unset -> the stock method, unchanged."""
    import math
    from torch.nn import functional as F
    if cls.__dict__.get('_a4c_patched'):
        return
    if cls.__name__ == 'VoltageNorm':
        bit, fwd = sys.modules[cls.__module__].bit, cls.forward

        def forward(self, x):
            c = self.__dict__.get('_a4c_c87')
            if c is None:
                return fwd(self, x)
            z = self.levels(x); value = -bit(8*z)/8-(7/8)*bit((z-1/8)*c)
            return F.pad(F.pad(value, (0, 52)).flatten(-2), (0, self.D-self.r*(self.K+52)))
        cls.forward = forward
    elif cls.__name__ in ('Electrodes', 'SharedElectrodes'):
        stock = cls.__dict__['weight']; shared = cls.__name__ == 'SharedElectrodes'

        def weight(self):
            rg = self.__dict__.get('_a4c_rg')
            if rg is None or not self.reading:
                return stock.fget(self)
            code = F.one_hot(self.index, self.K).to(self.gain.dtype)
            pilot = code.new_full((len(code), 1), 0.)
            gain = self.gain.expand(self.r, 1) if shared else self.gain
            g = rg*F.normalize(gain, dim=0)
            w = F.pad(torch_cat((code, pilot), -1), (0, 51))[:, None]*g
            return F.pad(w.flatten(1), (0, self.D-self.r*(self.K+52)))
        cls.weight = property(weight)
    else:
        raise ValueError('no literal rule for ' + cls.__name__)
    cls._a4c_patched = True


def torch_cat(*a, **k):
    import torch
    return torch.cat(*a, **k)


def literal_values(mod):
    """The non-dyadic executing literals of one module instance: {attr: FP32 value}."""
    import math
    n = type(mod).__name__
    if n == 'VoltageNorm':
        return {'_a4c_c87': 8/7}
    if n in ('Electrodes', 'SharedElectrodes') and mod.reading:
        return {'_a4c_rg': 8*math.log(8)/math.sqrt(mod.r)}
    return {}


def literal_label(prefix, name, attr):
    """The role group (named draw) of a literal: frame-local, as railquant's gains. A block literal is its own group per
    frame instance. The part is the frame veto's twin, the isa frame's copy (frameveto.frame_view: twin ends.<e>.X <-
    ends.<e>.part.isa.X), so a part literal joins the writer's isa-frame instance: same value, label and draw, hence the
    same projected value (certfinal-v3 smokeB 23:2x CET: with draws of their own, twin and writer disagreed on ternary
    shift and the twin vetoed every isa claim)."""
    if prefix == 'part.':
        assert name.startswith('ends.') and name.count('.') == 1, name
        return f'literal:block.{name}.part.isa.{attr}'
    return f'literal:{prefix}{name}.{attr}'


def set_literals(model, mode, variant, seed, prefix):
    """Project every non-dyadic literal of model by LITERAL_RULE. -> {name: [fp32, projected, set]}. 'row_scale': the
    FP32 value is the row's scale (no code, nothing projected; the stock code path); 'role': frame-local role group."""
    import torch
    from lfc.stage1b import quant as Q
    rep = {}
    for name, mod in model.named_modules():
        for attr, v in literal_values(mod).items():
            if LITERAL_RULE == 'row_scale':
                rep[prefix + name + '.' + attr] = [v, v, False]; continue
            assert LITERAL_RULE == 'role', LITERAL_RULE
            _patch_class(type(mod))
            label = literal_label(prefix, name, attr)
            q = float(Q.rounded(torch.tensor([v], dtype=torch.float32), qmax(mode), variant, gen(seed, label))[0])
            same = q == float(torch.tensor(v, dtype=torch.float32))
            if not same:
                mod.__dict__[attr] = q
            rep[prefix + name + '.' + attr] = [v, q, not same]
    return rep


def stackproj(model, mode, variant='nearest', seed=1701):
    """quant.project's signature; the whole block by railquant's rules (module docstring). Report in _BLOCKREP."""
    import torch
    from lfc.stage1b import quant as Q
    if mode == 'fp32':
        return []
    with torch.no_grad():
        groups = collections.defaultdict(list)
        for name, p in sorted(model.named_parameters()):
            if p.dtype != torch.float32 or not p.isfinite().all():
                raise ValueError('expected finite FP32: ' + name)
            groups[frame_of(name) + '/' + cls_of(model, name)].append((name, p))
        names = []
        for gk, items in sorted(groups.items()):
            v = torch.cat([p.flatten() for _, p in items])
            label = items[0][0] if len(items) == 1 else gk
            z = Q.rounded(v, qmax(mode), variant, gen(seed, label)); i = 0
            for name, p in items:
                p.copy_(z[i:i+p.numel()].view_as(p)); i += p.numel(); names.append(name)
        rep = collections.Counter()
        for name, b in sorted(model.named_buffers()):
            if not b.is_floating_point():
                if not bits_ok(b, mode, variant, seed, name):
                    raise ValueError('bit electrode decode differs: ' + name)
                rep['int_bits'] += b.numel(); continue
            k = kind_of(b)
            if k != 'analog':
                if not digital_ok(b, k, mode, variant, seed, name):
                    raise ValueError(f'{k} decode differs: {name}')
                rep[k + '_bits'] += b.numel(); continue
            nb = grid_rows(b, mode, variant, gen(seed, 'buffer:' + name))
            rep['analog'] += b.numel(); rep['analog_changed'] += int((nb != b).sum()); b.copy_(nb)
        lit = set_literals(model, mode, variant, seed, 'block.')
        _BLOCKREP[(mode, variant, seed)] = dict(param_groups=len(groups), multi=sorted(g for g, it in groups.items() if len(it) > 1),
                                                buffers=dict(rep), literals=lit)
        return names


def guard_files(k):
    """Projected guard files of grid k (cached per weight setting in this process). -> ({net: path}, report)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from lfc.stage1b import quant as Q
    mode, variant, seed, _ = list(Q.jobs())[k]
    if mode == 'fp32':
        return {g: ORIG[g] for g in GUARDS}, {}
    key = (mode, variant, seed)
    if key not in _GUARD:
        d = Path(tempfile.mkdtemp(prefix='a4c-')); files, report = {}, {}
        for net in GUARDS:
            t = load_file(ORIG[net])
            with safe_open(ORIG[net], 'pt') as f:
                meta = f.metadata()
            rep = collections.Counter()
            for n, x in t.items():
                label = f'{net}.{n}'
                if not x.is_floating_point():
                    if not bits_ok(x, mode, variant, seed, label):
                        raise ValueError(label + ': bit electrode decode differs')
                    rep['int_bits'] += x.numel(); continue
                kd = kind_of(x)
                if kd != 'analog':
                    if not digital_ok(x, kd, mode, variant, seed, label):
                        raise ValueError(f'{label}: {kd} decode differs')
                    rep[kd + '_bits'] += x.numel(); continue
                if n == 'gate.thresholds':   # one role group per finite threshold (readout, hinge, status; NaN = unset)
                    y = x.clone()
                    for i in range(x.numel()):
                        if bool(x[i].isfinite()):
                            y[i] = Q.rounded(x[i:i+1], qmax(mode), variant, gen(seed, f'{label}[{i}]'))[0]
                    fin = x.isfinite()
                    rep['threshold_roles'] += int(fin.sum()); rep['threshold_roles_changed'] += int((y[fin] != x[fin]).sum())
                    rep['thresholds'] = [[float(a), float(b)] for a, b in zip(x[fin].tolist(), y[fin].tolist())]
                    t[n] = y; continue
                if n.startswith('kat.') and n.endswith('.soft'):
                    rep['kat_soft_state_fp32'] += x.numel(); continue
                raise ValueError(f'{label}: analog tensor without a rule')
            p = d/f'{net}.safetensors'
            save_file(t, str(p), metadata=meta)
            files[net] = str(p); report[net] = dict(rep)
        _GUARD[key] = (files, report)
    return _GUARD[key]


# ------------------------------------------------------------------ certfinal hooks (kit 6)

def on_device(cpu_model):
    """certfinal.on_device + the float buffers (certfinal-v2 22:40 CET): a fresh DEV load of the block with cpu_model's
    parameters and float buffers copied in by name; every device buffer asserted equal to the CPU one."""
    import torch
    from lfc.stage1b import recovery as R
    if cf.DEV == 'cpu':
        return cpu_model
    m = R.load(Path(cf.NET['block']), cf.DEV)
    sp, sb = dict(cpu_model.named_parameters()), dict(cpu_model.named_buffers())
    dp, db = dict(m.named_parameters()), dict(m.named_buffers())
    assert set(sp) == set(dp) and set(sb) == set(db), 'block layout'
    with torch.no_grad():
        for n, q in dp.items():
            q.copy_(sp[n])
        for n, b in db.items():
            if b.is_floating_point():
                b.copy_(sb[n])
    dm = dict(m.named_modules())
    for n, mod in cpu_model.named_modules():
        for attr in ('_a4c_c87', '_a4c_rg'):
            if attr in mod.__dict__:
                _patch_class(type(dm[n])); dm[n].__dict__[attr] = mod.__dict__[attr]
    for n, b in db.items():
        if not torch.equal(b.cpu(), sb[n]):
            raise ValueError('device buffer differs from the projected CPU buffer: ' + n)
    return m


def a4_unit(fr, k, part=None):
    """certfinal.q_unit(fr, k, part) on the stack scope: Q.project -> stackproj, the projected guard files in NET."""
    from lfc.stage1b import quant as Q
    if not ORIG:
        ORIG.update(cf.NET)
    qb = fr if part is None else (fr, part)
    cf.NET.update(ORIG)
    if qb not in cf.QBASE:
        cf.q_unit(fr, 0, part)   # the FP32 baseline on the original files (cached in QBASE)
    from lfc.stage1b import recovery as R
    files, grep = guard_files(k)
    proj, load = Q.project, R.load; mode, var, seed, _ = list(Q.jobs())[k]; plit = {}

    def load_part_literals(path, device):   # the projected part file (twin, KAT) gets its projected literals
        m = load(path, device)
        if mode != 'fp32' and str(path) == files['part']:
            plit.update(set_literals(m, mode, var, seed, 'part.'))
        return m
    try:
        cf.NET.update(files); Q.project = stackproj; R.load = load_part_literals
        r = cf.q_unit(fr, k, part)
    finally:
        Q.project = proj; R.load = load; cf.NET.update(ORIG)
    r['a4c'] = dict(scope='stack', guards=grep, block=_BLOCKREP.get((mode, var, seed)), part_literals=plit)
    return r


def patch():
    """Import certfinal (stage root = cwd) and add unit kind a4 (idempotent; also runs in spawned pool workers)."""
    global cf
    if cf is not None:
        return cf
    sys.path.insert(0, str(Path.cwd()/KIT5))
    import certfinal
    cf = certfinal
    unit_cost, shard, perform = cf.unit_cost, cf.shard, cf.perform

    def as_q(u):
        return 'q' + u[2:] if u.startswith('a4|') else u

    def a4_cost(u, g1cost=None):
        return unit_cost(as_q(u), g1cost)

    def a4_shard(units, j, P):
        if units and all(u.startswith('a4|') for u in units):
            return ['a4' + u[1:] for u in shard([as_q(u) for u in units], j, P)]
        return shard(units, j, P)

    def a4_manifest():
        return sorted([f'a4|{fr}|{k}' + (f'|{j}' if fr in cf.QPARTS else '') for fr in FRAMES for k in GRIDS
                       for j in range(cf.QPARTS.get(fr, 1))], key=lambda u: -a4_cost(u))

    def a4_perform(unit):
        cs = sys.modules.get('certspeed2')   # kit 6t: certspeed2.perform wraps this; pick the engine per unit
        engine = None
        if cs is not None and os.environ.get('CERTSPEED'):
            engine = 'memo' if unit.startswith('a4|isa|') else os.environ['CERTSPEED']
            cs.set_engine(engine)
        if not unit.startswith('a4|'):
            return perform(unit)
        import torch
        t0 = time.monotonic(); _, fr, k, *p = unit.split('|')
        r = a4_unit(fr, int(k), int(p[0]) if p else None)
        r['a4c']['engine'] = engine
        gc.collect()   # certspeed 23:00: a Q unit leaves unreachable tensor cycles (~0.65 GiB per copy grid); memory only
        torch.set_num_threads(cf.THREADS); peak = None
        if cf.DEV.startswith('cuda'):
            peak = torch.cuda.max_memory_allocated()/2**30; torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
        return dict(unit=unit, ok=True, wall=time.monotonic()-t0, pid=os.getpid(), peak_gib=peak, result=cf.jsonable(r))
    cf.unit_cost, cf.shard, cf.manifest, cf.perform, cf.on_device = a4_cost, a4_shard, a4_manifest, a4_perform, on_device
    cf.EST['a4'] = cf.EST['q']
    return cf


# ------------------------------------------------------------------ CPU actions

def unpack(stage, nets):
    def unblob(path, want):
        raw = base64.b64decode(json.loads(Path(path).read_bytes()), validate=True)
        assert hashlib.sha256(raw).hexdigest() in want, f'{path}: SHA'
        return raw
    raw = unblob(stage, (STAGE5_SHA, DROP7_SHA)); blob = json.loads(unblob(nets, (NETS_SHA,)))
    root = Path(tempfile.mkdtemp(prefix='a4c-root-'))
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as t:
        t.extractall(root, filter='data')
    assert set(blob) == set(FILES)
    for k, f in FILES.items():
        (root/f).write_bytes(base64.b64decode(blob[k], validate=True))
    os.chdir(root); sys.path.insert(0, str(root))
    return {k: str(root/f) for k, f in FILES.items()}


def census(out):
    """Per setting: the stack projection against kit 5's (quant.project on the gains only) and against FP32."""
    import torch
    from safetensors.torch import load_file
    from lfc.stage1b import quant as Q, recovery as R
    jobs = list(Q.jobs()); assert len(jobs) == 51
    m0 = R.load(Path(ORIG['block']), 'cpu')
    p0 = {n: p.detach().clone() for n, p in m0.named_parameters()}; b0 = {n: b.clone() for n, b in m0.named_buffers()}
    inv = dict(params=len(p0), param_numel=sum(p.numel() for p in p0.values()),
               buffers={n: [str(b.dtype), list(b.shape), kind_of(b) if b.is_floating_point() else 'intbuf'] for n, b in b0.items()},
               modules=collections.Counter(type(m).__name__ for m in m0.modules()
                                           if type(m).__name__ in ('VoltageNorm', 'MassAxes', 'LevelWriter', 'Electrodes', 'SharedElectrodes')))
    inv['buffer_kinds'] = dict(collections.Counter(v[2] for v in inv['buffers'].values()))
    inv['buffer_numel_by_kind'] = dict(sum((collections.Counter({v[2]: b0[n].numel()}) for n, v in inv['buffers'].items()),
                                           collections.Counter()))
    mp = R.load(Path(ORIG['part']), 'cpu')
    inv['part_modules'] = dict(collections.Counter(type(m).__name__ for m in mp.modules()
                                                   if type(m).__name__ in ('VoltageNorm', 'MassAxes', 'LevelWriter', 'Electrodes', 'SharedElectrodes')))
    inv['literal_instances'] = dict(block=sum(len(literal_values(m)) for m in m0.modules()),
                                    part=sum(len(literal_values(m)) for m in mp.modules()))
    inv['massaxes_r'] = sorted({(getattr(m, 'r', None), bool(getattr(m, 'reading', False))) for mm in (m0, mp)
                                for m in mm.modules() if type(m).__name__ == 'MassAxes'})
    chk = {}   # the override path, given the FP32 literal, must equal the stock path (both nets)
    for tag, mm in (('block', m0), ('part', mp)):
        for name, mod in mm.named_modules():
            lv = literal_values(mod)
            if not lv:
                continue
            _patch_class(type(mod)); (attr, v), = lv.items()
            if attr == '_a4c_c87':
                x = torch.randn(4, mod.D, generator=torch.Generator().manual_seed(5))
                a = mod(x); mod.__dict__[attr] = v; b = mod(x)
            else:
                a = mod.weight; mod.__dict__[attr] = v; b = mod.weight
            del mod.__dict__[attr]; chk[tag + '.' + name] = bool(torch.equal(a, b))
    inv['override_replica_equal'] = chk
    assert all(chk.values()), chk
    orig_t = {g: load_file(ORIG[g]) for g in GUARDS}
    rows = []
    for k, (mode, var, seed, act) in enumerate(jobs):
        t0 = time.monotonic()
        m5 = R.load(Path(ORIG['block']), 'cpu'); Q.project(m5, mode, var, seed)
        ms = R.load(Path(ORIG['block']), 'cpu'); stackproj(ms, mode, var, seed)
        p5, ps = dict(m5.named_parameters()), dict(ms.named_parameters())
        pdiff = sorted(n for n in ps if not torch.equal(ps[n], p5[n]))
        pfp = sorted(n for n in ps if not torch.equal(ps[n], p0[n]))
        bdiff = sorted(n for n, b in ms.named_buffers() if not torch.equal(b, b0[n]))
        files, grep = guard_files(k)
        mpk = R.load(Path(ORIG['part']), 'cpu'); plit = set_literals(mpk, mode, var, seed, 'part.') if mode != 'fp32' else {}
        blit = (_BLOCKREP.get((mode, var, seed)) or {}).get('literals', {})
        ldiff = sorted(n for n, v in {**blit, **plit}.items() if v[2])
        gdiff = {}
        for g in GUARDS:
            t = load_file(files[g])
            ch = sorted(n for n, x in t.items() if not torch.equal(x.nan_to_num(7e7), orig_t[g][n].nan_to_num(7e7)))
            if ch:
                gdiff[g] = ch
        same = not pdiff and not bdiff and not gdiff and not ldiff
        rows.append(dict(grid=k, setting='/'.join([mode, var, str(seed)] + (['act8'] if act else [])), same_as_kit5=same,
                         params_vs_kit5=pdiff, params_vs_fp32=len(pfp), buffers_vs_fp32=bdiff, guards_vs_fp32=gdiff,
                         literals_vs_fp32=ldiff, literals={**blit, **plit},
                         guard_report=grep, block=_BLOCKREP.get((mode, var, seed)), wall=round(time.monotonic()-t0, 1)))
        print('A4C census', k, rows[-1]['setting'], 'same' if same else 'DIFF', len(pdiff), len(bdiff), gdiff, len(ldiff), flush=True)
    res = dict(stage=STAGE5_SHA, nets=NETS_SHA, inventory=inv, settings=rows,
               grids_to_run=[r['grid'] for r in rows if not r['same_as_kit5']])
    (out/'census.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
    print('A4C grids_to_run', res['grids_to_run'], flush=True)


def smoke(out, rows, frames, grids):
    """a4 units on CPU at `rows` rows (a screen, never a deciding read)."""
    cf.init_worker(dict(ORIG), 'cpu', 1, DRAW_KEY, rows, 256, rbatch=rows)
    cf.QCHUNK = rows
    log = (out/'a4c.jsonl').open('a')
    for fr in frames:
        for k in grids:
            t0 = time.monotonic()
            try:
                r = a4_unit(fr, k); res = r['result']
                rec = dict(frame=fr, grid=k, setting=r['setting'], ok=True, exact=bool(res.get('exact')),
                           counts={c: res.get(c, 0) for c in ('bad', 'status_bad', 'answer_bad', 'unstable_done', 'false_done')},
                           error=res.get('error'), min_reader_retained=res.get('min_reader_retained'),
                           retained=res.get('retained'), veto=r.get('veto'), a4c=r.get('a4c'), rows=rows)
            except Exception:
                import traceback
                rec = dict(frame=fr, grid=k, ok=False, exact=False, error=traceback.format_exc()[-3000:])
            rec['wall'] = time.monotonic() - t0
            log.write(json.dumps(cf.jsonable(rec)) + '\n'); log.flush()
            print('A4C smoke', fr, k, rec.get('setting'), 'exact' if rec.get('exact') else 'ERROR', rec.get('counts'),
                  rec.get('min_reader_retained'), round(rec['wall']), flush=True)
    log.close()


def main():
    act = sys.argv[1]
    if act == 'runcpu':   # unpack, then the cell's own `run` (cwd = the stage root)
        orig = unpack(sys.argv[2], sys.argv[3]); sys.argv[1:4] = ['run']
        sys.argv += [x for k, f in orig.items() for x in (f'--{k}', f)]
        if '--device' in sys.argv and sys.argv[sys.argv.index('--device') + 1] == 'cpu':
            os.environ['CERTSPEED_CPU'] = '1'   # certspeed2: the memo paths on CPU tensors too (its own CPU tests)
        act = 'run'
    if act == 'run':
        if '--engine' in sys.argv:   # kit 6t: certspeed2.py's `run` (it strips --cf on import and --engine in main)
            sys.path.insert(0, str(Path.cwd()/CS2))
            import certspeed2
            patch()
            return certspeed2.main()
        patch()
        return cf.main()
    out = Path(os.environ.get('PROBE_OUT', 'out')).resolve(); out.mkdir(parents=True, exist_ok=True)
    orig = unpack(sys.argv[2], sys.argv[3]); patch(); ORIG.update(orig)
    if act == 'census':
        cf.init_worker(dict(orig), 'cpu', 1, DRAW_KEY, 64, 256, rbatch=64)
        census(out)
    elif act == 'smoke':
        rows, frames, grids = int(sys.argv[4]), sys.argv[5].split(','), [int(g) for g in sys.argv[6].split(',')]
        smoke(out, rows, frames, grids)
    else:
        raise SystemExit('unknown action ' + act)


if __name__ == '__mp_main__':   # a spawned pool worker of a kit-6 cell (cwd = the stage root)
    patch()
elif __name__ == '__main__':
    main()
