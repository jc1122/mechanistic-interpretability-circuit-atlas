"""integrate-v4 CPU worker (Condor only; never load a net on the laptop).

build   switch/1 or switch/2 from code -> switch.safetensors; lossless reload;
        per-frame sizes; frame-by-frame replay against the same frame built alone;
        for electrode frames, the readout-v1 conversion checks (dropped tensors were
        FieldBank.install constants, every shared tensor bitwise unchanged).
others  read ONE frozen switch file (--net/--sha) and write receipts, see
        panels4.py. Observers only: nothing here runs inside the block.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, '.')
sys.modules.setdefault('worker', sys.modules[__name__])  # integrate-v2 panels: `from worker import G,G2,sha`
E = Path('runs/sessions/pi/evidence/opus-lfc1b-integrate-v4').resolve()
T = E.parent
L = Path('runs/handbuilt/math/unroll/RLL/SOFT/train/lfc').resolve()
KIT = T / 'astra-lfc1b-contract-v3/.ingredients/kit'
V2 = T / 'astra-lfc1b-integrate-v2'      # stock G1 blank_one (panels.py, linear_cache.py)
C3 = T / 'astra-lfc1b-contract-v3'       # lower.py: optional C PublicFold kernel (bitwise parity asserted)
G = Path('runs/analysis/reads/aem_rllm_20261122/lfc_g1_bars_v4.json')
G2 = Path('runs/analysis/reads/lfc_stage2/g2_bars_v1.json')
G_SHA = '22279dc20858fb5fbf75a9263240d7c587604ba0ca8ee5417d7679789f5115f6'
CPUS = int(os.environ.get('OMP_NUM_THREADS', '1'))
# Parent supplies vocabulary/clock fields only (the cd1 sealed parent's config).
PARENT = dict(bank_init='random', bank_init_from=None, bank_size=1, cold=False, depth=16, done_slot=True, heads=52,
              light_bank=0, light_mult=0, light_slots=0, mask=1, mlp_mult=1, mode='language', pad=0,
              pos_max_index=256, rope='on', rope_base=10000.0, tied=False, unshuffled=False,
              vocab_sha256='9a1fddfe75edc569a096754a6b15f989d847e279845234e80dd4bc33903aa5a2', vocab_size=466, width=832)
# Data recipe (not optimizer state) of the certified frame exports: the contract-v3 copy/tables/ISA
# headers (qualify-e65d07ea, -011cdb1a, -567d8461) carry this exact list and temperature 1.0. The stock
# G1 manifest and ISA bins read it (isa.trained_config); integrate-v3's compile1b copied it from its base.
STREAMS = [{'isa': {'length': 16, 'registers': 6, 'min_steps': 1, 'max_steps': 16, 'isa_ops': 'v2'},
            'names': ['isa', 'copy', 'reverse', 's5_table', 'z60_table', 'add_table', 'chase', 'dyck', 'count', 'sort', 'bind'],
            'isa_clock': 4, 'depth_margin': 4}]
MODEL = NET = OUT = None


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, v):
    with Path(path).open('x') as f:
        json.dump(v, f, separators=(',', ':'), allow_nan=False); f.write('\n')


def boot():
    """Fresh process-private kit: contract-v3 kit + opt-in switch-kit.patch."""
    for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[k] = '1'
    kit = Path(tempfile.mkdtemp(prefix='i4-kit-')); p = kit / 'lfc'; p.mkdir()
    for f in (KIT / 'lfc').iterdir():
        if f.name not in ('model.py', '__pycache__'):
            (p / f.name).symlink_to(f.resolve())
    (p / 'model.py').write_bytes((KIT / 'lfc/model.py').read_bytes())
    subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-d', str(kit)], check=True, stdout=subprocess.DEVNULL,
                   input=json.loads((E / 'patch.json').read_text()).encode())
    os.environ.update(LFC1B_KIT=str(kit), LFC1B_LFC=str(L), PYTHONDONTWRITEBYTECODE='1')
    sys.path.insert(0, str(L / 'stage1b'))
    import run
    run.boot()
    sys.path.insert(1, str(E))
    import torch
    torch.set_num_threads(1); torch.manual_seed(0)
    return kit


def by_path(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


def v2panels():
    if 'i4_v2panels' not in sys.modules:
        sys.path.append(str(V2))  # its `from linear_cache import ...`
        by_path('i4_v2panels', V2 / 'panels.py')
    return sys.modules['i4_v2panels']


def lowering(out):
    """contract-v3's optional C kernel for the ISA frame's PublicFold (asserts parity)."""
    return by_path('i4_lower', C3 / 'lower.py').install(out)


# ------------------------------------------------------------------ pool
def ad(key):
    p = Path(os.environ.get('_CONDOR_MACHINE_AD', '.machine.ad'))
    x = re.search(r'^' + key + r'\s*=\s*(\d+)\s*$', p.read_text(), re.I | re.M) if p.is_file() else None
    return int(x[1]) if x else None


def pool(fn, items, per=500):
    """Fork children after the read-only model is loaded (copy on write)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    mem = ad('Memory'); cpus = ad('Cpus') or CPUS
    n = max(1, min(CPUS, cpus, (mem - 700) // per if mem else CPUS, len(items)))
    save(OUT / f'grant-{os.getpid()}.json', dict(threads=CPUS, cpus=cpus, mem=mem, children=n, count=len(items)))
    if n == 1:
        for it in items:
            fn(it)
        return
    errors = []
    with ProcessPoolExecutor(n, mp_context=get_context('fork')) as ex:
        fs = {ex.submit(fn, it): it for it in items}
        for f in as_completed(fs):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - report every failed item, then fail the job
                print('EXCEPTION', fs[f], repr(e), flush=True); errors.append(e)
    if errors:
        raise errors[0]


# ------------------------------------------------------------------ build
def sizes(m):
    """Per frame: parameters, nonzero, unique values, 2-bit ternary storage
    (+ one FP32 scale per last-dim row, the quant/2 grid)."""
    import torch
    groups = {}
    for name, p in m.named_parameters():
        g = re.search(r'(?:frames|part)\.([a-z]+)\.', name); g = g[1] if g else 'other'
        groups.setdefault(g, []).append(p.detach().reshape(-1, p.shape[-1]) if p.dim() else p.detach().reshape(1, 1))
    out = {}
    for g, ps in groups.items():
        flat = torch.cat([p.reshape(-1) for p in ps]); rows = sum(p.shape[0] for p in ps)
        out[g] = dict(params=int(flat.numel()), nonzero=int(flat.count_nonzero()), unique=int(flat.unique().numel()),
                      ternary_bytes=int((2 * flat.numel() + 32 * rows + 7) // 8), tensors=len(ps))
    flat = torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    out['total'] = dict(params=int(flat.numel()), nonzero=int(flat.count_nonzero()), unique=int(flat.unique().numel()),
                        ternary_bytes=sum(v['ternary_bytes'] for v in out.values()))
    return out


def alone(m, name, tag=None):
    """The same frame as a standalone LFC, built from the same code (electrode
    tags: the cd frame, then readout-v1's chart, as in the union)."""
    from dataclasses import replace
    from lfc.model import LFC
    from lfc.stage1b import integrate4 as I
    tag = tag or m.blocks[0].tags[name]; fc = I.frame_config(m.config, tag)
    if name == 'bind':
        net = LFC(replace(fc, cd_chart='')); b = I.Bind(fc); b.install(net.ends); net.blocks[0] = b
    else:
        net = LFC(fc)
    if tag in I.ELECTRODE:
        I.electrode(net.blocks[0], net.ends, fc)
    return net.eval().requires_grad_(False)


def electrode_checks(m):
    """readout-v1 `transfer` invariants per electrode frame, on code-built frames: the dropped
    tensors equal their FieldBank.install constants (`readout_fix.stock`), the added ones are the
    chart's, every shared tensor is bitwise the cd frame's, and the union frame equals the
    electrode standalone tensor for tensor."""
    import torch
    from lfc.stage1b import integrate4 as I, readout_fix as RF
    b = m.blocks[0]; out = {}
    for name, tag in b.tags.items():
        if tag not in I.ELECTRODE:
            continue
        parent, net = alone(m, name, I.ELECTRODE[tag]), alone(m, name)
        sp, sn = parent.state_dict(), net.state_dict(); ref = RF.stock(parent)
        dropped, added = sorted(set(sp) - set(sn)), sorted(set(sn) - set(sp))
        shared = all(torch.equal(sp[k], sn[k]) for k in sp if k in sn)
        dev = {k: float((sp[k].double() - ref[k].double()).abs().max()) for k in RF.DROPPED}
        u = {k: v for k, v in m.state_dict().items() if f'.{name}.' in k}
        mine = {'blocks.0.' + k.split(f'frames.{name}.', 1)[1] if 'frames.' in k else
                'ends.' + k.split('.')[1] + '.' + k.split(f'.{name}.', 1)[1]: v for k, v in u.items()}
        same = sorted(k for k in mine if k in sn and torch.equal(mine[k], sn[k]))
        out[name] = dict(tag=tag, parent=I.ELECTRODE[tag], dropped=dropped, added=added,
                         ok=tuple(dropped) == RF.DROPPED and tuple(added) == RF.ADDED and shared and max(dev.values()) == 0.,
                         shared_bitwise=shared, dropped_deviation=dev,
                         params=dict(parent=sum(p.numel() for p in parent.parameters()), electrode=sum(p.numel() for p in net.parameters())),
                         union_vs_standalone=dict(tensors=len(sn), identical=len(same), unmatched=sorted(set(sn) - set(same))))
        print('ELECTRODE', name, json.dumps(out[name]), flush=True)
    return out


def equivalence(m, rows=2):
    """Union vs. its frame built alone: writable-row logp, decoded canvas,
    exact answers and DONE at need+3; union bypass never emits DONE."""
    import torch
    from lfc import gate, status_wire
    from lfc.stage1b import integrate4 as I, recovery as R
    bars = R.gate2.pinned_json(R.gate2.default_bars(), R.gate2.BARS_SHA); solo = {}; rec = {}
    for panel in ('stage1', 'pilot'):
        for key, batch, need, _ in R.cases(panel, rows, 'equivalence-i4', bars):
            name = I.FRAME_OF[key.split('/')[0]]
            s = solo.setdefault(name, alone(m, name)); tok, k, _ = gate.tensors(batch, m.config, 'cpu')
            wu, ws = R.Wire(m, tok, k), R.Wire(s, tok, k); xu, xs = wu.x0, ws.x0; same = True; dmax = 0.
            for ru, rs in zip(wu.routes(need + 3, 1), ws.routes(need + 3, 1)):
                xu, lu = wu.tick(xu, ru); xs, ls = ws.tick(xs, rs)
                same &= bool(torch.equal(R.observe(lu)[1][wu.wr], R.observe(ls)[1][ws.wr]))
                dmax = max(dmax, float((lu - ls)[wu.wr].abs().max()))
            ids = R.observe(lu)[1]; gold = torch.as_tensor(batch['target']); ans = wu.k[:, 1:] == 3
            xb = wu.x0
            for rt in wu.routes(need + 3, 1):
                xb, lb = wu.tick(xb, rt, skip=True)
            rec[key] = dict(need=need, frame=name, decoded_equal=same, max_abs_dlogp=dmax,
                            exact=int(sum(bool((ids[i, 1:][ans[i]] == gold[i][ans[i]]).all()) for i in range(len(gold)))),
                            done=int((ids[:, 0] == status_wire.DONE).sum()),
                            bypass_done=int((R.observe(lb)[1][:, 0] == status_wire.DONE).sum()), rows=len(gold))
            print('EQ', key, rec[key], flush=True)
    return rec


def make(out, charts):
    """switch/1 from code -> out/switch.safetensors. `build` and inline scoring
    jobs share this path; join.py requires one content identity across receipts."""
    from lfc import checkpoint
    from lfc.model import Config
    from lfc.stage1b import integrate4 as I
    m = I.build(Config(**PARENT), tuple(charts)); m.train_streams = json.loads(json.dumps(STREAMS)); m.temperature = 1.
    dst = out / 'switch.safetensors'; checkpoint.save(dst, m)
    return m, dst


def sources():
    """sha256 of the scorer and of every loaded switch/rules module."""
    from lfc.stage1b import integrate4 as I, quant as Q, recovery as R
    rules = sorted({Path(mod.__file__) for n, mod in list(sys.modules.items())
                    if n.startswith('lfc.stage1b.rules.') and getattr(mod, '__file__', None)})
    extra = [Path(I.__file__).with_name('readout_fix.py')]
    return {p.name: sha(p) for p in [E / 'worker.py', E / 'panels4.py', E / 'patch.json', Path(I.__file__), *extra, *rules,
                                     Path(R.__file__), Path(Q.__file__)]}


def build(out, opt):
    import torch
    from lfc.stage1b import integrate4 as I, quant as Q, recovery as R
    charts = tuple(opt.get('charts', I.DEFAULT)); t0 = time.time()
    m, dst = make(out, charts)
    o = R.load(dst, 'cpu'); sd, so = m.state_dict(), o.state_dict()
    assert o.config == m.config and sd.keys() == so.keys() and all(torch.equal(sd[k], so[k]) for k in sd)
    assert o.train_streams == STREAMS and o.temperature == 1.
    assert not any(v.is_floating_point() for v in o.buffers())
    b = o.blocks[0]
    frames = {n: dict(tag=b.tags[n], D=b.slices[n].stop - b.slices[n].start, heads=I.frame_heads(b.tags[n]),
                      slice=[b.slices[n].start, b.slices[n].stop]) for n in I.ORDER}
    rec = dict(identity=Q.file_identity(dst), roundtrip=True, config=o.config.fields(), charts=charts,
               D=o.config.width, H=o.config.heads, frames=frames, sizes=sizes(o), source=sources(),
               seconds=round(time.time() - t0, 1))
    print('BUILD', json.dumps({k: rec[k] for k in ('identity', 'D', 'H', 'sizes')}), flush=True)
    with torch.inference_mode():
        rec['electrode'] = electrode_checks(o)
        rec['equivalence'] = equivalence(o)
    save(out / 'build.json', rec)
    return rec


# ------------------------------------------------------------------ main
def main():
    global MODEL, NET, OUT
    p = argparse.ArgumentParser(); p.add_argument('action'); p.add_argument('--net', type=Path); p.add_argument('--sha')
    p.add_argument('--part', type=int, default=0); p.add_argument('--parts', type=int, default=1)
    p.add_argument('--opt', default='{}'); p.add_argument('--ship', nargs='*'); a = p.parse_args()
    kit = boot(); import torch
    from lfc.stage1b import quant as Q, recovery as R
    OUT = Path(os.environ['PROBE_OUT']); OUT.mkdir(parents=True, exist_ok=True); opt = json.loads(a.opt)
    if a.action == 'build':
        build(OUT, opt); print('DONE build', flush=True); return 0
    inline = a.net is None
    if inline:  # the same build path from code (opt charts required); identity stamped below
        a.net = make(OUT, opt['charts'])[1]; a.sha = sha(a.net)
    if sha(a.net) != a.sha or not 0 <= a.part < a.parts or sha(G) != G_SHA:
        raise ValueError('bad source, partition or bars')
    NET = a.net; MODEL = R.load(a.net, 'cpu'); low = None
    if opt.get('lower', True):
        try:
            low = lowering(OUT)
        except (OSError, subprocess.CalledProcessError) as e:  # no `cc` here: eager PublicFold, same graph
            low = dict(error=f'{type(e).__name__}: {e}')
    stamp = dict(action=a.action, part=a.part, parts=a.parts, opt=opt, identity=Q.file_identity(a.net), lowering=low,
                 torch=torch.__version__, backend=torch.backends.cpu.get_cpu_capability(), kit_model=sha(kit / 'lfc/model.py'),
                 inline=inline, charts=list(MODEL.blocks[0].charts), source=sources())
    save(OUT / 'receipt.json', stamp)
    # panels4 does `import worker as W`: bind that name to THIS running module (run as __main__ or via a w4_*
    # alias's runpy), else Python imports a fresh copy with MODEL = OUT = None and CPUS from the booted env (1).
    sys.modules['worker'] = sys.modules[__name__]
    assert sys.modules['worker'].__dict__ is globals()
    import panels4
    with torch.inference_mode():
        panels4.run(a, opt)
    print('DONE', a.action, a.part, a.parts, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
