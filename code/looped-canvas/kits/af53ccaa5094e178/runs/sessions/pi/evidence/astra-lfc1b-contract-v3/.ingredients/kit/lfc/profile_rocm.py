"""Profile a marked window of real dense R1 optimizer updates on the RX 7600 XT.

From SOFT/train: python -m lfc.profile_rocm --data auto --out /new/profile
Or specify an explicit matching --data DIR. Defaults: B256, fine buckets,
compile, bf16, remat off. Output includes raw tool output, exact argv and
per-launch-signature report.json. --pmc off for a faster timeline-only run.
No device profiler is loaded into the driver. Never run Kineto inside rocprof.
"""
import argparse
from collections import Counter, deque
from contextlib import closing, contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time

_boot = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_boot.add_argument('--package-init', type=Path, help='staged lfc/__init__.py when shipped by remote_run')
if not __package__:
    entry = _boot.parse_known_args()[0].package_init or Path(__file__)
    sys.path.insert(0, str(entry.resolve().parent.parent))
    __package__ = 'lfc'

from . import _rocm_tensors as tensors, _rocm_trace as native  # noqa: E402
from .buckets import parse_buckets  # noqa: E402

FINE = '32,48,64,96,128'


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def arguments(argv=None):
    p = argparse.ArgumentParser(parents=[_boot], description=__doc__, allow_abbrev=False)
    p.add_argument('--data', default='auto')
    p.add_argument('--out', type=Path, help='NEW directory (default $PROBE_OUT/rocm-profile)')
    p.add_argument('--fast', choices=('compile', 'graphs', 'off'), default='compile')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--buckets', type=parse_buckets, default=FINE)
    p.add_argument('--remat', choices=('off', 'auto', 'on'), default='off')
    for flag in ('graph-tape', 'onchip-prefix', 'fused-feedback'):
        p.add_argument('--' + flag, choices=('off', 'on'), default='off')
    p.add_argument('--cache-dir', default='~/.cache/lfc-rocm-profile-v1')
    p.add_argument('--recipe-steps', type=int, default=1000)
    p.add_argument('--warmup', type=int, default=520)
    p.add_argument('--updates', type=int, default=8)
    p.add_argument('--pmc', choices=('auto', 'off'), default='auto')
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if (a.fast == 'graphs' and a.remat != 'auto') or (a.graph_tape == 'on' and a.fast != 'graphs'):
        p.error('graph tape needs --fast graphs; graphs need --remat auto')
    if (min(a.updates, a.batch_size, a.warmup) < 1 or a.warmup + a.updates > a.recipe_steps
            or a.recipe_steps < 4 or a.data == 'online'):
        p.error('need pregen data, positive batch/warmup/updates and room in the full R1 schedule')
    if a.package_init and a.package_init.resolve() != Path(native.__file__).with_name('__init__.py').resolve():
        p.error('loaded lfc does not match --package-init')
    return a


class Markers:
    """Use the ROCTX DSO matching the CLI (not an unrelated torch NVTX shim)."""
    def __init__(self, tool):
        self.v3 = tool == 'rocprofv3'
        libs = ('librocprofiler-sdk-roctx.so', 'librocprofiler-sdk-roctx.so.1') if self.v3 else ('libroctx64.so.4', 'libroctx64.so')
        for lib in (None, *libs):  # --marker-trace normally preloads the right one
            try:
                self.lib = ctypes.CDLL(lib)
                self.lib.roctxMarkA.argtypes = [ctypes.c_char_p]
                self.lib.roctxMarkA.restype = None
                if self.v3:
                    self.lib.roctxProfilerResume.argtypes = self.lib.roctxProfilerPause.argtypes = [ctypes.c_uint64]
                    self.lib.roctxProfilerPause(0)
                else:
                    self.control = ctypes.CDLL('libroctracer64.so.4')
                    for fn in (self.control.roctracer_start, self.control.roctracer_stop):
                        fn.argtypes, fn.restype = [], None
                break
            except (OSError, AttributeError):
                continue
        else:
            raise RuntimeError(f'{tool}: could not load its ROCtx marker/control API')

    @contextmanager
    def window(self):
        if self.v3:
            self.lib.roctxProfilerResume(0)
        else:
            self.control.roctracer_start()
        self.lib.roctxMarkA(native.BEGIN.encode())
        try:
            yield
        finally:
            self.lib.roctxMarkA(native.END.encode())
            if self.v3:
                self.lib.roctxProfilerPause(0)
            else:
                self.control.roctracer_stop()


def run_window(a, folder, kind, device='cuda'):
    """Worker; CPU is only used by the smoke test. No synthetic/online route."""
    import numpy as np
    import torch
    from torch._dynamo.utils import counters
    from . import dense, mixture, pregen, profile_step, trainer

    torch.set_num_threads(1)
    props = None
    if device == 'cuda':
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError('requires ROCm PyTorch on an admitted AMD GPU')
        if torch.cuda.device_count() != 1:
            raise RuntimeError('expose exactly one admitted GPU for agent-specific counter profiling')
        props = torch.cuda.get_device_properties(0)
        if props.gcnArchName.split(':')[0] != 'gfx1102':
            raise RuntimeError(f'not gfx1102: {props}')
    markers = None if kind == 'tensors' else Markers(kind)
    fit = profile_step.r1(a.batch_size, a.recipe_steps)
    fit.buckets = a.buckets
    vocab, tasks = trainer.data_modules()
    spec = trainer.data_spec(fit, mixture.task_names(fit, tasks))
    source = mixture.Source(vocab, tasks, fit.sudoku_cache, 'train')
    torch.manual_seed(fit.seed)
    run = dense.DenseTrainStep(trainer.build(fit, vocab).to(device), a.fast, seed=fit.seed, lr=fit.lr,
        consistency_weight=fit.consistency_weight, cache_dir=a.cache_dir, max_len=spec['max_len'], buckets=spec['buckets'],
        bptt_last=fit.bptt_last, passes_sample=fit.passes_sample, remat=a.remat, graph_tape=a.graph_tape,
        fused_feedback=a.fused_feedback, onchip_prefix=a.onchip_prefix)
    lr = trainer.lr_schedule(fit)
    draws = []
    fence = torch.cuda.synchronize if props else lambda: None
    with pregen.data_route(a.data, spec, source, fit.shard_updates, fit.data_timeout) as (stored, route):
        if stored is None:
            raise RuntimeError('refusing online fallback in a --data profile')
        with closing(stored.batches(run.device, rng=np.random.default_rng(fit.seed), start=0, step_module=dense)) as stream:
            def update(i, record):
                meta, trace, batch = next(stream)
                passes = run.step(batch, temperature=trainer.linear(2., 1., i, fit.steps),
                                  lr=trainer.learning_rate(i, **lr), final_only=meta['task'] == 'isa' and not trace)
                if record:
                    draws.append([meta['task'], meta['bin'], trace, batch[0].size(1), passes])
                if (i+1) % fit.log_every == 0 or i+1 == fit.steps:
                    print(i+1, run.metrics(), flush=True)

            for i in range(a.warmup):
                update(i, False)
            fence()  # no warmup tail in ROI; don't fence between updates
            before = counters['stats']['unique_graphs'], run.graph_counts()['graph_pairs']
            if markers:
                ctx = markers.window()
            else:
                et = folder/'tensor-ids.json.gz'
                obs = torch.profiler.ExecutionTraceObserver().register_callback(str(et))
                if not obs.is_registered:
                    raise RuntimeError('execution trace observer unavailable')
                ctx = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True,
                                             execution_trace_observer=obs)
            with ctx:
                if kind == 'tensors':
                    print(native.BEGIN, flush=True)  # bracket the independent CLR LOG_API byte ledger
                t0 = time.perf_counter_ns()
                for i in range(a.warmup, a.warmup+a.updates):
                    update(i, True)
                fence()
                elapsed = time.perf_counter_ns()-t0
                if kind == 'tensors':
                    print(native.END, flush=True)
            after = counters['stats']['unique_graphs'], run.graph_counts()['graph_pairs']
    info = dict(pid=os.getpid(), data=route, recipe_hash=stored.header['recipe_sha256'], buckets=spec['buckets'],
                shard_hashes=[s['sha256'] for s in stored.shards if s['start'] < a.warmup + a.updates],
                batch=a.batch_size, warmup=a.warmup, draws=draws, wall_ns=elapsed, fast=a.fast, remat=a.remat,
                graph_tape=a.graph_tape, onchip_prefix=a.onchip_prefix, fused_feedback=a.fused_feedback,
                torch=str(torch.__version__), hip=torch.version.hip, device=props.name if props else 'cpu',
                arch=props.gcnArchName if props else None, compute_units=props.multi_processor_count if props else None,
                shared_memory_per_block=getattr(props, 'shared_memory_per_block', None),
                shared_memory_per_multiprocessor=getattr(props, 'shared_memory_per_multiprocessor', None),
                l2_cache_B=getattr(props, 'L2_cache_size', None), precision='bf16' if run.amp else 'fp32',
                graph_pairs=after[1], new_compiles=after[0]-before[0], new_graph_pairs=after[1]-before[1])
    save(folder/'window.json', info)
    if before != after:
        raise RuntimeError(f'compile/capture inside profile window: {before} -> {after}; increase --warmup')
    if kind == 'tensors':
        sigs = tensors.signatures() if props and a.fast != 'off' else {}
        save(folder/'lineage.json', tensors.analyze_et(et, sigs, a.updates, device))
    return info


def executables():
    roots = [Path(sys.executable).parent, Path(os.getenv('ROCM_PATH', '/opt/rocm'))/'bin', Path('/opt/rocm/bin')]
    for name in ('rocprofv3', 'rocprof'):
        candidates = [p/name for p in roots] + [Path(shutil.which(name) or '/nonexistent')]
        for p in candidates:
            if p.is_file() and os.access(p, os.X_OK):
                yield name, str(p.absolute())
                break


def hip_log(lines, log, raw):
    """Keep only window memcpy/memset API entries from verbose CLR logging, not GB of warmup."""
    active = False
    pairs, tail = [], deque(maxlen=50)
    for i, line in enumerate(lines):
        if line.strip() in (native.BEGIN, native.END):
            active = line.strip() == native.BEGIN
        elif active and ('hipMemcpy' in line or 'hipMemset' in line):
            pair = native.hip_argument_payload(line)
            if pair is not None:
                pairs.append(pair)
                raw.write(line)
        if i < 50:
            log.write(line[:4096])
        else:
            tail.append(line[:4096])  # retain diagnostic tail, including tracebacks
    log.writelines(tail)
    return pairs


def execute(cmd, folder, log, *, api_detail=False):
    print(shlex.join(cmd), flush=True)
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS='1', TORCHINDUCTOR_UNIQUE_KERNEL_NAMES='1')
    pairs = []
    with (folder/log).open('x') as f:
        if api_detail:  # no HIP API arg sizes in SDK CSV; do NOT enable verbose logging in the timed or PMC passes
            env.update(AMD_LOG_LEVEL='3', AMD_LOG_MASK='0x1', AMD_LOG_ASYNC='0')
            env.pop('AMD_LOG_LEVEL_FILE', None)
            with subprocess.Popen(cmd, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace') as proc, (folder/'hip-args.log').open('x') as raw:
                pairs = hip_log(proc.stdout, f, raw)
            rc = proc.returncode
        else:
            rc = subprocess.run(cmd, cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'rc {rc} (see {folder/log})')
    return pairs


def capture(a, root, label, kind, tool=None, events=()):
    dest = root/label
    dest.mkdir()
    args = {k:v for k,v in vars(a).items() if k not in ('package_init', 'out', 'worker')}
    save(dest/'args.json', dict(kind=kind, **args))
    entry = Path(native.__file__).with_name('profile_rocm.py').resolve()
    child = [sys.executable, '-I', '-B', str(entry), '--worker', str(dest)]
    cmd = []
    if kind == 'rocprofv3':
        cmd = [tool, '-d', str(dest), '-o', 'r%pid%', '--kernel-trace', '--marker-trace']
        if events:
            cmd += ['--output-format', 'csv', '--pmc', *events]
        else:
            cmd += ['--memory-copy-trace', '--hip-trace', '--output-format', 'csv', 'json']
        cmd += ['--']
    elif kind == 'rocprof':
        cmd = [tool, '--timestamp', 'on', '--trace-start', 'off', '--roctx-trace', '--hsa-trace', '-o', str(dest/'r.csv')]
        if events:
            (dest/'pmc.txt').write_text('pmc: ' + ' '.join(events) + '\n')
            cmd += ['-i', str(dest/'pmc.txt')]
        else:
            cmd += ['--hip-trace']
        # v1 rpl_run.sh reconstructs/evals the application's command string.
        child = [shlex.quote(x) for x in child]
    save(dest/'argv.json', cmd + child)
    pairs = execute(cmd + child, dest, 'tool.log', api_detail=kind == 'tensors')
    info = json.loads((dest/'window.json').read_bytes())
    if kind == 'tensors':
        lineage = json.loads((dest/'lineage.json').read_bytes())
        lineage['hip_arguments'] = native.copy_rows(pairs, a.updates)
        return info, lineage
    trace = (native.read_v3 if kind == 'rocprofv3' else native.read_v1)(dest, info['pid'], events)
    if not trace.kernels:
        raise ValueError(f'no kernel dispatches between synchronized ROCtx marks in {dest}')
    return info, trace


def same_replay(a, b):
    for k in ('recipe_hash', 'shard_hashes', 'draws', 'batch', 'fast', 'remat', 'warmup', 'graph_tape', 'fused_feedback', 'onchip_prefix', 'precision'):
        if a[k] != b[k]:
            raise ValueError(f'replay mismatch: {k}')


def inventory(folder, kind, tool):
    flags = ['--list-avail'] if kind == 'rocprofv3' else ['--list-basic', '--list-derived']
    texts = []
    for flag in flags:
        log = flag.strip('-') + '.log'
        execute([tool, flag], folder, log)
        texts.append((folder/log).read_text(errors='replace'))
    return native.counter_plan('\n'.join(texts))


def display(r):
    from operator import itemgetter
    def fmt(x):
        return 'n/a' if x is None else f'{x:.4g}'
    print('Top 20 kernel names by summed device ms; launch variants underneath')
    by_name = Counter()
    for k in r['kernels']:
        by_name[k['name']] += k['ms']
    print('  calls ms grid(work items) workgroup VGPR SGPR LDS_block_B dispatch_LDS_B scratch_B/lane wave32_grid_ceiling_% ' + ' '.join(native.METRICS))
    for name, total in by_name.most_common(20):
        print(f'{total:.3f} ms  {name}')
        for k in (x for x in r['kernels'] if x['name'] == name):
            print(' ', k['calls'], fmt(k['ms']), k['grid'], k['wg'],
                  *(fmt(k[m]) for m in ('vgpr', 'sgpr', 'lds')), k['dispatch_lds_B'] or 'n/a',
                  *(fmt(k[m]) for m in ('scratch', 'wave32_grid_ceiling_pct', *native.METRICS)))
    print('Counter availability on this stack (n/a != zero):', json.dumps(r['counter_status']))
    print('Hits from counts are pooled; derived % = mean per dispatch. fetch_B/write_B = sum across calls.')
    print('Scratch is allocated private segment, not spill transactions. Grid ceiling assumes wave32; NOT achieved occupancy.')
    print('Kernel-active fraction of traced wall (interval union, NOT occupancy):', fmt(r['kernel_active_fraction']))
    print('Kernel traffic, window GB/s: fetch', fmt(r['fetch_GB_s']), 'write', fmt(r['write_GB_s']),
          'combined', fmt(r['kernel_traffic_GB_s']), '/ 288 GB/s; fraction', fmt(r['fraction_of_288']))
    print('32 MiB Infinity Cache: GL2/EA counts can include last-level hits; not an Infinity hit rate or necessarily GDDR bytes.')
    print('Moves: calls, bytes/update, name. DMA/API/logical launch output views OVERLAP; never sum across them.')
    for c in r['copies'] + r['logical'].get('hip_arguments', []) + r['logical']['copies']:
        partial = f" ({c['unknown_sizes']} unknown sizes; {c['known_B_per_update']:g} B/update known)" if c['unknown_sizes'] else ''
        print(' ', c['calls'], fmt(c['B_per_update']) + partial, c['op'])
    print('HIP arguments are requested payload from the tensor replay; a fused launch output is not necessarily an extra copy.')
    print('Copy-like native kernel dispatches (payload not in dispatch metadata; see logical output sizes):')
    for k in r['kernels']:
        if native.MOVE.search(k['name']):
            print(' ', k['calls'], k['name'])
    print('Fusion candidates: matching tensor/storage/offset and layout in separate replay. Null native pair = unverified order.')
    print('Classified Triton outputs:', r['logical']['classified_launches'], '/', r['logical']['triton_launches'],
          '(graph replay/library internals may be opaque)')
    for edge in sorted(r['logical']['edges'], key=itemgetter('calls'), reverse=True):
        print(' ', json.dumps(edge))
    if not r['logical']['edges']:
        print('  No proven tensor edges in visible launch sites; adjacency alone is not dataflow.')


def drive(a):
    root = (a.out or Path(os.environ.get('PROBE_OUT', '.'))/'rocm-profile').resolve()
    root.mkdir(parents=True, exist_ok=False)
    if a.data != 'auto':
        a.data = str(Path(a.data).expanduser().resolve())
    a.cache_dir = str(Path(a.cache_dir).expanduser().resolve())
    pkg = Path(native.__file__).parent
    save(root/'sources.json', {str(p.relative_to(pkg)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(pkg.rglob('*.py'))})
    tools = list(executables())
    if not tools:
        raise FileNotFoundError('neither rocprofv3 nor rocprof in torch venv, ROCM_PATH/bin or PATH')
    errors = []
    failed = (RuntimeError, ValueError, OSError, KeyError, sqlite3.Error)
    empty_logical = dict(copies=[], edges=[], triton_launches=0, classified_launches=0)
    try:
        evidence, logical = capture(a, root, 'tensor-replay', 'tensors')
    except failed as exc:  # an ET/Kineto failure must NOT prevent native profiling
        errors.append(f'tensor-replay: {exc}')
        print(errors[-1], file=sys.stderr, flush=True)
        evidence, logical = None, empty_logical
    for kind, tool in tools:
        try:
            meta, trace = capture(a, root, kind, kind, tool)
            break
        except failed as exc:
            errors.append(f'{kind}: {exc}')
            print(errors[-1], file=sys.stderr, flush=True)
    else:
        raise RuntimeError('no usable native timeline; retained tensor replay and logs. ' + '; '.join(errors))
    if evidence is not None:
        same_replay(meta, evidence)
    measured = {}
    groups = native.grouped(trace)
    status = dict.fromkeys(native.METRICS, 'disabled (--pmc off)')
    if a.pmc == 'auto':
        try:
            plan = inventory(root, kind, tool)
        except failed as exc:
            plan = {}
            status = dict.fromkeys(native.METRICS, f'counter enumeration failed: {exc}')
        for metric, es in plan.items():
            if not es:
                status[metric] = 'not advertised by profiler on this agent'
                continue
            try:
                m, pmc = capture(a, root, 'pmc-' + metric.replace('%', 'pct'), kind, tool, es)
                same_replay(meta, m)
                if Counter(d.kernel for d in pmc.kernels) != Counter(d.kernel for d in trace.kernels):
                    raise ValueError('dispatch name/shape/resource multiplicities changed; not combining passes')
                # For SQ_WAVE_CYCLES use CU_NUM, not a HIP WGP count. 32 CUs on the named board.
                cus = int(trace.agent.get('Cu_Count') or 0) or (32 if '7600 XT' in meta['device'].upper() else None)
                values = native.collect_metric(metric, es, pmc, groups, cus)
                measured[metric] = values
                status[metric] = f'{" + ".join(es)}: {len(values)}/{len(groups)} signatures with complete samples'
            except failed as exc:
                status[metric] = f'listed ({", ".join(es)}) but collection failed: {exc}'
    r = native.summarize(trace, meta, measured)
    tensors.adjacent(trace, logical['edges'])
    r.update(tool=tool, window=meta, counter_status=status, logical=logical, failed_tools=errors)
    save(root/'report.json', r)
    display(r)
    names = [k.name for k in groups]
    if a.onchip_prefix == 'on' and not any('_prefix_kernel' in n for n in names):
        print('WARNING: on-chip prefix dispatch not observed; check eligibility, horizon and resource fallback.')
    if a.fused_feedback == 'on' and not any('_feedback_fwd' in n for n in names):
        print('WARNING: fused feedback dispatch not observed; cannot claim a fused speedup.')
    rate = meta['batch'] * len(meta['draws']) * 1e9 / meta['wall_ns']
    print(f'Synchronized traced examples/s: {rate:.1f} (not uninstrumented throughput).', root/'report.json')
    return r


def main(argv=None):
    a = arguments(argv)
    if a.worker:
        folder = a.worker.resolve()
        args = json.loads((folder/'args.json').read_bytes())
        kind = args.pop('kind')
        return run_window(argparse.Namespace(**args), folder, kind)
    return drive(a)


if __name__ == '__main__':
    main()
