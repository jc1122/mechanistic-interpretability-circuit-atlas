"""Seekable sequential (online-identical) and per-shard-seeded training streams.

Each uncompressed NPZ has three typed, flat columns and a UTF-8 JSON index.
For an update of shape [B,L], each input contributes B*L elements. A trace
contributes T*B*L labels; T=0 denotes an ordinary 2-D target, not a 1-pass trace.
Only the small index stays in Python during replay.
"""
from bisect import bisect_right
from concurrent.futures import CancelledError, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, ExitStack, nullcontext
from dataclasses import dataclass
import errno
from fcntl import flock, LOCK_EX, LOCK_SH
from functools import lru_cache, partial
import hashlib
import json
import math
from multiprocessing import get_context
from operator import itemgetter
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .checkpoint import vocab_digest
from .mixture import shard_rng
from .tasks import LANG_TASKS

FORMAT = 'lfc.pregen.v1'
COLUMNS = ('tokens', 'kind', 'target')
DATA_TIMEOUT = 300.0


def recipe(spec, vocab, cache):
    # Capacity isn't a sampling knob, except where the online sampler uses
    # steps//2 as a curriculum horizon. Never silently retime a stored prefix.
    data = dict(spec)
    steps = data.pop('steps')
    if any(t != 'isa' or 'isa_ramp_updates' not in spec for t in spec['curriculum']):
        data['curriculum_updates'] = steps // 2
    extended = bool(set(LANG_TASKS).intersection(spec['names']) or spec.get('isa', {}).get('isa_ops') == 'v2')
    return dict(data, vocab_sha256=vocab_digest(vocab.VOCAB), sampler_sha256=_sampler_digest(extended), vocab_size=vocab.size(),
                pad=vocab.PAD, mask=vocab.MASK,
                sudoku_cache=str(Path(cache).expanduser().resolve()) if 'sudoku' in spec['names'] else None)


def _sampler_digest(extended=False):
    # A stream recorded by older sampler code must not be replayed after the generators change.
    h = hashlib.sha256()
    names = ('tasks.py', 'isa.py', 'mixture.py', 'sudoku.py')
    if extended:  # new grammars also depend on aliases, not just the vocabulary digest
        names += ('vocab.py',)
    for name in names:
        h.update(name.encode() + b'\0' + (Path(__file__).with_name(name)).read_bytes())
    digest = h.hexdigest()
    # Alias only exact, legacy-stream-identical revisions (shard replay, then
    # opt-in language ops). Existing DIRs/auto keys/resume images stay valid;
    # new tasks, ISA-v2 and any future source revision hash normally.
    if digest in ('a1df31e4b09050071fa39e2389f75aab87f62055e07fd20b80ddad050e347908',
                  '3ae65895ae914c9acff7ef2047fd8807639bf6e32f3d225382bc4de0ce4169e7',
                  'f03a6de336487c1ae88caf35ec3edc6e7086cae3a7ebb2c006b60aad05ae06ce'):
        return 'f09dafd71c0684a96c9ceee8bec5e6784c74307df4d6653d3cfd56e7b7cf7e77'
    if digest == 'a4369e2e6ada228a69e2610538a47f63f9bed9678a334b6d8fb5dc2bf55a8b01':
        # Objective-clock metadata + shared chase walk: same extended (incl. ISA-v2) stream as de07668c5.
        return '32801e334d534c0b8b45af34c28ab10b825ac247afe18596084423367b2d1c76'
    return digest


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')


def _hash(recipe):
    return hashlib.sha256(_json(recipe)).hexdigest()


def _dtypes(vocab_size):
    last = vocab_size - 1
    # Tokens include PAD; labels must also represent the trainer's -100 ignore ID.
    signed = next(t for t in (np.int8, np.int16, np.int32, np.int64) if last <= np.iinfo(t).max)
    return (np.min_scalar_type(last), np.dtype(np.int8), np.dtype(signed))


def _stream_fields(stream, shard_updates):
    if stream == 'sequential':
        return {}  # same recipe hash as a completed v1 recording
    if stream != 'sharded' or type(shard_updates) is not int or shard_updates < 1:
        raise ValueError('unsupported pregen stream or shard size')
    # Moving a boundary changes the RNG; changing the process count does not.
    return dict(stream=stream, shard_updates=shard_updates)


@lru_cache(maxsize=1)
def _worker_source(cache):
    # Only in pool children; keep the (possibly mmap-backed Sudoku) source per process.
    from . import mixture, tasks, vocab
    return mixture.Source(vocab, tasks, cache, 'train')


@contextmanager
def _atomic(path):
    tmp = path.with_name('.' + path.name + '.tmp')
    try:
        with tmp.open('x+b') as f:
            yield f
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _record_shard(directory, spec, data_recipe, shard_updates, start, *, source=None, rng=None):
    from .trainer import training_batches
    if source is None:
        source = _worker_source(data_recipe['sudoku_cache'])
    if rng is None:
        rng = shard_rng(spec['seed'], start // shard_updates)
    stop = min(start + shard_updates, spec['steps'])
    c = SimpleNamespace(**data_recipe)
    dtypes = _dtypes(c.vocab_size)
    index, buffers = [], [bytearray() for _ in COLUMNS]
    # Full schedule, absolute start: neither the curriculum nor the teacher restarts.
    with closing(training_batches(source, spec, c, 'cpu', rng=rng, start=start)) as stream:
        for _ in range(start, stop):
            meta, trace, data = next(stream)
            x, _, y = data
            if x.shape[0] != spec['batch_size'] or x.shape[1] not in spec['buckets']:
                raise ValueError('sampler did not return the requested batch/bucket')
            if x.min().item() < 0 or x.max().item() >= c.vocab_size:
                raise ValueError('cannot pack a token outside the vocabulary')
            index.append((x.shape[1], len(y) if trace else 0, meta, rng.bit_generator.state))
            for buf, t, dt in zip(buffers, data, dtypes, strict=True):
                buf.extend(memoryview(np.ascontiguousarray(t.numpy(), dtype=dt)).cast('B'))
    path = directory / f'shard-{start:08d}.npz'
    with _atomic(path) as f:
        np.savez(f, index=np.frombuffer(_json(index), np.uint8), **{
            k: np.frombuffer(b, dt) for k, b, dt in zip(COLUMNS, buffers, dtypes, strict=True)})
        f.seek(0)
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(start=start, stop=stop, file=path.name, sha256=sha)


def _publish(directory, manifest):
    # One coordinator; readers see either the old prefix or the new prefix, never half an entry.
    with _atomic(directory / 'manifest.json') as f:
        return f.write(_json(manifest) + b'\n')


def write(directory, spec, data_recipe, source, shard_updates, workers=None, *, cancelled=None):
    steps = spec['steps']
    if min(steps, shard_updates) < 1 or (workers is not None and workers < 1):
        raise ValueError('--steps, --shard-updates and --workers must be positive')
    directory.mkdir(parents=True, exist_ok=True)
    tic = perf_counter()
    stream = 'sequential' if workers is None else 'sharded'
    data_recipe = {**data_recipe, **_stream_fields(stream, shard_updates)}
    manifest = dict(format=FORMAT, recipe=data_recipe, recipe_sha256=_hash(data_recipe), steps=steps,
                    batch_size=spec['batch_size'], stream=stream, shard_updates=shard_updates, complete=False, shards=[])
    starts = range(0, steps, shard_updates)
    nbytes = 0
    with ExitStack() as stack:
        cache_path = directory.resolve()
        in_cache = cache_path.name == manifest['recipe_sha256']
        if in_cache and cancelled is None:  # manual prewarm directly into a hash directory
            gate = stack.enter_context(cache_path.with_suffix('.lock').open('a+b'))
            flock(gate, LOCK_EX)  # auto already holds this from the cache lookup
        # Claim before checking emptiness: two starters must never replace each other's published files.
        claim = directory / '.pregen-writer'
        claim.touch(exist_ok=False)
        stack.callback(claim.unlink)
        if any(p != claim for p in directory.iterdir()):
            raise FileExistsError(f'pregen needs an empty output directory: {directory}')
        # Workers of a SIGKILLed producer may outlive its file lock. Only its
        # coordinator can rename into the cache; workers address a unique scratch directory.
        work = Path(stack.enter_context(TemporaryDirectory(dir=directory, prefix='.lfc-work-'))) if in_cache else directory
        record = partial(_record_shard, work, spec, data_recipe, shard_updates)
        _publish(directory, manifest)
        if workers is None or min(workers, len(starts)) == 1:
            rng = np.random.default_rng(spec['seed']) if workers is None else None
            entries = map(partial(record, source=source, rng=rng), starts)
        else:
            if data_recipe['sudoku_cache'] is not None:
                # Only one downloader/converter on a cold cache. Children mmap the finished cache.
                from . import sudoku
                cache = data_recipe['sudoku_cache']
                sudoku.load_csv_grids(sudoku.ensure_split_csv('train', cache), cache_dir=cache)
            pool = ProcessPoolExecutor(min(workers, len(starts)), mp_context=get_context('spawn'),
                                       initializer=torch.set_num_threads, initargs=(1,))
            stack.callback(pool.shutdown, cancel_futures=True)
            entries = pool.map(record, starts)  # ordered metadata only; no tensor IPC
        for shard in entries:
            if cancelled is not None and cancelled.is_set():
                raise CancelledError()
            if in_cache:
                (work / shard['file']).replace(directory / shard['file'])
            manifest['shards'].append(shard)
            manifest['complete'] = shard['stop'] == steps
            size = _publish(directory, manifest)
            nbytes += (directory / shard['file']).stat().st_size
    nbytes += size  # final directory size, not the sum of intermediate manifest sizes
    elapsed = perf_counter() - tic
    return dict(out=str(directory), steps=steps, stream=stream, shards=len(starts), recipe_sha256=manifest['recipe_sha256'],
                bytes=nbytes, bytes_per_1k=nbytes * 1000 / steps, seconds=elapsed, updates_per_sec=steps / elapsed)


def _auto_workers():
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    return max(1, (cores or 1) - 1)


def _projected_bytes(spec, data_recipe, shard_updates):
    """Conservative uncompressed projection: largest bucket, deepest trace until the switch."""
    x, kind, y = _dtypes(data_recipe['vocab_size'])
    steps, batch = spec['steps'], spec['batch_size']
    cells = batch * max(spec['buckets'])
    size = steps * cells * (x.itemsize + kind.itemsize + y.itemsize)
    if spec.get('isa_mode') == 'trace':
        switch = spec['isa_answer_after']
        size += (steps if switch is None else switch) * cells * (spec['isa']['max_steps'] - 1) * y.itemsize
    # Per-draw RNG, bin/row metadata (also Sudoku), NPZ headers, manifest and allocation rounding.
    shards = (steps + shard_updates - 1) // shard_updates
    return size + steps * (512 + 32 * batch) + 8192 * (1 + shards)


def _cached(directory, spec, data_recipe, sha, timeout):
    if (directory / 'manifest.json').is_file():
        try:
            s = StoredStream(directory, spec, data_recipe, timeout)
        except (ValueError, KeyError, TypeError):  # malformed, wrong recipe, or insufficient capacity
            return None
        if s.complete and s.identity.get('recipe_sha256') == sha and all((directory / e['file']).is_file() for e in s.shards):
            return s  # content digests are still checked by the reader, before use
    return None


def _clear_recording(directory):
    # Only remove pregen artifacts from this hash directory. Never recursively
    # discard an unrelated output tree placed in the cache by mistake.
    for p in directory.iterdir():
        if p.is_dir() and not p.is_symlink() and p.name.startswith('.lfc-work-'):
            shutil.rmtree(p)
        elif (p.name in ('manifest.json', '.manifest.json.tmp', '.pregen-writer')
              or p.match('shard-*.npz') or p.match('.shard-*.npz.tmp')):
            p.unlink()
        else:
            raise FileExistsError(f'unexpected file in pregen cache: {p}')


@contextmanager
def data_route(selection, spec, source, shard_updates, timeout):
    """Resolve one fit. Cache disposition is telemetry, not resume or model identity."""
    if selection == 'online':
        yield None, 'online'
        return
    data_recipe = recipe(spec, source.vocab, source.cache)
    if selection != 'auto':
        directory = Path(selection)
        yield StoredStream(directory, spec, data_recipe, timeout), f'dir {directory}'
        return

    _check_timeout(timeout)
    sha = _hash({**data_recipe, **_stream_fields('sharded', shard_updates)})
    root = Path(os.environ.get('LFC_DATA_CACHE') or '~/.cache/lfc-data').expanduser().resolve()
    directory = root / sha
    try:
        root.mkdir(parents=True, exist_ok=True)
        gate = directory.with_suffix('.lock').open('a+b')
    except OSError as e:
        if e.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        print(f'warning: no space for pregen cache {root}; falling back to online', file=sys.stderr, flush=True)
        yield None, 'online'
        return

    # Stable inode; never unlink a lock on which another process may already wait.
    with gate, ExitStack() as stack:
        flock(gate, LOCK_EX)
        if directory.is_symlink():
            raise ValueError(f'expected a directory, not a symlink, in pregen cache: {directory}')
        stored = _cached(directory, spec, data_recipe, sha, timeout)
        if stored is None:
            need, free = _projected_bytes(spec, data_recipe, shard_updates), shutil.disk_usage(root).free
            if free < need:
                gate.close()
                print(f'warning: pregen needs {need} bytes, {free} free in {root}; falling back to online',
                      file=sys.stderr, flush=True)
                yield None, 'online'
                return
        directory.mkdir(exist_ok=True)
        # Capacity isn't hashed. Protect current readers if a later fit needs to
        # replace a shorter stream. Shared leases do not serialize matching fits.
        lease = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, lease)
        if stored is not None:
            flock(lease, LOCK_SH)
            gate.close()
            yield stored, f'auto reuse {directory}'
            return

        flock(lease, LOCK_EX)
        _clear_recording(directory)
        flock(lease, LOCK_SH)
        cancelled = Event()
        pool = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix='lfc-pregen'))
        writer = pool.submit(write, directory, spec, data_recipe, source, shard_updates, _auto_workers(), cancelled=cancelled)
        writer.add_done_callback(lambda _: gate.close())  # contenders can reuse before this trainer finishes
        stack.callback(cancelled.set)  # on trainer error/TERM, don't generate an entire unused stream
        stored = StoredStream(directory, spec, data_recipe, timeout, writer=writer)
        yield stored, f'auto generate {directory}'
        writer.result()


@contextmanager
def _resident_uploads(module):
    """Adapt just the data handoff of this CLI run; don't fork either optimizer loop.

    Both step implementations call their module's `upload` even for inputs
    already on-device. Packed TrainStep also calls batch[1].numpy() for CPU
    route layout. That one host view has an already-uploaded device alias.
    Unrelated route/page uploads retain their original implementation.
    """
    original, aliases = module.upload, {}

    def upload(t, device):
        resident = aliases.get(t)  # identity of one of the three current step inputs
        if resident is not None and resident.device == device:
            return resident
        return original(t, device)

    module.upload = upload
    try:
        yield aliases
    finally:
        module.upload = original
        aliases.clear()


@dataclass
class _HostShard:
    packed: torch.Tensor
    columns: list  # aligned (byte start, byte stop, torch dtype), in COLUMNS order
    rows: list

    def batches(self, device, batch_size, begin, end, rng, host_layout, aliases):
        packed = self.packed.to(device, non_blocking=True)  # sole input transfer for this shard
        xs, ks, ys = [packed[a:b].view(dt) for a, b, dt in self.columns]
        if host_layout:
            a, b, dt = self.columns[1]
            host_kinds = self.packed[a:b].view(dt)
        for xoff, yoff, length, ticks, meta, state in self.rows[begin:end]:
            shape, cells = (batch_size, length), batch_size * length
            x = xs.narrow(0, xoff, cells).view(shape).long()
            k = ks.narrow(0, xoff, cells).view(shape)
            y = ys.narrow(0, yoff, cells * (ticks or 1)).view((ticks, *shape) if ticks else shape).long()
            batch = (x, host_kinds.narrow(0, xoff, cells).view(shape) if host_layout else k, y)
            aliases.update(zip(batch, (x, k, y)))
            rng.bit_generator.state = state  # post-consumed draw, never the prefetch cursor
            yield meta, bool(ticks), batch
            aliases.clear()


def _check_timeout(timeout):
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError('--data-timeout must be finite and nonnegative')


class StoredStream:
    def __init__(self, directory, spec, data_recipe, timeout=DATA_TIMEOUT, *, writer=None):
        _check_timeout(timeout)
        self.directory, self.spec, self.timeout, self.writer = directory, spec, timeout, writer
        manifest = self._manifest(monotonic() + timeout, Event())
        if manifest['format'] != FORMAT:
            raise ValueError(f'unsupported pregen format (expected {FORMAT})')
        if spec['steps'] > manifest['steps']:
            raise ValueError(f"--steps {spec['steps']} exceeds the {manifest['steps']} stored updates")
        fields = _stream_fields(manifest.get('stream', 'sequential'), manifest.get('shard_updates'))
        sha = manifest['recipe_sha256']
        if sha != _hash({**data_recipe, **fields}) or sha != _hash(manifest['recipe']):
            raise ValueError('--data recipe hash mismatch (check seed, batch, tasks, curriculum and stream layout)')
        self.identity = dict(fields, recipe_sha256=sha) if fields else {}  # resume/export; no path or process count
        self.header = {k: v for k, v in manifest.items() if k not in ('shards', 'complete')}
        self.shards = []
        self._accept(manifest)
        self.dtypes = _dtypes(data_recipe['vocab_size'])

    def _wait(self, deadline, cancelled, target):
        if self.writer is not None and self.writer.done():
            self.writer.result()  # surface a failed local producer instead of waiting for a missing shard
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f'--data timed out after {self.timeout:g}s waiting for {target} in {self.directory}')
        if cancelled.wait(min(.1, remaining)):
            raise CancelledError()

    def _manifest(self, deadline, cancelled):
        while True:
            try:
                return json.loads((self.directory / 'manifest.json').read_bytes())
            except FileNotFoundError:
                self._wait(deadline, cancelled, 'manifest.json')

    def _accept(self, manifest):
        shards = manifest.pop('shards')
        complete = manifest.pop('complete', True)  # v1 had only fully committed manifests
        if not isinstance(shards, list) or manifest != self.header or shards[:len(self.shards)] != self.shards:
            raise ValueError('--data manifest header or published shard changed while reading')
        stop = self.shards[-1]['stop'] if self.shards else 0
        capacity, size = manifest['steps'], manifest.get('shard_updates')
        if size is not None and (type(size) is not int or size < 1):
            raise ValueError('invalid pregen shard size')
        for s in shards[len(self.shards):]:
            name, sha = s.get('file'), s.get('sha256')
            if (type(s.get('start')) is not int or s['start'] != stop or type(s.get('stop')) is not int
                    or not stop < s['stop'] <= capacity or (size is not None and s['stop'] != min(stop + size, capacity))
                    or not isinstance(name, str) or name in ('', '..') or Path(name).name != name
                    or not isinstance(sha, str) or len(sha) != 64):
                raise ValueError('invalid pregen shard list')
            stop = s['stop']
        if (stop == capacity) is not complete or manifest['batch_size'] != self.spec['batch_size']:
            raise ValueError('inconsistent pregen manifest counts')
        self.shards, self.complete = shards, complete

    def _stage_at(self, update, device, cancelled):
        deadline = monotonic() + self.timeout
        while not self.shards or self.shards[-1]['stop'] <= update:
            self._accept(self._manifest(deadline, cancelled))
            if not self.shards or self.shards[-1]['stop'] <= update:
                self._wait(deadline, cancelled, f'manifest entry covering update {update}')
        shard = self.shards[bisect_right(self.shards, update, key=itemgetter('stop'))]
        while True:
            try:
                return shard, self._stage(shard, device)
            except FileNotFoundError:
                self._wait(deadline, cancelled, shard['file'])

    def _stage(self, shard, device):
        path = self.directory / shard['file']
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != shard['sha256']:
                raise ValueError(f'pre-generated shard SHA-256 mismatch: {path}')
            f.seek(0)
            with np.load(f, allow_pickle=False) as z:
                index = json.loads(z['index'].tobytes())
                if len(index) != shard['stop'] - shard['start']:
                    raise ValueError(f'wrong update count: {path}')
                rows, nx, ny = [], 0, 0
                for length, ticks, meta, state in index:
                    if length not in self.spec['buckets'] or type(ticks) is not int or ticks < 0:
                        raise ValueError(f'invalid batch shape: {path}')
                    rows.append((nx, ny, length, ticks, meta, state))
                    cells = self.spec['batch_size'] * length
                    nx += cells
                    ny += (ticks or 1) * cells
                columns, size = [], 0
                for dt, count in zip(self.dtypes, (nx, nx, ny), strict=True):
                    start = size + (-size % dt.itemsize)
                    size = start + count * dt.itemsize
                    columns.append((start, size, torch.from_numpy(np.empty(0, dt)).dtype))
                # One immutable staging allocation, filled a column at a time.
                ctx = getattr(torch, device.type).device(device) if device.type in ('cuda', 'xpu') else nullcontext()
                with ctx:  # the worker need not have the training thread's current accelerator
                    host = torch.empty(size, dtype=torch.uint8, device='cpu', pin_memory=device.type != 'cpu')
                for name, dt, (a, b, _) in zip(COLUMNS, self.dtypes, columns, strict=True):
                    col = z[name]
                    if col.dtype != dt or col.ndim != 1 or col.nbytes != b - a:
                        raise ValueError(f'wrong {name} dtype/size: {path}')
                    host[a:b].numpy()[:] = col.view(np.uint8)
                    del col
        return _HostShard(host, columns, rows)

    def batches(self, device, *, rng, start, step_module, host_layout=False, on_wait=None):
        end = self.spec['steps']
        if not 0 <= start <= end:
            raise ValueError('stream position outside the training budget')
        if start == end:
            return
        cancelled = Event()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='lfc-shard') as pool, _resident_uploads(step_module) as aliases:
            try:
                pending = pool.submit(self._stage_at, start, device, cancelled)
                while pending is not None:
                    # A preempted trainer can save at this boundary even if the producer has stalled.
                    while on_wait is not None and not wait((pending,), timeout=.1).done:
                        on_wait(start)
                    shard, host = pending.result()
                    stop = shard['stop']
                    pending = pool.submit(self._stage_at, stop, device, cancelled) if stop < end else None
                    yield from host.batches(device, self.spec['batch_size'], max(0, start - shard['start']),
                                            min(end, stop) - shard['start'], rng,
                                            host_layout and device.type != 'cpu', aliases)
                    del host
                    start = stop
            finally:
                cancelled.set()  # TERM/early close must not join a full timeout of unused lookahead
