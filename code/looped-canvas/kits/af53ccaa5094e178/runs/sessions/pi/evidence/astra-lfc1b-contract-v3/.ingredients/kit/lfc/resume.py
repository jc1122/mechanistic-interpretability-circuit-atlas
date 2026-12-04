"""Latest step-boundary training image (distinct from the final model format)."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
from time import monotonic

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
import torch

FORMAT = 'lfc.resume.v1'


def resume_args(p):
    p.add_argument('--checkpoint-every-sec', type=float, default=300., metavar='N',
                   help='checkpoint at the first completed update after N seconds (0: every update; default 300)')
    p.add_argument('--resume', choices=('auto',), help='continue a matching resume image; default: start fresh')


def _atomic(path, write):
    # One active writer per run directory. Even SIGKILL leaves at most one
    # scratch file per target, never a partially overwritten checkpoint.
    tmp = path.with_name('.' + path.name + '.tmp')
    tmp.unlink(missing_ok=True)
    try:
        write(tmp)
        with tmp.open('rb') as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def _tensor_refs(value, key, tensors):
    """Extract the few tensors in metadata (RNGs, window, fused group LR)."""
    if isinstance(value, torch.Tensor):
        tensors[key] = value
        return {'$tensor': key}
    if isinstance(value, dict):
        return {k: _tensor_refs(v, f'{key}.{k}', tensors) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_tensor_refs(v, f'{key}.{i}', tensors) for i, v in enumerate(value)]
    return value


class TrainingImage:
    def __init__(self, directory, recipe, model, optimizer, data_rng, *, route_rng=None, scaler=None):
        self.path = Path(directory) / 'resume.safetensors'
        self.sidecar = self.path.with_suffix('.json')
        self.model, self.optimizer, self.scaler = model, optimizer, scaler
        self.data_rng, self.route_rng = data_rng, route_rng
        p = next(model.parameters())
        self.device = p.device
        self.backend = None if p.device.type == 'cpu' else getattr(torch, p.device.type)
        self.recipe = dict(recipe, config=model.config.fields(), dtype=str(p.dtype),
                           backend='rocm' if p.device.type == 'cuda' and torch.version.hip else p.device.type)

    def _rng_state(self):
        alg, keys, pos, has_gauss, cached = np.random.get_state()
        version, words, gauss = random.getstate()
        return dict(torch_cpu=torch.get_rng_state(),
                    device=None if self.backend is None else self.backend.get_rng_state(self.device),
                    route=None if self.route_rng is None else self.route_rng.get_state(),
                    data=self.data_rng.bit_generator.state,
                    numpy=(alg, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
                    python=(version, torch.tensor(words, dtype=torch.int64), gauss))

    def _restore_rng(self, rng):
        torch.set_rng_state(rng['torch_cpu'])
        if self.backend is not None:
            self.backend.set_rng_state(rng['device'], self.device)
        if self.route_rng is not None:
            self.route_rng.set_state(rng['route'])
        self.data_rng.bit_generator.state = rng['data']
        alg, keys, *rest = rng['numpy']
        np.random.set_state((alg, keys.numpy().astype(np.uint32), *rest))
        version, words, gauss = rng['python']
        random.setstate((version, tuple(words.tolist()), gauss))

    def save(self, step, extra):
        opt = self.optimizer.state_dict()
        tensors = {f'model.{k}': v for k, v in self.model.state_dict().items()}
        # AdamW's per-parameter slots are tensors, including its (sparse in
        # routed banks) step counters. Don't repeat this key index in JSON.
        tensors.update({f'optimizer.{i}.{k}': v for i, slots in opt['state'].items() for k, v in slots.items()})
        state = dict(format=FORMAT, recipe=self.recipe, step=step, optimizer={'param_groups': opt['param_groups']},
                     rng=self._rng_state(), scaler=None if self.scaler is None else self.scaler.state_dict(), extra=extra)
        text = json.dumps(_tensor_refs(state, 'state', tensors), allow_nan=False, separators=(',', ':'))
        cpu = {k: t.detach().cpu().contiguous() for k, t in tensors.items()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # POSIX has no atomic two-file rename. Commit ALL state in this inode;
        # resume.json is its readable mirror, never paired with older tensors.
        _atomic(self.path, lambda p: save_file(cpu, p, metadata={'format': FORMAT, 'state': text}))
        _atomic(self.sidecar, lambda p: p.write_text(text + '\n', encoding='utf8'))

    def restore(self, mode):
        # Discard scratch left by a killed writer, even on a short restart
        # that will finish before the next periodic checkpoint.
        for path in (self.path, self.sidecar):
            path.with_name('.' + path.name + '.tmp').unlink(missing_ok=True)
        if mode != 'auto' or not self.path.exists():
            return 0, {}
        try:
            f = safe_open(self.path, framework='pt', device='cpu')
            header = f.metadata() or {}
            if header.get('format') != FORMAT:
                raise ValueError('not an LFC resume image')
            meta = json.loads(header['state'])
            saved = meta['recipe']
            if self.recipe.get('trainer') == 'lfc':  # pre-flag v1 images used these defaults
                saved['config'] = {'rope': 'on', 'bank_init': 'random', 'bank_init_from': None, **saved['config']}
                stored = saved.get('answer_horizon', 'all')
                requested = self.recipe.get('answer_horizon', 'all')
                if saved.get('trainer') == 'lfc' and stored != requested:
                    raise RuntimeError(f'Cannot resume {self.path}: --answer-horizon {requested} differs from '
                                       f'checkpoint {stored}. Use a new run directory to change it.')
            if saved != self.recipe or (meta['scaler'] is None) != (self.scaler is None):
                raise ValueError('recipe differs')
            if type(meta['step']) is not int or not 0 <= meta['step'] <= self.recipe['lr_schedule']['steps']:
                raise ValueError('step outside the training budget')
        except (SafetensorError, ValueError, KeyError, TypeError) as exc:
            print(f'Ignoring {self.path}: {exc}; starting fresh', file=sys.stderr)
            return 0, {}
        with f:
            text = header['state']
            state = json.loads(text, object_hook=lambda d: f.get_tensor(d['$tensor']) if d.keys() == {'$tensor'} else d)
            weights, slots = {}, {}
            for key in f.keys():
                if key.startswith('model.'):
                    weights[key.removeprefix('model.')] = f.get_tensor(key)
                elif key.startswith('optimizer.'):
                    _, i, name = key.split('.', 2)
                    slots.setdefault(int(i), {})[name] = f.get_tensor(key)
            # Copy into existing Parameter storage: fast banks have stacked views.
            self.model.load_state_dict(weights, strict=True)
            groups = state['optimizer']['param_groups']
            for group in groups:
                if isinstance(group['lr'], torch.Tensor):
                    group['lr'] = group['lr'].to(self.device)
            self.optimizer.load_state_dict(dict(state=slots, param_groups=groups))
            if self.scaler is not None:
                self.scaler.load_state_dict(state['scaler'])
            self._restore_rng(state['rng'])
        if not self.sidecar.exists() or self.sidecar.read_bytes() != (text + '\n').encode():
            _atomic(self.sidecar, lambda p: p.write_text(text + '\n', encoding='utf8'))
        print(f'Resuming {self.path} at step {state["step"]}', file=sys.stderr)
        return state['step'], state['extra']


class CheckpointTimer:
    """Defer SIGTERM (including during setup) until model, streams and log agree."""
    def __init__(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('--checkpoint-every-sec must be finite and nonnegative')
        self.seconds = seconds
        self.stopping = False

    def __enter__(self):
        def request_stop(signum, frame):
            self.stopping = True
        self.previous = signal.signal(signal.SIGTERM, request_stop)
        self.deadline = monotonic() + self.seconds
        return self

    def __exit__(self, *_):
        signal.signal(signal.SIGTERM, self.previous)

    @contextmanager
    def updates(self, start, save):
        step = start

        def completed(n):
            nonlocal step
            step = n
            if self.stopping or monotonic() >= self.deadline:
                save(step)
                self.deadline = monotonic() + self.seconds
                if self.stopping:
                    raise SystemExit(128 + signal.SIGTERM)

        if self.stopping:
            completed(start)
        yield completed
        if self.stopping:  # e.g. SIGTERM during final model publication
            completed(step)
