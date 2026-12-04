"""opus-lfc1b-scaletie-v2 (byte copy of scaletie-v1 kit.py except this line and E): process-private overlay kits (CPU workers only). Never edits a shared kit.

FAMILY -> its source kit (read-only), with lfc/model.py replaced by the pinned kits/<FAMILY>.model.py (built as text
by buildkit.py: source model.py + that family's own loader patch + the opt-in `readout_fix` and `scale_tie` config
fields; SHA-256 pinned in kits/pins.json). Every other kit file is a symlink to the source kit, so a worker needs no `patch` binary. With both fields
empty, fields() drops them and every certified export loads with its original config, state and forward.
"""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

E = Path('runs/sessions/pi/evidence/opus-lfc1b-scaletie-v2')
EV = E.parent
L = Path('runs/handbuilt/math/unroll/RLL/SOFT/train/lfc')
SOURCE = {'v3': EV/'astra-lfc1b-contract-v3/.ingredients/kit', 'el': EV/'astra-lfc1b-seal-v1/.kit',
          'cd2': EV/'astra-lfc1b-seal-v1/.kit', 'switch': EV/'astra-lfc1b-contract-v3/.ingredients/kit',
          'switch2': EV/'astra-lfc1b-contract-v3/.ingredients/kit'}  # switch2 = switch + chip_chart (scaletie-v2)
OVERLAY = {'switch2': ('chipgen.py',)}  # scaletie-v2: modules of this evidence dir placed in the overlay's lfc/


def pinned(family):
    f = E/'kits'/(family + '.model.py'); h = hashlib.sha256(f.read_bytes()).hexdigest()
    sums = json.loads((E/'kits/pins.json').read_text())
    if sums.get(f.name) != h: raise SystemExit(f'{f}: SHA-256 {h} is not the pinned one')
    return f, h


def overlay(family):
    src = SOURCE[family].resolve(); f, h = pinned(family)
    kit = Path(tempfile.mkdtemp(prefix='scaletie2-kit-')); p = kit/'lfc'; p.mkdir()
    for x in (src/'lfc').iterdir():
        if x.name != 'model.py': (p/x.name).symlink_to(x)
    (p/'model.py').write_bytes(f.read_bytes())
    for name in OVERLAY.get(family, ()): (p/name).write_bytes((E/name).read_bytes())
    return kit, h


def boot(family, extra_paths=()):
    """Single-thread BLAS, overlay kit, stage1b extension on lfc.__path__. Returns (kit root, model.py SHA-256)."""
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ[key] = '1'
    kit, h = overlay(family)
    os.environ.update(LFC1B_KIT=str(kit), LFC1B_LFC=str(L.resolve()))
    sys.path.insert(0, str((L/'stage1b').resolve())); import run; run.boot()
    sys.path[:0] = [str(Path(x).resolve()) for x in extra_paths]
    import torch
    torch.set_num_threads(1); torch.manual_seed(0)
    return kit, h
