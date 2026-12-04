"""Runner entry point. The marked kit supplies stock LFC + STATUS. Add stock extensions,
not a copy/patch of either tree. From repo root: python -B path/to/stage1b/run.py test.
For a staged runner set LFC1B_KIT and LFC1B_LFC to the kit root and extension package dir.
Use -B (or PYTHONDONTWRITEBYTECODE=1) on the read-only trees.
"""
import os
from pathlib import Path
import sys


def boot():
    extension = Path(os.environ.get('LFC1B_LFC', Path(__file__).resolve().parents[1]))
    kit = os.environ.get('LFC1B_KIT')
    if not kit:
        rel = Path('runs/sessions/pi/evidence/astra-lfc-c5-done-v1/stage')
        kit = next(p/rel for p in extension.parents if (p/rel/'lfc/status_wire.py').exists())
    sys.path.insert(0,str(kit))
    import lfc
    if not (Path(lfc.__file__).parent/'status_wire.py').is_file():
        raise ValueError('wrong LFC base; need the marked C5 source kit')
    lfc.__path__.append(str(extension))


def main():
    boot()
    name = sys.argv.pop(1) if len(sys.argv)>1 else ''
    if name == 'test':
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromNames(['lfc.stage1b.test_stage1b', 'lfc.stage1b.test_ed_kernel'])
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if name == 'compile-strip':
        from lfc.stage1b.ed_compile import main as compile_strip
        return compile_strip()
    if name == 'recovery':
        from lfc.stage1b.recovery import main as score
        return score()
    if name == 'g1':
        from lfc.stage1b.blank import main as score
        return score()
    if name == 'quant':
        from lfc.stage1b.quant import main as score
        return score()
    raise SystemExit('usage: run.py {test|compile-strip|g1|recovery|quant} [options]')


if __name__ == '__main__':
    raise SystemExit(main())
