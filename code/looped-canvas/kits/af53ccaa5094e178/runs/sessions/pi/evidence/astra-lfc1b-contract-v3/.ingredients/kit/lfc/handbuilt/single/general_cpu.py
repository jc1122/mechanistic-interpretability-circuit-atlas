"""Condor CPU entry point; after --inputs pass the LFC sources and the v3 bar file for staging.

Only build/evaluate inside the worker. Return compact reports in PROBE_OUT; --export additionally
returns the one already round-tripped safetensors export. From SOFT/train prefer `single.run`.
"""
import os
from pathlib import Path
import shutil
import sys
import unittest

sys.path.insert(0, '.')
sys.path.insert(0, 'runs/handbuilt/math/unroll/RLL/SOFT/train')


def main():
    args = sys.argv[1:]
    if '--inputs' in args:
        args = args[:args.index('--inputs')]
    if args in (['regression'], ['tests']):
        names = ['lfc.handbuilt.single.test_cpu']
        if args == ['tests']:
            names.append('lfc.handbuilt.single.test_general')
        suite = unittest.defaultTestLoader.loadTestsFromNames(names)
        return not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    if args[:1] == ['debug']:
        from lfc.handbuilt.single.general_debug import main as debug
        debug(args[1:])
        return 0
    if args == ['smoke']:
        suite = unittest.defaultTestLoader.loadTestsFromName('lfc.handbuilt.single.test_general')
        return not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    from lfc.handbuilt.single import run
    out = Path(os.environ['PROBE_OUT'])
    out.mkdir(parents=True, exist_ok=True)
    export = '--export' in args
    if export:
        args.remove('--export')
    run.main(['--net', 'general', *args, '--summary', str(out/'summary.json')])
    if export:
        shutil.copyfile('/tmp/lfc_handbuilt_general/general.safetensors', out/'general.safetensors')
    return 0


if __name__ == '__main__':
    sys.exit(main())
