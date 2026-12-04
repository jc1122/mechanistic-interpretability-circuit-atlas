"""Re-run a fixed sample of the stage-1 certification on CPU and compare it with the published joins.
No training, no optimiser; the certification's own unit code (certfinal.py, a4c.py) runs unchanged.

    python looped-canvas/stage1/reproduce.py [--jobs N] [--out repro.json]      (from the atlas code/ directory)

The sample (repro-ref.json `sample`), each task in its own CPU process (--jobs at a time, one thread each):
  par  the seven parity tiles of deck.py: argmax ids at every tick, row tokens and veto counters equal par-ref.json;
  g1   one G1 v4 bin per frame (copy, tables, isa, bind, countsort, dyck, chase; editdist's G1 is its R blank): the
       certification's first 256-row tile of the 1,024-row bin, both route seeds, both reads, and the bypass arm;
  r    A2 repair on two frames (isa, chase), conditions blank and start10: the first 256-row tile of each unit, with the
       whole stack installed;
  a4   bar 4, grid 9 (ternary/shift/1701: the grid that failed before the row-scale rule) on every frame, the whole stack
       projected by a4c.py's rules with the row-scale literal rule, 8 rows per bin (a4c.py's CPU screen).
A task passes when
  par  as deck.py;
  g1   the tile equals the certification's recorded tile (normal and bypass counts, reads, batch key) and the published
       G1 join gives the bin exact with the bypass failing;
  r    every trial's counts and every veto counter equal the recorded tile (normal and bypass arms, rows, strict rows,
       false DONE), the known-answer test never fails, and the published R join gives the unit strict on all 1,024 rows
       with no false DONE (the known-answer counters are not compared: doneveto runs that test once per process, and a
       certification worker that had already run it for an earlier unit records none);
  a4   the unit is exact with zero bad, status, answer, unstable-DONE and false-DONE counts, and its smallest retained
       reader margin is at least the published grid-9 value (a subset cannot be worse than the whole deck).
The recorded tiles and the join rows are in repro-ref.json (with the SHA-256 of each published join file under joins/).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import deck as DK  # noqa: E402

A4_ROWS = 8
COUNTS = ('bad', 'status_bad', 'answer_bad', 'unstable_done', 'false_done')


def tasks(ref):
    s = ref['sample']
    out = [f"a4|{fr}" for fr in s['a4']['frames']] + list(s['r']) + [f'g1|{b}|0|1,2' for b in s['g1']] + ['par']
    cost = lambda t: 0 if t.startswith(('a4|isa', 'r|stage1|isa')) else 1 if t.startswith(('g1|isa', 'a4|')) else 2
    return sorted(out, key=cost)


# ------------------------------------------------------------------ child: one task in the certification runtime

def child(task, nets):
    os.environ['PROBE_OUT'] = tempfile.mkdtemp(prefix='lfc-repro-')
    kit = Path(nets.pop('_kit'))
    os.chdir(kit); sys.path[:0] = [str(kit/DK.KIT5), str(kit)]
    sys.dont_write_bytecode = True
    t0 = time.monotonic()
    if task.startswith('a4|'):
        import a4c
        a4c.patch(); a4c.ORIG.update(nets); cf = a4c.cf
        cf.init_worker(dict(nets), 'cpu', 1, DK.DRAW_KEY, A4_ROWS, 256, rbatch=A4_ROWS); cf.QCHUNK = A4_ROWS
        fr = task.split('|')[1]; r = a4c.a4_unit(fr, 9); res = r['result']
        got = dict(setting=r['setting'], exact=bool(res.get('exact')), counts={c: res.get(c, 0) for c in COUNTS},
                   error=res.get('error'), min_reader_retained=res.get('min_reader_retained'), rows=A4_ROWS)
    else:
        import certfinal as cf
        if task == 'par':
            cf.init_worker(dict(nets), 'cpu', 1, DK.DRAW_KEY, 64, 256, rbatch=64)
            ref = json.loads(cf.PAR_REF.read_text()); p = cf.parref(); tiles = []
            for t, r in zip(p['tiles'], ref['tiles']):
                mode = t['mode']
                fired = None if mode == 'clean' else sum(v for k, v in t['counters'].get(cf.FIRE[mode], {}).items() if k in ('vetoed', 'swaps'))
                tiles.append(dict(tile=f"{t['panel']}:{t['bin']}:{mode}", equal=t['sha'] == r['sha'] and t['tokens'] == r['tokens'] and t['counters'] == r['counters'],
                                  fired=fired))
            got = dict(tiles=tiles, reference_tiles=len(ref['tiles']))
        else:
            cf.init_worker(dict(nets), 'cpu', 1, DK.DRAW_KEY, 1024, 256, rbatch=256)
            got = cf.jsonable(cf.perform(task)['result'])
    got['wall'] = round(time.monotonic() - t0, 1)
    import torch
    got['threads'] = torch.get_num_threads()
    return got


# ------------------------------------------------------------------ parent: compare with the recorded tiles and joins

def g1_view(res):
    keys = ('n', 'span', 'reads', 'queries', 'route_seed', 'batch_key', 'normal', 'normal_first', 'skip', 'skip_first')
    return {s: {k: v[k] for k in keys} for s, v in res['seeds'].items()}


def r_view(res):
    out = {}
    for b, v in res['bins'].items():
        for t, tr in v['trials'].items():
            out[f'{b}|{t}'] = dict(normal=tr['normal']['counts'], skip=tr['skip']['counts'], worst_suffix_from=tr['normal']['worst_suffix_from'],
                                   need=v['need'], deadline=v['deadline'], hold=v['hold'], data_seed=v['data_seed'], batch_key=v['batch_key'])
    return dict(tile=res['tile'], trials=out, veto=res['veto'])


KAT = ('kat_runs', 'kat_fail')


def veto_view(v):
    """The veto counters without the known-answer-test counters: doneveto runs that test once per process and caches the
    result, so whether a unit shows it depends on what ran before in the same process. Returns (view, kat_fail)."""
    out = {g: {k: n for k, n in c.items() if not (g == 'monitor' and k in KAT)} for g, c in v.items()}
    return out, v.get('monitor', {}).get('kat_fail', 0)


def judge(task, got, ref):
    """-> (ok, one-line detail)."""
    if 'error_trace' in got:
        return False, 'error: ' + got['error_trace'].strip().splitlines()[-1][:200]
    if task == 'par':
        ok = len(got['tiles']) == got['reference_tiles'] == 7 and all(t['equal'] for t in got['tiles']) and \
            all(t['fired'] for t in got['tiles'] if t['fired'] is not None)
        return ok, f"{sum(t['equal'] for t in got['tiles'])}/7 tiles equal; firing tiles fired " + \
            ','.join(str(t['fired']) for t in got['tiles'] if t['fired'] is not None)
    if task.startswith('g1|'):
        b = task.split('|')[1]; rec = ref['units'][task]['recorded']; view = g1_view(got)
        rows = [r for r in ref['join_rows']['G1'] if r['bin'] == b]
        join_ok = len(rows) == 2 and all(r['exact'] == 'True' and r['bypass_fails'] == 'True' for r in rows)
        s1 = view['1']
        return view == rec and join_ok, (f"tile {s1['span']} normal {s1['normal']} bypass {s1['skip']} (seeds 1,2); recorded tile "
                                         f"{'equal' if view == rec else 'DIFFERS'}; join: exact, bypass fails" + ('' if join_ok else ' NOT'))
    if task.startswith('r|'):
        rec = ref['units'][task]['recorded']; view = r_view(got)
        unit = '|'.join(task.split('|')[:5]); rows = [r for r in ref['join_rows']['R'] if r['unit'] == unit]
        join_ok = len(rows) == 1 and rows[0]['n'] == rows[0]['strict_rows'] == '1024' and rows[0]['false_done'] == '0'
        (mine, kat_fail), (theirs, _) = veto_view(view['veto']), veto_view(rec['veto'])
        same = view['trials'] == rec['trials'] and mine == theirs and kat_fail == 0
        (k, tr), = view['trials'].items()
        return same and join_ok, (f"tile {view['tile']['lo']}-{view['tile']['hi']}: strict {tr['normal']['strict_rows']}/{tr['normal']['n']}, false DONE "
                                  f"{tr['normal']['false_done']}, bypass strict {tr['skip']['strict_rows']}; recorded tile "
                                  f"{'equal' if same else 'DIFFERS'}; join {rows[0]['strict_rows'] if rows else '?'}/1024 fd {rows[0]['false_done'] if rows else '?'}")
    if task.startswith('a4|'):
        fr = task.split('|')[1]; rows = [r for r in ref['join_rows']['Q4'] if r['frame'] == fr]
        pub = float(rows[0]['min_reader_retained']); mine = got['min_reader_retained']
        ok = (got['exact'] and not any(got['counts'].values()) and not got['error'] and mine is not None and mine >= pub - 1e-12
              and len(rows) == 1 and rows[0]['exact'] == 'True' and got['setting'] == rows[0]['setting'])
        return ok, (f"{got['setting']} {A4_ROWS} rows/bin: {'exact' if got['exact'] else 'NOT exact'}, counts {sum(got['counts'].values())}; "
                    f"retained {mine:.6g} vs published {pub:.6g}" + (' (equal)' if mine == pub else ''))
    raise ValueError(task)


def run_child(task, nets, kit):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(dict(nets, _kit=str(kit)), f); arg = f.name
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--child', task, '--nets', arg],
                       capture_output=True, text=True)
    os.unlink(arg)
    line = next((x for x in reversed(r.stdout.splitlines()) if x.startswith('{')), None)
    if r.returncode or line is None:
        return dict(error_trace=(r.stderr or r.stdout)[-3000:], wall=round(time.monotonic() - t0, 1))
    return json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--jobs', type=int, default=min(8, len(os.sched_getaffinity(0))))
    ap.add_argument('--out', help='write the JSON result here')
    ap.add_argument('--only', help='comma list of task prefixes (e.g. par,g1|copy)')
    ap.add_argument('--child', help=argparse.SUPPRESS)
    ap.add_argument('--nets', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        import traceback
        try:
            print(json.dumps(child(a.child, json.loads(Path(a.nets).read_text()))))
        except Exception:
            print(json.dumps(dict(error_trace=traceback.format_exc()[-3000:])))
        return
    t0 = time.monotonic()
    stack = json.loads((HOME/'stack.json').read_text()); ref = json.loads((HOME/'repro-ref.json').read_text())
    for name, digest in ref['joins'].items():
        if DK.sha(HOME/'evidence/joins'/name) != digest:
            raise SystemExit('published join changed: ' + name)
    if DK.sha(HOME/'a4c.py') != stack['literal_rule']['driver_sha256']:
        raise SystemExit('a4c.py is not the pinned bar-4 driver')
    kit, nfiles = DK.check_kit(stack)
    nets = {k: p for k, (p, _) in DK.members(stack).items()}
    todo = [t for t in tasks(ref) if not a.only or t.startswith(tuple(a.only.split(',')))]
    print(f'{len(todo)} tasks, {a.jobs} at a time (CPU, 1 thread each)', flush=True)
    results = {}

    def one(task):
        got = run_child(task, nets, kit); ok, detail = judge(task, got, ref)
        results[task] = dict(ok=ok, detail=detail, wall=got.get('wall'), result=got)
        print(('PASS' if ok else 'FAIL'), task, '|', detail, f"| {got.get('wall', 0):.0f}s", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(one, todo))
    ok = len(results) == len(todo) and all(r['ok'] for r in results.values())
    import torch
    doc = dict(schema='atlas-lfc-repro/1', ok=ok, tasks=len(todo), passed=sum(r['ok'] for r in results.values()),
               wall_s=round(time.monotonic() - t0), jobs=a.jobs, runtime_files=nfiles,
               nets={k: DK.sha(p) for k, p in nets.items()}, results={t: results[t] for t in todo},
               versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                             safetensors=__import__('safetensors').__version__, numpy=__import__('numpy').__version__))
    if a.out:
        Path(a.out).write_text(json.dumps(doc, indent=1) + '\n')
    print('REPRODUCE', 'PASS' if ok else 'FAIL', f"{doc['passed']}/{len(todo)} tasks, {doc['wall_s']} s")
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
