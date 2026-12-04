"""Rebuild the five stage-1 members from the shipped source on CPU and compare them with the published files.
No training, search or optimiser: every member is an analytic construction or a deterministic calibration.

    python looped-canvas/stage1/rebuild.py [--out rebuild.json] [--keep DIR]      (from the atlas code/ directory)

1. Checks the certification runtime (kits/<stage>/) and fetches the five published members as deck.py does.
2. Boots the runtime as the certification did (kit 'q1') and rebuilds, in a scratch directory:
   block  Q1 from code (ladder.py) -> tie `shared` -> vo4 + g2 -> chips+replica: isamargin.q1build, unchanged
          (it also checks its own round trips and clean log-prob parity against Q1);
   part   rules/contract.py compile_readers on the recorded parent config (rebuild-inputs.json; no parent tensor is read);
   veto   doneveto.VLab on the rebuilt part (proof deck, known-answer case, margin gate) -> doneveto.save's tensors,
          with frameveto.export's metadata. One tensor is a recorded input: kat.0.soft, the known-answer case's
          converged soft canvas, was computed under the earlier calibration runtime (doneveto-v1), and this runtime
          recomputes it within 1 ulp. The rebuild checks that bound and an equal argmax, then carries the published
          values into the rebuilt file;
   pv     promptveto.Rules.build() -> promptveto.save;
   sv     segveto.Rules.build() -> segveto.save.
3. Compares each rebuilt file with the published one: the same tensor names, dtypes, shapes and bytes, and the same
   metadata dict. File SHA-256s are not compared: safetensors writes the metadata keys in a varying order.
Passes when all five members are equal. Metadata values that are recorded rather than computed are listed in
rebuild-inputs.json; the report names them per member.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import deck as DK  # noqa: E402  (check_kit, members, KIT5)


def same_files(a, b):
    """-> dict: tensors (count), tensors_equal, metadata_equal, and the names that differ."""
    import torch
    from safetensors import safe_open
    ta, tb, ma, mb = {}, {}, {}, {}
    for p, t, m in ((a, ta, ma), (b, tb, mb)):
        with safe_open(str(p), 'pt') as f:
            m.update(f.metadata() or {})
            for k in f.keys():
                t[k] = f.get_tensor(k)
    raw = lambda x: x.contiguous().reshape(-1).view(torch.uint8)
    diff = sorted(set(ta) ^ set(tb)) + sorted(k for k in set(ta) & set(tb)
                                             if ta[k].dtype != tb[k].dtype or ta[k].shape != tb[k].shape or not torch.equal(raw(ta[k]), raw(tb[k])))
    mdiff = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
    return dict(tensors=len(tb), tensors_equal=not diff, metadata_equal=not mdiff, tensors_differ=diff[:20], metadata_differ=mdiff)


def build_block(out):
    import certfinal as cf
    cf.IM.W.OUT = out
    rc = cf.IM.q1build()
    rep = json.loads((out/'q1build.json').read_text())
    return out/'q1_final.safetensors', dict(q1build_rc=rc, q1_is_ladder_v1=rep['q1']['is_ladder_v1_q1'],
                                            per_wire_equals_fixed=rep['per_wire_equals_fixed'], fix_only=rep['fix_only'],
                                            parity_vs_q1=rep['parity_vs_q1'].get('identical'), stored=len(rep['stored']),
                                            seconds=rep['seconds'])


def build_part(out, rec):
    import torch
    from lfc import checkpoint
    from lfc.model import LFC, Config
    from lfc.stage1b.rules import contract
    torch.manual_seed(0)
    parent = LFC(Config(**rec['parent_config'])).eval().requires_grad_(False)
    parent.temperature = rec['parent_temperature']; parent.train_streams = json.loads(json.dumps(rec['parent_train_streams']))
    row = contract.compile(parent, readers='isa'); m = row['net']
    dst = out/'part.safetensors'; checkpoint.save(dst, m)
    return dst, dict(kind=row['kind'], width=row['width'], heads=row['heads'], parameters=row['parameters'])


def build_veto(out, part, part_sha, rec, published):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from lfc.stage1b import doneveto as D, frameveto as FV, probe as P, quant as Q, recovery as R
    torch.set_num_threads(1); torch.manual_seed(0)
    m = R.load(part, 'cpu')
    cases = P.deck('isa')
    bars = Q.gate2.pinned_json(Q.gate2.default_bars(), Q.gate2.BARS_SHA)
    wide = [c for c in Q.cases('stage1', 16, 'diagnostic', 4, bars) if c.name.split('/')[0] in P.SKILLS['isa']]
    kc = D.kat_cases(cases, wide, n=rec['kat']['n'], pick=rec['kat']['pick'])
    lab = D.VLab(m, cases, kat_cases=kc, gate=dict(rec['gate_fractions']), veto=True, look=1, log=lambda *a, **k: None)
    tmp = out/'doneveto.safetensors'
    D.save(lab, tmp, dict(skill='isa', source_sha256=part_sha, deck=json.dumps([c.name for c in cases])))
    with safe_open(str(tmp), 'pt') as f:
        meta = dict(f.metadata())
    if meta.pop('look') != '1':
        raise SystemExit('veto: look is not 1')
    meta.update(frame='isa', frame_schema=FV.SCHEMA, **rec['metadata_recorded'])
    t, pub, recorded = load_file(str(tmp)), load_file(str(published)), {}
    for k in rec['recorded_tensors']:   # recomputed, checked against the published values, then carried over
        a, b = t[k], pub[k]; ulp = (a.view(torch.int32).long() - b.view(torch.int32).long()).abs()
        recorded[k] = dict(values=a.numel(), differ=int((ulp > 0).sum()), max_ulp=int(ulp.max()),
                           argmax_equal=bool(torch.equal(a.argmax(-1), b.argmax(-1))))
        if a.shape != b.shape or a.dtype != b.dtype or recorded[k]['max_ulp'] > 1 or not recorded[k]['argmax_equal']:
            raise SystemExit(f'veto: recomputed {k} is not within 1 ulp of the recorded values: {recorded[k]}')
        t[k] = b
    dst = out/'veto.safetensors'; save_file(t, str(dst), metadata=meta)
    return dst, dict(deck=[c.name for c in cases], kat=[c.name for c in kc], recorded_metadata=sorted(rec['metadata_recorded']),
                     recorded_tensors=recorded,
                     note="source_sha256 = the published part's file SHA-256 (the rebuilt part's content equals it)")


def build_pv(out, rec):
    from lfc.stage1b import promptveto as PV
    rules = PV.Rules.build(); h = hashlib.sha256()
    for k in PV.KEYS:   # promptveto-v1's rules digest: name, shape, dtype, int64 bytes in KEYS order
        t = getattr(rules, k).contiguous(); h.update(f'{k}{tuple(t.shape)}{t.dtype}'.encode()); h.update(t.numpy().tobytes())
    dst = out/'pv.safetensors'
    PV.save(rules, dst, dict(rec['metadata_recorded'], rules_digest=h.hexdigest(), promptveto_py=DK.sha(PV.__file__)))
    return dst, dict(recorded_metadata=sorted(rec['metadata_recorded']))


def build_sv(out, rec):
    from lfc.stage1b import segveto as SV
    dst = out/'sv.safetensors'; SV.save(SV.Rules.build(), dst, dict(rec['metadata_recorded']))
    return dst, dict(recorded_metadata=sorted(rec['metadata_recorded']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='write the JSON result here')
    ap.add_argument('--keep', help='copy the rebuilt files into this directory')
    ap.add_argument('--only', help='comma list of members to rebuild (default: all five)')
    a = ap.parse_args()
    out_json = Path(a.out).resolve() if a.out else None
    keep = Path(a.keep).resolve() if a.keep else None
    stack = json.loads((HOME/'stack.json').read_text()); rec = json.loads((HOME/'rebuild-inputs.json').read_text())
    kit, nfiles = DK.check_kit(stack)
    nets = DK.members(stack)
    work = Path(tempfile.mkdtemp(prefix='lfc-rebuild-'))
    sys.dont_write_bytecode = True
    os.environ['PROBE_OUT'] = str(work)
    os.chdir(kit); sys.path[:0] = [str(kit/DK.KIT5), str(kit)]
    import certfinal as cf
    import torch
    cf.boot(); cf.torch_setup('cpu', 1)
    want = a.only.split(',') if a.only else ['block', 'part', 'veto', 'pv', 'sv']
    res, files = {}, {}
    for k in want:
        t0 = time.monotonic(); d = work/k; d.mkdir()
        if k == 'block': p, info = build_block(d)
        elif k == 'part': p, info = build_part(d, rec['part'])
        elif k == 'veto':
            part = files.get('part', nets['part'][0])   # the rebuilt part when it was rebuilt in this run
            p, info = build_veto(d, part, stack['files']['part']['sha256'], rec['veto'], nets['veto'][0])
            info['part'] = 'rebuilt' if 'part' in files else 'published'
        elif k == 'pv': p, info = build_pv(d, rec['pv'])
        elif k == 'sv': p, info = build_sv(d, rec['sv'])
        else: raise SystemExit('unknown member ' + k)
        files[k] = p
        cmp = same_files(p, nets[k][0])
        res[k] = dict(equal=cmp['tensors_equal'] and cmp['metadata_equal'], **cmp, build=info, seconds=round(time.monotonic() - t0, 1))
        note = ''.join(f" ({n} recorded: recomputed within {r['max_ulp']} ulp on {r['differ']}/{r['values']} values, argmax equal)"
                       for n, r in info.get('recorded_tensors', {}).items())
        print(('OK  ' if res[k]['equal'] else 'DIFF'), k, cmp['tensors'], 'tensors', 'equal' if cmp['tensors_equal'] else cmp['tensors_differ'],
              'metadata', 'equal' if cmp['metadata_equal'] else cmp['metadata_differ'], f"{res[k]['seconds']:.0f}s" + note, flush=True)
        if keep:
            keep.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, keep/f'{k}.safetensors')
    ok = len(res) == len(want) and all(r['equal'] for r in res.values())
    doc = dict(schema='atlas-lfc-rebuild/1', ok=ok, members=res, runtime_files=nfiles,
               published={k: dict(sha256=DK.sha(p), source=s) for k, (p, s) in nets.items()},
               versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                             safetensors=__import__('safetensors').__version__, numpy=__import__('numpy').__version__))
    if out_json:
        out_json.write_text(json.dumps(doc, indent=1) + '\n')
    shutil.rmtree(work, ignore_errors=True)
    print('REBUILD', 'PASS' if ok else 'FAIL')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
