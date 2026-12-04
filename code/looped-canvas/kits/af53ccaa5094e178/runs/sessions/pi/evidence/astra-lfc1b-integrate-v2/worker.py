"""One admitted single-threaded CPU. Build-time inputs only; all artifacts in PROBE_OUT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, '.')
L = Path('runs/handbuilt/math/unroll/RLL/SOFT/train/lfc').resolve()
E = Path('runs/sessions/pi/evidence/astra-lfc1b-integrate-v2').resolve()
G = Path('runs/analysis/reads/aem_rllm_20261122/lfc_g1_bars_v4.json')
G2 = Path('runs/analysis/reads/lfc_stage2/g2_bars_v1.json')

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['inventory','build','test','g1','recovery','wells','quant','witness','join'])
    p.add_argument('--profiles',type=Path);p.add_argument('--rail',type=Path);p.add_argument('--net',type=Path);p.add_argument('--sha');p.add_argument('--receipt',type=Path);p.add_argument('--c5',type=Path);p.add_argument('--strip',type=Path)
    p.add_argument('--modules',nargs='*');p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--options',default='[]');p.add_argument('--ship',nargs='*');a=p.parse_args()
    for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
    os.environ.update(LFC1B_KIT=str(E/'.kit'),LFC1B_LFC=str(L),PYTHONDONTWRITEBYTECODE='1')
    if a.profiles: os.environ['LFC1B_PROFILES']=str(a.profiles.resolve())
    if a.c5: os.environ['LFC1B_BASE']=str(a.c5.resolve())
    if a.strip: os.environ['LFC1B_STRIP']=str(a.strip.resolve())
    sys.path.insert(0,str(L/'stage1b')); import run; run.boot()
    sys.path.insert(0,str(E)); import torch
    from lfc.stage1b import compile1b as A, ed_compile as C
    from lfc.handbuilt.single import basin_build, general_compiler as gc
    from unittest.mock import patch
    torch.set_num_threads(1);torch.manual_seed(0);out=Path(os.environ['PROBE_OUT']);out.mkdir(exist_ok=True)
    def save(name,data):
        with (out/(name+'.json')).open('x') as f: json.dump(data,f,indent=1,allow_nan=False);f.write('\n')
    if a.action=='inventory':
        import numpy as np
        prof,_=C.profile_source(a.profiles);rules=A.discover(a.modules)
        class End(Exception):pass
        def capture(ctx,**kw):
            base=len(ctx.heads);u0=len(ctx.units); ledger=A.install(ctx,rules,interval=True)
            nff={};names={}; qk={}
            for i,h in enumerate(ctx.heads):
                k=A.digest(h.q)+A.digest(h.k);qk.setdefault(k,[]).append(h.name)
                names[h.name]=dict(index=i,owner=h.owner,over=getattr(h,'over',None),lanes=len(h.v))
            for i,(owner,x,y) in enumerate(ctx.units):
                group=nff.setdefault(owner,dict(assigned=0,writes=0,distinct_inputs=set()));group['assigned']+=1
                if y.any():group['writes']+=1;group['distinct_inputs'].add(A.digest(x))
            for group in nff.values():group['distinct_inputs']=len(group['distinct_inputs'])
            save('inventory',dict(sha256={k:sha(m.__file__) for k,m in rules},core_heads=len(ctx.old.heads),core_logical_heads=base,core_isa_units=ctx.old.units,core_other_units=u0,units=ctx.old.units+len(ctx.units),heads=len(A.phys(ctx)[1]),values=ctx.channels,names=names,ledger=ledger,ff=nff,identical_address=[ns for ns in qk.values() if len(ns)>1]));save('lowered',A._Link(ctx,ledger).lower());raise End
        with A._form_space(4096),patch.object(gc.Assembly,'compile',capture):
            try:basin_build.build(prof,set(C.FLAGS),480)
            except End:return 0
        raise RuntimeError('missing inventory')
    if a.action=='test':
        import unittest
        names=['lfc.stage1b.test_compile1b','lfc.stage1b.test_ed_kernel','test_shared']
        suite=unittest.defaultTestLoader.loadTestsFromNames(names)
        if json.loads(a.options).get('quant2_contract'):
            # The quant/2 owner's opt-in update to the old test, applied to
            # an isolated copy of the test ONLY, not to the API or shared kit.
            import importlib.util, shutil, tempfile, subprocess
            with tempfile.TemporaryDirectory(dir=out) as td:
                root=L.relative_to(Path.cwd())/'stage1b'/'test_stage1b.py'; dest=Path(td)/root;dest.parent.mkdir(parents=True);shutil.copyfile(root,dest)
                import base64
                fix=base64.b64decode(json.loads(a.options)['patch64'],validate=True);expected='8aa5ad9e3dbc0c82b6a21b6568df51f3d612dc9024ba4c2c47cd186817be3540'
                if hashlib.sha256(fix).hexdigest()!=expected:raise ValueError('not the quant owner test patch')
                subprocess.run(['patch','--batch','--fuzz=0','-p1'],input=fix,cwd=td,check=True)
                spec=importlib.util.spec_from_file_location('lfc.stage1b._guarded_tests',dest);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(mod));print('quant/2 test contract',expected)
        else:suite.addTests(unittest.defaultTestLoader.loadTestsFromName('lfc.stage1b.test_stage1b'))
        r=unittest.TextTestRunner(verbosity=2).run(suite);return 0 if r.wasSuccessful() and not r.skipped else 1
    if a.action=='build':
        r=A.build_file(a.rail,a.profiles,out/'universal.safetensors',modules=a.modules,shared=True)
        import tarfile
        body=[L/'stage1b'/k for k in ('compile1b.py','ed_compile.py',*(f'rules/{k}.py' for k in r['modules']))]
        with tarfile.open(out/'recipe-src.tar.gz','x:gz') as ar:
            for f in body:ar.add(f,arcname=f.relative_to(L/'stage1b'),recursive=False)
        print(json.dumps({k:r[k] for k in ('identity','capacity_misses','structural_ov_heads','structural_parallel_gelus','structural_residual_rows','config')}),flush=True)
        if json.loads(a.options).get('witness'):
            a.net=out/'universal.safetensors';a.sha=r['sha256'];a.action='witness';import panels;panels.run(a,out,{});panels.record_witness(a,out,r)
        return 0
    if sha(a.net)!=a.sha or not 0<=a.part<a.parts:raise ValueError('bad artifact or partition')
    if a.action=='join':
        # The named skill releases, not newer concurrent editdist-v3/isa-v4 work.
        from lfc.stage1b import rules as rulepkg
        released=E/'.released/rules';rulepkg.__path__=[str(released),*list(rulepkg.__path__)];A.RULES=released
        for k,want in {'chase':'b73efbece811e2e500f609097f8bd86e6e3382b1a3afa6cf1f6436a61c3e6dbe','editdist':'d376392df77aaaee2e532a374e3542831d4609528a71b621b3d569157e21563a','isa':'683955f9c005e68174b37056b734fc6c73ff49463027d9035d19aca9c6e4ea94'}.items():
            if sha(released/(k+'.py'))!=want:raise ValueError('wrong named release: '+k)
        import join, well_witness
        build=json.loads(a.receipt.read_bytes());opts=json.loads(a.options);d=Path(opts['manifest'])
        from lfc.stage1b import recovery as R
        if sha(d)!=opts['manifest_sha256'] or build['identity']!=R.identity(a.net):raise ValueError('wrong join inputs')
        data=join.joined(a,out,json.loads(d.read_bytes()),build);save('pulse',well_witness.read(a.net,build));save('hist-cut',well_witness.histogram(a.net,build));print('joined',data['sha'],data['any_incomplete'],flush=True)
        # Repeat the assembler and primitive regressions on the closing sources.
        import unittest
        suite=unittest.defaultTestLoader.loadTestsFromNames(['lfc.stage1b.test_compile1b','test_shared'])
        with (out/'final-tests.txt').open('x') as log:
            tested=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
        if not tested.wasSuccessful() or tested.skipped:raise ValueError('final merge regression; do not export')
        landed={k:sha(m.__file__) for k,m in A.discover()};changed={k:v for k,v in landed.items() if v!=build['rule_sha256'].get(k)}
        if changed and opts.get('latest'):
            # This is a new revision, NOT a continuation of the frozen screen.
            # Never transfer the expensive panel's verdict to changed weights.
            import time
            sub=out/'latest';sub.mkdir();fresh=A.build_file(a.rail,a.profiles,sub/'universal.safetensors',shared=True)
            save('late-built',dict(changed=changed,identity=fresh['identity'],cost=fresh['usage']['shared']['after'],before=fresh['usage']['shared']['before'],core=fresh['structural_residual_rows'],width=fresh['config']['width'],qualification='Fresh checked export only; no inherited screen.'))
            import panels,tarfile
            with tarfile.open(sub/'recipe-src.tar.gz','x:gz') as ar:
                for name in ('compile1b.py','ed_compile.py'):ar.add(L/'stage1b'/name,arcname=name,recursive=False)
                for name in fresh['modules']:ar.add(released/(name+'.py'),arcname='rules/'+name+'.py',recursive=False)
            a.net=sub/'universal.safetensors';a.sha=fresh['sha256'];a.action='witness';panels.record_witness(a,sub,fresh);save('hist-late',well_witness.histogram(a.net,fresh))
            if time.time()+90>=opts.get('finish_by',float('inf')):return 0
            panels.run(a,sub,{})
            src=R.load(a.net,'cpu');from lfc import gate;from lfc.stage1b import checkers,corrupt;import numpy as np
            with torch.inference_mode():
                local={}
                for key,b,need,ds in R.cases('stage1',4,'screen',{}):
                    if key.split('/')[0] not in changed or time.time()+80>=opts.get('finish_by',float('inf')):continue
                    w=R.Wire(src,*gate.tensors(b,src.config,'cpu')[:2]);spec=[checkers.compile_row(key.split('/')[0],x,k) for x,k in zip(b['tokens'],b['kind'],strict=True)];stats={}
                    for route in (1,2):
                        draw=corrupt.seed_for(1701,key,'blank');z,ids,codes,_=w.prepare(corrupt.Fault(),need,route,draw,0)
                        for skip in (False,True):stats[f'{route}/{"skip" if skip else "normal"}']=R.collect(w,spec,b['kind'],b['target'],z,ids,codes,need,route,corrupt.seed_for(draw,0),skip)
                    local[key]=dict(need=need,seed=ds,rows=4,stats=stats)
            save('late-registration',dict(changed=changed,identity=fresh['identity'],cost=fresh['usage']['shared']['after'],before=fresh['usage']['shared']['before'],width=fresh['config']['width'],core=fresh['structural_residual_rows'],blank_4=local,qualification='Not the scored merge; only S5/t4 and changed stage1 skill blanks repeated.'))
        return 0
    if sha(G)!='22279dc20858fb5fbf75a9263240d7c587604ba0ca8ee5417d7679789f5115f6':raise ValueError('wrong stock bars')
    import panels
    return panels.run(a,out,json.loads(a.options))

if __name__=='__main__':raise SystemExit(main())
