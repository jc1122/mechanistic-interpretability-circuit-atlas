"""Fail-closed, CPU-side receipt join. No interpolation over missing rows/seeds/jobs.
Table counts are always of full matched trajectories. Sharded G1 uses the stock
verdict (including feasibility hop cuts, ISA opcode coverage and recast groups).
"""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from lfc import gate,isa,isa_eval,skills,tasks
from lfc.compact_done_gate import expected_keys
from lfc.stage1b import corrupt, recovery as R, quant as Q
from worker import G,sha


def lines(path):
    with path.open('rb') as f:
        for b in f:
            if not b.endswith(b'\n'): break # interrupted last flush never enters a denominator
            yield json.loads(b)

def tsv(path,columns,rows):
    with path.open('x') as out:
        w=csv.writer(out,delimiter='\t',lineterminator='\n'); w.writerow(columns.split());w.writerows(rows)

def js(out,name,r):
    with (out/name).open('x') as f:json.dump(r,f,indent=1,allow_nan=False);f.write('\n')

def inventory(build,out):
    link=build['usage']['shared'];tables=[];prims={};total={}
    for mark in ('before','after'):
        census=link['inventory_'+mark];total[mark]=Counter();prims[mark]=defaultdict(Counter)
        for owner,p in census.items():
            for k,rec in p.items():
                k0='other ISA/role FF' if k.startswith('legacy ') else k
                prims[mark][k0].update(rec);total[mark].update(rec);tables.append([mark,owner,k,rec.get('heads',0),rec.get('V',0),rec.get('FF',0)])
        if total[mark]['heads']!=link[mark]['heads'] or total[mark]['FF']!=link[mark]['gelus']:raise ValueError('bad physical census')
    tsv(out/'inventory.tsv','layout module operand_or_inherited_operation heads V FF',tables)
    tsv(out/'primitive.tsv','type heads_before heads_after head_dims_before head_dims_after V_before V_after FF_before FF_after',[[k,*[prims[m][k]['heads'] for m in ('before','after')],*[16*prims[m][k]['heads'] for m in ('before','after')],*[prims[m][k][f] for f in ('V','FF') for m in ('before','after')]] for k in sorted(set(prims['before'])|set(prims['after']))]);return total

def blank(rows,finished,out,model_sha):
    cfg=isa.Config(length=16,registers=6,min_steps=1,max_steps=16);expect=expected_keys(cfg); curves={};marks=gate.ReadClock(4,4,True);tab=[];details={}
    for (name,lo,hi,route),z in rows.items():
        if name not in expect or z['n']!=hi-lo or z['span']!=[lo,hi] or z['route_seed']!=route or route not in (1,2) or not (0<=lo<hi<=256):raise ValueError('bad G1 row span')
        q=z['queries'];need=tasks.pass_need(name.split('/')[0],name.split('/',2)[-1]) if not name.startswith(('isa/','recast/')) else 4*(int(name.split('/s')[-1]) if name.startswith('isa/') else isa_eval.RECAST[name.split('/')[1]][0]);
        if z['reads']!=list(marks.reads(need)) or q!=(len(isa_eval.RECAST[name.split('/')[1]][1]) if name.startswith('recast/') else 1):raise ValueError('changed G1 clock/arity')
        r=curves.setdefault((name,route),dict(n=np.zeros(256,bool),batch_key=z['batch_key'],reads=z['reads'],hits=Counter(),ops={},hop={}))
        if r['batch_key']!=z['batch_key'] or r['n'][lo:hi].any():raise ValueError('different examples or overlapping G1 partition')
        r['n'][lo:hi]=True
        for m in ('normal','skip'):
            for j,h in zip(('first','room','hold'),[z[m+'_first'],*z[m]],strict=True):
                if not 0<=h<=hi-lo:raise ValueError('bad endpoint count')
                r['hits'][m+'_'+j]+=h
            for hop,curve in z.get(m+'_hops',{}).items():
                nr=curve['n'];hit=np.array(curve['hits']);passneed=marks.reads(tasks.PASS_NEED['chase'](int(hop)))
                if len(hit)!=passneed[-1]:raise ValueError('wrong per-question clock')
                r['hop'].setdefault((m,hop),Counter()).update(n=nr,room=int(hit[passneed[0]-1]),hold=int(hit[-1]),first=int(hit[0]))
        for t in ('op','op_room'):
            for op,cnt in z.get(t,{}).items():r['ops'].setdefault((t,op),Counter()).update(n=cnt['n'],errors=cnt['errors'])
    all_sum={}
    for seed in (1,2):
        got={n:r for (n,s),r in curves.items() if s==seed}; full={k for k,r in got.items() if r['n'].all()}; anywrong=0;paired=0;floor=Counter();seen=Counter()
        for k,r in sorted(got.items()):
            h=r['hits'];n=int(r['n'].sum());fault=min(h['normal_room'],h['normal_hold'])<n;anywrong+=int(fault)
            both=k in full and not fault and max(h['skip_room'],h['skip_hold'])<.995*256;paired+=int(both);floor[k.split('/')[0]]+=int(both);seen[k.split('/')[0]]+=int(k in full)
            tab.append([seed,k,n,'full' if n==256 else 'partial',*r['reads'],*[h[m+'_'+j] for m in ('normal','skip') for j in ('first','room','hold')],r['batch_key']])
        verdict=checks=None;scores={};hoprows={};opc={}; bygroup={}
        def curve(first,room,hold,n):return dict(n=n,exact=hold/n,gain_pp=100*(hold-first)/n,room=dict(exact=room/n,gain_pp=100*(room-first)/n))
        for k,r in got.items():
            if k not in full:continue
            h=r['hits']; task=k.split('/')[0];row=curve(*[h['normal_'+j] for j in ('first','room','hold')],256)
            if task=='isa':
                _,v,sp,b=k.split('/');prt=scores.setdefault('isa',{})
                if v=='v2':prt=prt.setdefault('v2',{})
                prt.setdefault(sp,{}).setdefault('by_steps',{})[b[1:]]=row
                for (t,op),z in r['ops'].items():prt[sp].setdefault('by_instruction' if t=='op' else 'by_instruction_room',{}).setdefault(op,Counter()).update(z)
            elif task=='recast':scores.setdefault('isa',{}).setdefault('recast',{})[k.split('/')[1]]=row
            else:
                _,sp,b=k.split('/',2)
                if sp=='val' or task in tasks.LANG_TASKS:scores.setdefault(task,{}).setdefault('by_bin',{})[sp+'/'+b if task in tasks.LANG_TASKS else b]=row
                if task=='chase':
                    for (mode,hop),h in r['hop'].items():hoprows.setdefault((mode,sp,hop),Counter()).update(h)
        for (m,sp,hop),h in hoprows.items():
            if m=='normal' and sp=='val':scores.setdefault('chase',{}).setdefault('by_hop',{})[hop]=curve(h['first'],h['room'],h['hold'],h['n'])
        if set(full)==expect and finished:
            stock=gate.g1_verdict(scores,json.loads(G.read_bytes()),clock=marks.fields());verdict=stock['status'];checks=stock['checks']
        else:verdict='INCOMPLETE'
        d=all_sum[str(seed)]=dict(complete_bins=len(full),observed_bins=len(got),full_exact_paired=paired,bins_with_misses=anywrong,
             scored_rows=sum(int(r['n'].sum()) for r in got.values()),expected_rows=len(expect)*256,stock=verdict,
             full_bins_by_family=dict(seen),full_paired_exact_by_family=dict(floor),missing=sorted(expect-full),per_hop={'/'.join(k):v for k,v in hoprows.items()},checks=checks)
    tsv(out/'blank.tsv','seed bin n coverage tick_room tick_hold normal1 normal_room normal_hold skip1 skip_room skip_hold generator_key',tab)
    paired=set(k for k in expect if all((k,s) in curves and curves[k,s]['n'].all() for s in (1,2)))
    missing=[]
    for key in sorted(expect):
        width=32 if key.startswith('isa/') and '/ood/' in key else 64 if key.startswith(('isa/','recast/')) else 256
        for lo in range(0,256,width):
            for seed in (1,2):
                if (b:=curves.get((key,seed))) is None or not b['n'][lo:lo+width].all():missing.append([key,lo,lo+width,seed])
    js(out,'missing-g1.json',dict(sha=model_sha,bars=sha(G),rows_per_bin=256,batch=32,missing_ranges=missing,rule='Regenerate each FULL stock batch before slicing the listed range. Preserve the seed offset and both normal/bypass arms. Never use a partial row range as a passed bin.'))
    all_sum['both_routes']=dict(full_bins=len(paired),observed_bins=sum(all((k,s) in curves for s in (1,2)) for k in expect),paired_exact_bins=sum(all(min(curves[k,s]['hits']['normal_'+t] for t in ('room','hold'))==256 and max(curves[k,s]['hits']['skip_'+t] for t in ('room','hold'))<.995*256 for s in (1,2)) for k in paired),stock_qualified=finished and paired==expect and all(all_sum[str(s)]['stock']=='PASS' for s in (1,2)))
    return all_sum

def recovery(cells,wells,out):
    data=[];trial_keys=set();summary={};all_cells={};expected=set(R.OLD); na=0
    for (panel,k,cond,f),r in cells.items():
        if panel!='stage1' or k not in expected or f!=1 or cond not in corrupt.PANEL:raise ValueError('unexpected recovery cell')
        if 'not_applicable' in r:
            if cond!='scratch1' or k.startswith(('isa/','chase/')):raise ValueError('wrong N/A')
            data.append([k,cond,'N/A']);na+=1;continue
        checks={f'{cond}/{d}/{s}' for d in R.DRAWS for s in R.ROUTES};n=4
        if set(r['trials'])!=checks or r['rows']!=n or r['deadline']!=r['need']+2 or r['hold']!=max(4*r['need'],r['need']+6):raise ValueError('missing clocks/trials')
        br=summary.setdefault(k,Counter());b=all_cells.setdefault(cond,Counter())
        for tag,z in r['trials'].items():
            c=z['normal']['counts'];skip=z['skip']['counts'];assert c['n']==skip['n']==n
            trial=(k,tag);assert trial not in trial_keys;trial_keys.add(trial)
            ticks=r['hold']; p=z['prefix'];ss=z['normal']['worst_suffix_from'];ss='-' if ss is None else ss
            data.append([k,cond,tag,n,r['batch_key'],p,r['deadline'],ticks,int(z['ok']),ss,*[c.get(j,0) for j in ('pass_rows','answer_suffix','floor_suffix','ready_suffix','false_done','no_done','bad_status','changed_supported','local_rise','ground_rise','changed_good')],skip['pass_rows'],skip['answer_suffix']]);counters=dict(cells=1,complete=int(z['ok']),strict_rows=c['pass_rows'],rows=n,false_done=c['false_done'])
            br.update(counters);b.update(counters)
    tsv(out/'recovery.tsv','bin fault trial n key prefix deadline hold all_ok suffix strict answer floor ready false_done no_done bad_status lost_supported local_rise ground_rise lost_good skip_strict skip_answer',data)
    wt=[];ws={}
    for (p,k,c,f),r in wells.items():
        if k!='reverse/val/n9' or c not in R.WELLS or f not in (.1,.3,1.):raise ValueError('unexpected wells cell')
        if set(r['trials'])!={f'{c}/{d}/{s}' for d in R.DRAWS for s in R.ROUTES}:raise ValueError('missing W controls')
        sub=ws[f'{c}/{f:g}']=dict(ok=0,trials=0,peak=None,valid=None,stay=None)
        for tag,z in r['trials'].items():
            sub['ok']+=int(z['ok']);sub['trials']+=1
            if c=='gain':
                peak=max(z['peaks'].values(),default=None);sub['valid']=(sub['valid'] or 0)+z['valid_starts'];sub['stay']=(sub['stay'] or 0)+z['stayed_in_well'];
                if peak is not None:sub['peak']=max(sub['peak'] or 0.,peak)
                wt.append([k,tag,f,int(z['ok']),z['valid_starts'],z['stayed_in_well'],peak,z['peaks']]);continue
            wt.append([k,tag,f,int(z['ok']),z['normal']['counts']['pass_rows'],z['skip']['counts']['pass_rows']])
    tsv(out/'wells.tsv','bin trial factor ok strict_or_valid skip_strict_or_stayed gain peaks',wt)
    return dict(observed_manifest=len(cells),manifest=180,not_applicable=na,trial_cells=len(trial_keys),expected_trial_cells=1002,passed=sum(v['complete'] for v in summary.values()),by_condition=all_cells,by_bin=summary),ws

def joined(a,out,p,build):
    gs={};rc={};wc={};qb={};qc={};sig={};ended={};tab=[];anypart=False;refs=defaultdict(set);source=defaultdict(set)
    for label,job in p.items():
        rid=job['rid'];ix={}
        for path in job['paths']:
            src=Path(path);dst=Path(job.get('staged',{}).get(path,path))
            if src.parts[:3]!=('probes',rid,'out'):raise ValueError('unscoped path')
            if dst!=src and (dst.parts[-3:]!=('.readset',rid,src.name+'.json') or sha(dst)!=job['digests'][path]):raise ValueError('corrupt journal alias')
            ix[src.name]=dst
        rec=json.loads(ix['receipt.json'].read_bytes()) if 'receipt.json' in ix else {};m=rec.get('action');comp='complete.json' in ix and job['rc'] in (0,2)
        if rec:
            if rec['identity']!=build['identity'] or rec['g1bars']!=sha(G):raise ValueError('different model or bars')
            source[m].add(tuple(sorted(rec['src'].items())))
        if m in ('g1','recovery','wells'):
            dest=gs if m=='g1' else wc if m=='wells' else rc
            want={(k,lo,hi,s) for k,lo,hi in rec['manifest'] for s in (1,2)} if m=='g1' else {tuple(key) for key in rec['manifest']};got=set()
            for row in lines(ix['cells.jsonl']) if 'cells.jsonl' in ix else []:
                key=tuple(row['key'])
                if key not in want or key in dest:raise ValueError('extra/duplicate cell '+str(key))
                dest[key]=row['row'];got.add(key)
            if comp and got!=want:raise ValueError('early completion receipt')
        elif m=='quant' and 'quant.trials.jsonl' in ix:
            it=lines(ix['quant.trials.jsonl']);hdr=next(it);assert hdr['checkpoint_sha256']==a.sha
            jobs=list(Q.jobs());part=hdr['part'];idx=rec['part'];ns=rec['parts']
            selected=jobs if part=='all' else [jobs[0],*[x for x in jobs[1:] if x[0]==part or (part=='act8' and x[0]=='fp32' and x[3])][idx::ns]]
            want={f'{q}/{v}/{s}'+('/act8' if act else '') for q,v,s,act in selected}
            sigma=hdr['signature'];scope=sigma['panel']+'/'+str(sigma['bin']);key=None;got=set()
            for z in it:
                nm=z.pop('grid');assert nm not in got;got.add(nm);ref={k:z.get(k) for k in ['old','bad','status','status_bad','floor_bad','answer_bad','min_readout_margin','min_margin','retained','exact','gaussian']}
                if key is None:
                    if nm!='fp32/nearest/1701':raise ValueError('quant projection without measured FP32 reference')
                    # Even nominally identical PyTorch capability strings can
                    # hide different BLAS kernels. Never combine unlike refs.
                    stamped=sigma|{'fp32_reference':hashlib.sha256(json.dumps(z,sort_keys=True).encode()).hexdigest()}
                    key=hashlib.sha256(json.dumps(stamped,sort_keys=True).encode()).hexdigest();sig[key]=stamped
                if (scope,key,nm) in qc and qc[scope,key,nm]!=ref:raise ValueError('changed matched projection')
                qc[scope,key,nm]=ref
                qkey=(scope,nm);qb.setdefault(qkey,[]).append(key)
            if got-want:raise ValueError('extra quant grid on partition')
            if 'quant.json' in ix:
                raw=json.loads(ix['quant.json'].read_bytes());assert set(raw['results'])==got==want
                comp=job['rc']==0
        else:got=want=set()
        if not comp:anypart=True
        ended[label]=comp;tab.append([label,rid,job['job'],job['rc'],m,len(got),len(want) or None,comp,';'.join(str(v) for v in ix.values())])
    if any(len(s)>1 for s in source.values()):raise ValueError('changed judge within panel')
    tsv(out/'jobs.tsv','shard rid cluster rc suite landed planned completed paths',tab)
    official={'/'.join((q,v,str(s)))+('/act8' if act else '') for q,v,s,act in Q.jobs()};qsummary={}
    qt=[]
    for (scope,key,nm),r in sorted(qc.items()):
        if nm not in official:raise ValueError('changed grid')
        qt.append([scope,key[:10],nm,*[r[f] for f in ('old','bad','status','status_bad','floor_bad','answer_bad','min_readout_margin','min_margin','retained','exact')]])
        p=qsummary.setdefault(scope,dict(union=set(),backends={},nearest={},worst={},radii={}))
        p['union'].add(nm);p['backends'][key]=p['backends'].get(key,0)+1
        if '/nearest/' in nm and not nm.endswith('/act8'):p['nearest'].setdefault(nm,[]).append(r|{'signature':key})
        family=nm.split('/')[0];z=p['worst'].setdefault(family,dict(bad=0,status_bad=0,min_margin=None,exact=0,reads=0));z['reads']+=1;z['exact']+=int(r['exact']);z['bad']=max(z['bad'],r['bad']);z['status_bad']=max(z['status_bad'],r['status_bad']);z['min_margin']=r['min_margin'] if z['min_margin'] is None else min(z['min_margin'],r['min_margin'])
        p['radii'][key]=r['gaussian']
    for z in qsummary.values():z['union_count']=len(z['union']);z['missing']=sorted(official-z.pop('union'))
    tsv(out/'quant.tsv','scope signature grid old_or_null bad status status_bad floor_bad answer_bad readout_margin min_margin retained exact',qt)
    inv=inventory(build,out);r,w=recovery(rc,wc,out)
    r['complete']=all(ended.get('R'+str(i),False) for i in range(9)) and r['observed_manifest']==180 and r['trial_cells']==1002
    r['qualified']=r['complete'] and r['passed']==1002
    data=dict(sha=a.sha,bins=blank(gs,all(ended.get('G'+str(i),False) for i in range(10)),out,a.sha),recovery=r,wells=w,quant=qsummary,signatures=sig,job_complete=ended,inventory=inv,any_incomplete=anypart)
    js(out,'decision.json',data);return data
