"""CPU diagnostic on the exported bank. All constructed corruptions start from
blank or that bank's own free draft. The predicates and labels stay outside tick().
"""
from collections import Counter
import json

import numpy as np
import torch

from .. import gate, model as M, vocab as V
from ..stage2 import task_editdist as ED
from . import checkers as C, corrupt as F, recovery as R


def wire(m, words):
    a,b=words[0]; spec=ED.spec(len(a),len(b))
    batch=ED.make_batch('editdist',len(words),rng=np.random.default_rng(42),max_len=spec.length,sizes=[(len(a),len(b))])
    for i,(u,v) in enumerate(words):
        if (len(u),len(v))!=(len(a),len(b)): raise ValueError('mixed geometry')
        batch['tokens'][i,:spec.fixed]=ED.encode(u,v)
    batch['target'],_=ED._labels(batch['tokens'],spec,False)  # judge only
    tok,k,_=gate.tensors(batch,m.config,'cpu')
    return R.Wire(m,tok,k),batch,ED.need(spec)


def prepare(w,need,held):
    return w.prepare(F.Fault('held' if held else 'blank'),need,1,1701,0)[:3]


def trajectory(w,b,z,obs,n,ticks,skip):
    specs=[C.compile_row('editdist',x,k) for x,k in zip(b['tokens'],b['kind'],strict=True)]
    j=R.Judge(specs,b['kind'],b['target'],obs,n+2,ticks)
    rows=[]
    for t,rt in enumerate(w.routes(ticks,1),1):
        z,lp=w.tick(z,rt,skip=skip); ids,codes=R.observe(lp)
        j.add(t,ids.numpy(),codes.numpy())
        if t<=5: rows.append([V.VOCAB[k] for k in codes[0,w.wr[0]]])
    counts,latest,witness=j.result()
    return dict(counts=counts,suffix_from=latest,witness=witness,first_row_draft=rows)


def intervention(m, words, *, held=False, edits=None, paired=True):
    w,b,n=wire(m,words); z,_,obs=prepare(w,n,held)
    original=obs.copy()
    cols=w.wr[0].nonzero().flatten().tolist()
    # Indices start at 0=STATUS. Leave *all* unselected mixtures intact.
    for i,action in (edits or {}).items():
        col=cols[i]; rival=action(obs[:,col]) if callable(action) else np.full(len(z),action,int)
        if (rival==obs[:,col]).any(): raise ValueError('not a substitution')
        z[:,col]=w.model.ends.embed(torch.as_tensor(rival))+w.pos[:,col]; obs[:,col]=rival
    return dict(initial=original[0,cols].tolist(),injected=obs[0,cols].tolist(),
                **{arm:trajectory(w,b,z,obs,n,max(4*n,n+6),skip) for arm,skip in [('normal',False),('skip',True)][:2 if paired else 1]})


def qk(w,col):
    b=w.model.blocks[0]; H=b.heads
    ctx=b.attn_norm(w.x0); cos,sin=w.rope
    q=M.rotate(b.q(ctx[:,col]).reshape(-1,H,16),cos[col],sin[col])
    k=M.rotate(b.kv(ctx)[...,:H*16].reshape(*ctx.shape[:2],H,16),cos,sin)
    return (q[:,None]*k).sum(-1)/4


def address(m):
    # Replicate the two identical local Q/K inputs, including global RoPE.
    gaps=[]; before=[]; samples=[]; partial=[]
    for a,b in [('a'*8,'a'*8+'b'+'a'*7),('a'*16,'b'+'a'*7)]:
        w,_,_=wire(m,[(a,b)]); at=w.k[0].eq(2).nonzero().flatten(); col=int(at[0]); keys=[12,20]
        scores=qk(w,col)[0]; gaps.append(scores[keys[0]]-scores[keys[1]]); before.append(w.x0[0,[col,*keys]])
        target=4+len(a) # first right letter, marked indices
        h=27  # 'fixed 4' is used as first-right ONLY when m=1
        margin=float(scores[target,h]-scores[torch.arange(len(scores))!=target,h].max())
        samples.append(dict(shape=[len(a),len(b)],query=col,fixed_keys=keys,required=target,
                            selected=int(scores[:,h].argmax()),signed_nats=margin))
    # Positive port-specific control: NOT evidence for general grid addressing.
    w,_,_=wire(m,[('ab'*20,'a')]); H=29  # 'column x at p+2'
    for p,col in enumerate((w.k[0]==2).nonzero().flatten()):
        s=qk(w,int(col))[0,:,H]; t=p+3
        partial.append(float(s[t]-s[torch.arange(len(s))!=t].max()))
    return dict(identical_q_and_keys=torch.equal(*before),gap_change=float((gaps[0]-gaps[1]).abs().max()),
                transposed=samples,single_column_actual_port=dict(queries=len(partial),worst_p=int(np.argmin(partial)),min_nats=min(partial)),
                P23_P24_identical=torch.equal(m.ends.pos.weight[2*257+23],m.ends.pos.weight[2*257+24]))


def blind(w,a,b):
    # Diagnostic ONLY. Jacobi update reads the OLD grid and guards missing
    # parents. Preserve a locally supported incumbent, including a tied edge.
    m,n=len(a),len(b); floor=C.compile_row('editdist',[*ED.encode(a,b),*([V.MASK]*(m*n+2))],
                                            np.repeat([1,2,3],[m+n+4,m*n,2]))
    v=floor.check(w); out=list(w)
    for j in range(m*n):
        if v.local[j]: continue
        rule=floor.rules[j]; args=[w[p] for p in rule.parents]
        out[j]=next((t for t in V.Z60 if rule.accepts(t,*args)),w[j])
    return dict(before=[V.VOCAB[t] for t in w],after=[V.VOCAB[t] for t in out],
                raw_interior=[v.local[:m*n].count(False),floor.check(out).local[:m*n].count(False)],
                lost=[i for i,(t,u,ok) in enumerate(zip(w,out,floor.supported(w),strict=True)) if ok and t!=u])


@torch.inference_mode()
def probe(path,out):
    m=R.load(path,'cpu'); report={'id':R.identity(path),'address':address(m),'tests':{}}
    tests=report['tests']; words=[(a,b) for a in 'abcdefghij' for b in 'abcdefghij']
    tests['all_root_letters']=intervention(m,words)
    for l in (False,True):
        cases=[('a',s) if not l else (s,'a') for s in ('aa','ab','ba','bb')]; key='2x1' if l else '1x2'
        tests[key]=intervention(m,cases)
    fixture=[('a','aa')]; edits={2:V.THOUGHT[151],3:V.S5[-1]}
    # Never write an attaining witness or gold digit at the splice. These are
    # two different OUT-OF-RANGE distances. Grounded predecessor is the
    # bank's own. Select a wrong predecessor by swapping its own root value.
    tests['bad_children']=intervention(m,fixture,held=True,edits=edits)
    tests['bad_parent_and_children']=intervention(m,fixture,held=True,edits={1:lambda x:np.where(x==V.Z60[0],V.Z60[1],V.Z60[0]),**edits})
    tests['diagonal_well']=intervention(m,fixture,held=True,edits={2:V.THOUGHT[152],3:V.S5[-1]})
    tests['wrong_digit_from_corner']=intervention(m,fixture,held=True,edits={2:V.Z60[2],3:V.S5[-1]})
    # Send ALL THREE w preferences at distance 50, matched and mismatched
    # strings, both orientations. No success-conditioned choice of a shock
    # and no oracle selecting which edge is allowed. Check by the unchanged
    # predicates after the fact. Include non-attaining directions.
    prefs={}
    for short,long in [('a',s) for s in ('aa','ab','ba','bb')]:
        for words in ((short,long),(long,short)):
            entries=[]
            for k in range(3):
                v=intervention(m,[words],held=True,edits={2:V.THOUGHT[150+k],3:V.S5[-1]})
                entries.append(dict(sent=V.VOCAB[V.THOUGHT[150+k]],settled=v['normal']['first_row_draft'][-1][2],
                                    strict=v['normal']['counts']['pass_rows'],skip=v['skip']['counts']['pass_rows']))
            prefs['/'.join(words)]=entries
    report['blind_parent_preferences']=prefs
    # The leaf in this held draft is genuinely threatened by the corrupt
    # parent: unlike a/aa, the final letters mismatch. The naive min jumps
    # from 1 to 2. Inputs at the splice are ONLY the original self-draft
    # plus a different legal root.
    tests['lucky_island']=intervention(m,[('a','ab')],held=True,edits={1:V.Z60[1]})
    # The specified rank-ramp adversarial fixture, NOT an R start or a
    # golden suffix. Give the same p->Manhattan ramp on ALL inputs of this
    # shape. No label and no first digit is injected. This implementation
    # lacks a joint repair on a square: it waits instead of advancing rank.
    tests['rank_ramp_aa_bb']=intervention(m,[('aa','bb')],edits={1+p:V.Z60[p//2+p%2] for p in range(4)})
    for a,b in [('',''),('','a'*40),('a'*40,''),('a','aaa'),('aa','bb'),('aaaa','aaaa')]:
        tests[f'{len(a)}x{len(b)}']=intervention(m,[(a,b)])
    for a,b,vals,d in [('aa','bb',[0,1,1,2],2),('a','ab',[1,1],1)]:
        report[f'blind_{a}_{b}']=blind([*(V.Z60[i] for i in vals),V.DIGITS[d],V.EMPTY],a,b)
    # Exhaust both orientations of the tiny strip, no gold state; chunk
    # independent rows only, NOT clocks. Collect actual normal/skip counts.
    census={}
    for transpose in (False,True):
        rows=[(a,b+c) if not transpose else (b+c,a) for a in 'abcdefghij' for b in 'abcdefghij' for c in 'abcdefghij']
        both={arm:Counter() for arm in ('normal','skip')}
        for start in range(0,len(rows),32):
            v=intervention(m,rows[start:start+32])
            for arm,counts in both.items(): counts.update(v[arm]['counts'])
        census['2x1' if transpose else '1x2']=both
    report['blank_strip_census']=census
    (out/'probe.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
