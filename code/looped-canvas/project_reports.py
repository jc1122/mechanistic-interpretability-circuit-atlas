"""Extract the article from upstream out files, never training logs or guessed numbers.

Input --packet is a frozen mapping SLOT -> {file, date_utc, sha256, text}; the
names are listed in evidence/observations.json under sources. --model is the
checked manifest, --deck its light deck. Write into a fresh atlas-shaped --out.
Readers with only the published excerpts can instead use render.py --check.
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import atomic, enc, render, sha


def table(src, prefix, required=None):
    ls = src.splitlines(); starts = [i for i,l in enumerate(ls) if l.strip().startswith(prefix)]
    if len(starts) != 1: raise ValueError(f'expected one table {prefix!r}, found {len(starts)}')
    i = j = starts[0]
    while j < len(ls) and ls[j].strip().startswith('|'): j += 1
    block = [x.strip() for x in ls[i:j]]
    cols = len(block[0].split('|'))
    if (len(block)<3 or not re.fullmatch(r'[- :|]+',block[1]) or any(len(l.split('|'))!=cols for l in block) or
        required is not None and len(block)-2!=required):
        raise ValueError('incomplete table: ' + prefix)
    return i+1, j, '\n'.join(block)


def field_map(doc, view):
    result = {}; errors = []
    for key,(slot,pattern,fmt) in view['texts'].items():
        src = doc[slot]['text']; matches = list(re.finditer(pattern,src,re.M))
        if len({m[0] for m in matches}) != 1:
            errors.append(f'missing or ambiguous {slot}:{key}'); continue
        m = matches[0]; i = 1+src.count('\n',0,m.start()); j = i+m[0].count('\n')
        text = m.expand(fmt); witness = m[0]
        result[key] = dict(source=slot,lines=[i,j],excerpt=witness,value=text)
    for key,(slot,prefix,*rows) in view['tables'].items():
        try:
            i,j,text = table(doc[slot]['text'],prefix,*rows)
        except ValueError as e:
            errors.append(f'{slot}:{key}: {e}'); continue
        result[key] = dict(source=slot,lines=[i,j],value=text)
    if errors: raise ValueError('; '.join(errors))
    return result


def guard_table(gates, join, deck):
    """Independent checks of the materialised report against the numerical join.
    R and W count row trials; Q counts *frame* settings, including the reference.
    Never treat an absent condition as zero errors.
    """
    alias = {'add':'add_table', 's5':'s5_table','z60':'z60_table','ed':'editdist'}
    frame = {'reverse':'copy','add_table':'tables','s5_table':'tables','z60_table':'tables','sort':'countsort','count':'countsort'}
    seen=set()
    for row in gates.splitlines()[2:]:
        name, _, r, w, q, b = [v.strip().replace('**','').replace(',','') for v in row.strip('|').split('|')]
        skill = alias.get(name.lower(),name.lower()); qr=join['Q'][frame.get(skill,skill)]; rr=join['R'][skill]
        wr = [join['W']['per_skill'][skill][k] for k in ('state','weight','uniform','other')]
        fd = rr['false_rows'] + sum(x['false_rows'] for x in wr) + sum(x[-1] for x in qr['bad'])
        if (skill in seen or r != f"{rr['strict']}/{rr['n']}" or w != f"{sum(x['strict'] for x in wr)}/{sum(x['n'] for x in wr)}" or
            q != f"{qr['exact']+int(qr['ref_exact'])}/{qr['grids']+1}" or int(b) != fd):
            raise ValueError(f'gate table differs from selected join: {skill}')
        seen.add(skill)
    if seen != set(deck['bins']): raise ValueError('not all skills in the selected gate table')


def prepress(packet, model, deck, out):
    doc = json.loads(packet.read_bytes()); raw = lambda k: doc[k]['text'].encode(); get = lambda k: json.loads(raw(k))
    if any(sha(d['text'].encode()) != d['sha256'] for d in doc.values()): raise ValueError('torn source snapshot')
    m = json.loads(model.read_bytes()); ident = m['identity']; builds = get('build'); join = get('join'); views = get('views')
    if (views['format'] != 'out-excerpts/1' or ident['file_sha256'] not in doc['merge']['text'] or
        builds['identity'] != ident or join['sha'] != ident['file_sha256'] or builds['config'] != m['config'] or
        join['payload'] != ident['payload_sha256'] or not builds['roundtrip']):
        raise ValueError('stale or unsigned merge report / build / join')
    if sha(deck.read_bytes()) != m['deck_sha256']: raise ValueError('stale deck')
    deck = json.loads(deck.read_bytes()); rt,sm = get('roundtrip'),get('smoke')
    if (sm['manifest_sha256'] != sha(model.read_bytes()) or rt['manifest_sha256'] != sm['manifest_sha256'] or
        rt['original'] != ident or sm['file_sha256'] != ident['file_sha256'] or not (rt['ok'] and sm['ok']) or
        {row['skill'] for row in sm['rows']} != set(deck['bins']) or len(sm['rows']) != len(deck['bins'])):
        raise ValueError('missing or stale export/smoke check')
    for row in sm['rows']:
        if (row['bin'] != deck['bins'][row['skill']] or [x['route_seed'] for x in row['paired']] != deck['route_seeds'] or
            row['read_ticks'] != [2*row['need'],4*row['need']] or not all(
                x['exact']==[True,True] and x['skip_exact']==[False,False] for x in row['paired'])):
            raise ValueError('incomplete or failed paired smoke: '+row['skill'])
    lock = get('certification')
    if (ident != lock['identity'] or {k:v['sha256'] for k,v in m['companions'].items()} != lock.get('companions',{}) or
        any(doc[k]['sha256'] != h for k,h in lock['reports'].items())):
        raise ValueError('mixed report set for this export')
    fields = field_map(doc, views); guard_table(fields['gates']['value'], join, deck)
    # Ensure panel detail belongs to the same primary table (including ISA
    # reference, false DONE and counts, while retaining the extra margin fields).
    pd = fields['margin_detail']['value'].splitlines()[2:]; gates=fields['gates']['value'].splitlines()[2:]
    aliases={'ADD':'add_table','S5':'s5_table','Z60':'z60_table','ED':'editdist'}
    for a,b in zip(gates,pd,strict=True):
        A,B=([x.strip().replace('**','').replace(',','') for x in r.strip('|').split('|')] for r in (a,b))
        if (aliases.get(A[0],A[0].lower())!=B[0] or A[-1]!=B[-1] or A[-2] not in B[-2] or
            A[2] not in B[3] or A[3] not in B[4]): raise ValueError('stale panel detail')
    floors=set(get('g1_bars')['parsing'].values())
    if len(floors)!=1: raise ValueError('heterogeneous parsing floors: report by task instead')
    gj=get('g1_bins'); fl=get('flops_bins');
    if len(gj)!=join['g1']['seeds_complete'] or len(fl)!=sum(x['bins'] for x in join['flops'].values()):
        raise ValueError('incomplete G1/FLOP detail')
    for x in fl.values():
        if x['per_answer']['dense'] != [x['per_pass']['dense']*k*x['need'] for k in (1,2,4)]: raise ValueError('inconsistent FLOP total')
    lj=get('ladder_join'); widths=[]
    for k,v in lj['rungs'].items():
        if 'D' not in v and 'identity' not in v and 'e1' not in v:
            continue  # panel-only control, not a width build; retained in the report table
        e=v['e1']; widths.append(dict(name=k,D=v['D'],params=v['params']['params'],equal=e['equal_writable'],ticks=e['ticks'],exact=e['exact'],rows=e['rows']))
    widths.sort(key=lambda x:(-x['D'],x['name']))
    if (rt['parameters'] != join['description_length']['params'] or
        any(rr['missing'] for rr in join['coverage'].values())):
        raise ValueError('incomplete panel or size mismatch')
    # A model edition is in the pinned architecture; prefer the layout/version
    # the merged out actually names. Full config and runtime digest disambiguate it.
    edition = views.get('edition') or m['config']['switch_chart'].split(':')[0]
    if not edition or edition not in doc['merge']['text']:
        raise ValueError('edition is not named in the selected out file')
    home=out/'code/looped-canvas'; ev=home/'evidence'; ev.mkdir(parents=True,exist_ok=True)
    obs=dict(identity=ident, edition=edition,route_seeds=deck['route_seeds'], g1_parsing_floor=floors.pop(),
        architecture_note=doc['architecture_note']['text'].strip(), archive_note=doc['archive_note']['text'].strip(),
        widths=widths,fields=fields,sources={k:{i:v[i] for i in ('file','sha256','date_utc')} for k,v in doc.items()})
    # These are numeric measurements / source extracts, not the operational out files.
    parts = dict(views=('evidence/views.json',raw('views')), observations=('evidence/observations.json', enc(obs)),model=('manifest.json',model.read_bytes()),
        smoke=('evidence/smoke.json',raw('smoke')),roundtrip=('evidence/roundtrip.json',raw('roundtrip')),
        g1_bins=('evidence/g1-bins.json',raw('g1_bins')),flops_bins=('evidence/flops-bins.json',raw('flops_bins')),
        article=('entry.md.in',raw('article_template')),annex=('studies.md.in',raw('annex_template')))
    for f,b in parts.values(): atomic(home/f,b)
    generators = {f.name:sha(f.read_bytes()) for f in (Path(__file__),Path(render.__code__.co_filename))}
    atomic(home/'paper.json',enc(dict(format='atlas-paper/1', paths={k:f for k,(f,b) in parts.items()},
        sha256={k:sha(b) for k,(f,b) in parts.items()},generators=generators)))
    for f,text in render(home).items(): atomic(f,text)
    for f,text in render(home).items():
        if f.read_bytes()!=text: raise ValueError('non-reproducible Markdown')
    print('Rendered',edition, 'with',len(fields),'named extracts;',len(widths),'non-reference layouts;',len(sm['rows']),'smoke rows.',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('packet','model','deck'): p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--out',required=True,type=Path); a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    prepress(a.packet,a.model,a.deck,a.out.resolve())
