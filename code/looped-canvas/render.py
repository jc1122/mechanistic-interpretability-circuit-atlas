"""Render the atlas article and its annex from pinned observations. No model or network.

--check compares the two files already in the tree. Without it, writes only
those two Markdown files, by atomic replace. No missing-slot fallbacks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from string import Template

HOME = Path(__file__).resolve().parent


def enc(s):
    return (json.dumps(s, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(f, data):
    f.parent.mkdir(parents=True, exist_ok=True)
    t = f.with_name(f.name + '.new'); t.write_bytes(data); t.replace(f)


def render(home=HOME):
    slots = json.loads((home/'paper.json').read_text())
    if slots['format'] != 'atlas-paper/1':
        raise ValueError('unknown publication layout')
    def data(k):
        f = (home/slots['paths'][k]).resolve()
        if not f.is_relative_to(home.resolve()): raise ValueError('slot escapes package: ' + k)
        b = f.read_bytes()
        if sha(b) != slots['sha256'][k]: raise ValueError('changed paper input: ' + k)
        return b
    # Check even the two detailed tables linked, rather than inlined, in the article.
    raw = {k:data(k) for k in slots['paths']}
    m, obs, rt, sm = [json.loads(raw[k]) for k in ('model','observations','roundtrip','smoke')]
    h = sha(raw['model'])
    if (obs['identity'] != m['identity'] or rt['original'] != m['identity'] or
        any(x['manifest_sha256'] != h or not x['ok'] for x in (rt, sm)) or
        sm['deck_sha256'] != m['deck_sha256'] or sm['file_sha256'] != m['identity']['file_sha256'] or
        not all(rt[k] for k in ('architecture_equal','metadata_equal','bitwise'))):
        raise ValueError('readouts do not belong to this model, code and deck')
    cfg = m['config']; row = rt['excerpt']; d = {k:v['value'] for k,v in obs['fields'].items()}
    # The source join can carry a dense width that is equal across different charts.
    # Use the *complete identity*, including the semantic header, for all joins.
    # Re-extract the numerical prose from the frozen source spans on *every*
    # render. A stale caption or a changed capture is not silently accepted.
    view = json.loads(raw['views'])
    for key, (slot, pattern, fmt) in view['texts'].items():
        item = obs['fields'][key]; match = re.fullmatch(pattern, item['excerpt'], re.M)
        if slot != item['source'] or match is None or match.expand(fmt) != item['value']:
            raise ValueError('source excerpt differs from rendered field: ' + key)
        d[key] = match.expand(fmt)
    d.update({k:cfg[k] for k in ('width','heads','depth','pos_max_index','vocab_size','bank_size')})
    d.update(edition=obs['edition'], seeds=' and '.join(map(str,obs['route_seeds'])),
        archive_note=obs['archive_note'], architecture_note=obs['architecture_note'],
        merge_date=obs['sources']['merge']['date_utc'], weight_sha=m['identity']['file_sha256'],
        tensors=rt['tensors'], buffers=rt['persistent_buffers'], smoke_n=len(sm['rows']),
        excerpt_name=row['name'], excerpt_shape=row['shape'], excerpt_values=row['first_values'],
        g1_floor=obs['g1_parsing_floor'], **rt['versions'])
    t = ['| Rung | D | Stored parameters | E1 ticks | E1 rows |', '|---|---:|---:|---:|---:|']
    for r in obs['widths']:
        t.append('| {name} | {D} | {params} | {equal}/{ticks} | {exact}/{rows} |'.format(**r))
    d['full_ladder'] = '\n'.join(t)
    return {f:Template(raw[k].decode()).substitute(d).encode() for k,f in (
        ('article', home.parent.parent/'entries/looped-canvas.md'), ('annex',home/'STUDIES.md'))}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--check', action='store_true'); a = p.parse_args()
    for f, text in render().items():
        if a.check:
            if f.read_bytes() != text: raise SystemExit(f'out of date: {f.name}')
            print('OK', f.name, sha(text))
        else:
            atomic(f,text)
