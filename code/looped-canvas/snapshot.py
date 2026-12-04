"""Freeze small *text* inputs before submission. No tensor, data deck or directory walks.
The internal MD reports contain operational material; ship the snapshot only to a
regular CPU slot. Only allowlisted result excerpts are exported from there.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = ('build','certification','views','merge','panel','join','metrics','g1_bars','g2_bars','g1_bins','flops_bins',
         'ladder','ladder_join','scratch','sidecar','toybasin','pregrok','grok','grok_base','compound','compound_base',
         'architecture_note','archive_note','roundtrip','smoke','article_template','annex_template')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--slots', type=Path, default=HERE/'slots.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--pinned-studies',type=Path,help='reuse this snapshot of the independent, possibly still running science/ladder reports')
    a = p.parse_args(); s = json.loads(a.slots.read_text()); doc = {}
    prior=json.loads(a.pinned_studies.read_text()) if a.pinned_studies else {}
    studies={'ladder','ladder_join','scratch','sidecar','toybasin','pregrok','grok','grok_base','compound','compound_base'}
    for key in PAPER:
        f = Path(s[key])
        if key in studies and prior:
            record=prior[key]
            if record['file']!=f.name or hashlib.sha256(record['text'].encode()).hexdigest()!=record['sha256']:
                raise ValueError(f'not a pinned snapshot of {key}')
            doc[key]=record; continue
        data = f.read_bytes(); text = data.decode('utf-8')
        doc[key] = dict(file=f.name, sha256=hashlib.sha256(data).hexdigest(), text=text,
                        date_utc=datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).date().isoformat())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists(): raise FileExistsError(a.out)
    new = a.out.with_name(a.out.name+'.new'); new.write_text(json.dumps(doc)); new.replace(a.out)


if __name__ == '__main__':
    main()
