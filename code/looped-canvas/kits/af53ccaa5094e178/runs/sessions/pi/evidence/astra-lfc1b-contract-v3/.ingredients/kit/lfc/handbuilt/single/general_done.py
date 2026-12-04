"""Status circuit on the D512 language. Build-time only, no fitted gate or clock.

Reuse count's uniform head: all its original queries are zero. Only the monitor
emits a query, selecting kind-3 answers. Two unused V lanes carry terminal mass.
The existing header/scratch discriminator selects the permitted answer alphabet.
Never look at an individual answer (one Dyck walker can finish before another).
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import core, general, isa_single as S
from .general_compiler import ANS, SCR, J, ONE, logit, pos, token
from ... import checkpoint as ck, vocab as V
from ...model import LFC
from ...status_wire import DONE

PARENT = '80012d8472952538ed9f8f07d23674cd0d5df98075861ca89e40a7f313f7fcb3'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inherited(parent):
    # Undo core.Net.build's known Helmert rotation on ONLY the PTR/VDI queries.
    # These are the parent's old address profiles, not new fitted weights.
    q = (parent.blocks[0].q.weight.detach().double().numpy() @ core.basis(512)).reshape(32,16,-1)
    def profile(head, dim, coef):
        return np.r_[q[head,:5,dim], -q[head,8:13,dim]]*(coef/4)
    return dict(qread=profile(9,S.T_I,S.C6),ptr=np.stack([profile(7,i,S.C2) for i in S.PV]),
                margins={'source':'unchanged frozen profiles'})


def install(c):
    assert c.tk.S['HL'] == DONE
    c.owner = 'done'
    mon = pos(0,J == 0)  # status alone looks up this otherwise invisible row
    hist, = (h for h in c.heads if h.name == 'letter histogram')
    header, = (h for h in c.heads if h.name == 'header or scratch[0]')
    if hist.q.any() or hist.k.any() or not np.array_equal(header.v[0],SCR):
        raise ValueError('wrong parent wiring')
    hist.q[7], hist.k[7] = 45*mon, ANS  # slowest rotary pair, no new head
    digits = hist.read(token(V.DIGITS))
    terminals = hist.read(token([*V.DIGITS,*V.S5,*V.Z60,*V.LETTERS,V.EMPTY]))
    # Reuse header's first value lane (SCR). On count/sort/strings/tables/dyck/bind
    # it is zero; on ISA/chase it is one. Chase node/record IDs alias surface tokens.
    from .general_compiler import NT, NP, zero
    workspace = zero(); workspace[NT+NP+c.port[header,0]] = 1.
    c.inhibit(range(c.old.units), -20000*mon)
    c.ramp(mon-.5*ONE, logit([V.EMPTY],1600.))  # beats the ordinary MASK identity
    # All terminal: +1/128. One unfinished cell among <=64 answers: negative.
    # For the table's two-hot query the THOUGHT component has nonterminal mass.
    for value, veto in [(digits,0.),(terminals,workspace)]:
        c.ramp(value-(1-1/128)*ONE+4*(mon-ONE)-4*veto, logit([DONE],3e5),sharp=1024.)
    return c


def build(profiles):
    # Do NOT call the inherited Adam profile fitter. Only the assembler reads these constants.
    with patch.object(S,'profiles',return_value=profiles):
        m, _ = install(general.assemble()).compile(width=512,depth=16,mult=1)
    out = LFC(replace(m.config,done_slot=True)).eval()
    out.load_state_dict(m.state_dict()); out.usage=m.usage
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('parent',type=Path); p.add_argument('dst',type=Path)
    a=p.parse_args()
    if digest(a.parent)!=PARENT or a.dst.exists(): raise ValueError('bad parent SHA or destination exists')
    torch.set_num_threads(1)
    src=ck.load(a.parent); out=build(inherited(src)); out.temperature=src.temperature; out.train_streams=src.train_streams
    ck.save(a.dst,out); back=ck.load(a.dst)
    assert out.config==back.config and out.train_streams==back.train_streams and out.temperature==back.temperature
    assert out.state_dict().keys()==back.state_dict().keys() and all(torch.equal(v.view(torch.uint8),back.state_dict()[k].view(torch.uint8)) for k,v in out.state_dict().items())
    print(json.dumps(dict(parent=PARENT,sha256=digest(a.dst),round_trip=True,bytes=a.dst.stat().st_size,
                          params=sum(p.numel() for p in out.parameters()),config=out.config.fields(),usage=out.usage)))


if __name__=='__main__': main()
