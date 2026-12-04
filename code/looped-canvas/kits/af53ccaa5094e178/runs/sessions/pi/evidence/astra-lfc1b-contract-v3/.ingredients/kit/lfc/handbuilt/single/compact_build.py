"""Opt-in stock-LFC compiler. Never refit a relative profile or use train/eval examples.

The parent stores the two old ISA address profiles as Helmert-rotated Q rows in fp32.
Recover them from the SHA-checked parent. Everything else is hand assembled, including
all parser transitions. Do not write to the source file. Inference needs no compiler.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from . import core, general, compact_alu, compact_reads, isa_single as S
from ... import checkpoint as ck

PARENT = '80012d8472952538ed9f8f07d23674cd0d5df98075861ca89e40a7f313f7fcb3'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inherited(parent):
    # Original head layout: 7 = PTR, 9 = VDI, pairs 0:5 carry the sine/cosine profiles.
    q = parent.blocks[0].q.weight.detach().cpu().double().numpy() @ core.basis(512)
    q = q.reshape(32, 16, -1)
    def read(h, col, coef):
        return np.r_[q[h,:5,col], -q[h,8:13,col]] * (coef/4)
    qp = read(9, S.T_I, S.C6)
    pp = np.stack([read(7, y, S.C2) for y in S.PV])
    def margin(x, cases):
        a = np.outer(np.arange(S.DMAX+1), core.THETA[:5])
        scores = np.r_[np.c_[np.cos(a), np.sin(a)] @ x, 0.]
        gaps = []
        for t, b in cases:
            y = scores + b
            gaps.append(y[t]-max(y[:t].max(initial=-np.inf),y[t+1:].max(initial=-np.inf)))
        return float(min(gaps))
    m = dict(qread=margin(qp,S.qread_cases()), ptr=min(margin(x,S.ptr_cases(i)) for i,x in enumerate(pp)))
    if m['qread'] < 19.5 or m['ptr'] < 35.2:
        raise ValueError(f'not the frozen relative profiles: {m}')
    return dict(qread=qp, ptr=pp, margins=m)


def save_checked(model, parent, dst):
    if dst.exists(): raise FileExistsError(dst)
    model.train_streams = parent.train_streams
    model.temperature = parent.temperature
    ck.save(dst, model)
    r = ck.load(dst)
    sd, rd = model.state_dict(), r.state_dict()
    if not (type(r) is type(model) and r.config == model.config and r.ends_sha256 == model.ends_sha256
            and r.temperature == model.temperature and r.train_streams == model.train_streams
            and rd.keys() == sd.keys() and all(v.dtype==rd[k].dtype and torch.equal(v.view(torch.uint8), rd[k].view(torch.uint8)) for k,v in sd.items())):
        raise RuntimeError('not a lossless architecture/weight round trip')
    return dict(path=str(dst), sha256=digest(dst), file_bytes=dst.stat().st_size,
                payload_bytes=sum(t.numel()*t.element_size() for t in sd.values()),
                params=sum(p.numel() for p in model.parameters()), config=r.config.fields(),
                round_trip=True, parent_sha256=PARENT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent', type=Path); p.add_argument('dst', type=Path)
    p.add_argument('--width',type=int,default=512)
    p.add_argument('--mult',type=int,default=1)
    p.add_argument('--share-wire',action='store_true',help='pool GET location and ISA wire discriminator together')
    p.add_argument('--share-key',action='store_true',help='one digit key read for first-odd and last-even search')
    p.add_argument('--port-overlay',action='store_true',help='reuse attention-port registers for later logit writes without erase units')
    p.add_argument('--copy-on-rom',action='store_true',help='absolute copy shares the ISA ROM opcode head and letter lanes')
    p.add_argument('--query-on-inc',action='store_true',help='extend the ISA relative address for parser query A')
    p.add_argument('--factor-ports',action='store_true',help='time-share K/V positions, W1·O port rank and logit coordinates')
    p.add_argument('--hop-residue',action='store_true',help='read the units digit of a 1..10 hop request')
    p.add_argument('--share-scan',action='store_true',help='one absolute read for table/bind/dyck pointer tokens')
    p.add_argument('--latch-query',action='store_true',help='spend an extra count tick to latch the query letter')
    p.add_argument('--query-on-xch',action='store_true',help='place query B on ISA XCH (needs --latch-query)')
    p.add_argument('--share-hist',action='store_true',help='share the CDF head between count and sort')
    p.add_argument('--ruler-alu',action='store_true',help='gated digit ruler for arithmetic and memory instead of one-hot triangles')
    p.add_argument('--merge-jump',action='store_true',help='same IR/ANS jump decoder; IR CALL overrides to CN')
    p.add_argument('--merge-string',action='store_true',help='copy/reverse issue index tokens to one ISA ROM read')
    p.add_argument('--fold-prev',action='store_true',help='wire already implies the predecessor of an ISA/string answer')
    a = p.parse_args()
    if a.merge_string and a.copy_on_rom: p.error('choose one string program')
    if a.ruler_alu and not a.factor_ports: p.error('--ruler-alu needs --factor-ports')
    if digest(a.parent) != PARENT: raise ValueError('bad frozen parent SHA')
    if a.dst.exists(): raise FileExistsError(a.dst)
    if not any((a.share_wire,a.share_key,a.port_overlay,a.copy_on_rom,a.query_on_inc,a.factor_ports,
                a.hop_residue,a.share_scan,a.latch_query,a.query_on_xch,a.share_hist,a.ruler_alu,a.merge_jump,a.merge_string,a.fold_prev)):
        if (a.width,a.mult)!=(512,1): p.error('reassembly needs an explicit compression flag')
        shutil.copyfile(a.parent,a.dst)
        if digest(a.dst)!=PARENT: raise IOError('parent byte copy failed')
        print(json.dumps(dict(path=str(a.dst),sha256=PARENT,unchanged=True)));return
    torch.set_num_threads(1)
    src = ck.load(a.parent)
    assembly = general.assemble(fixed_profiles=inherited(src),share_wire=a.share_wire,share_key=a.share_key,
                                hop_residue=a.hop_residue,share_scan=a.share_scan,latch_query=a.latch_query,
                                share_hist=a.share_hist,merge_string=a.merge_string)
    if a.fold_prev: compact_reads.wire_entry(assembly)
    if a.copy_on_rom: compact_reads.copy_on_rom(assembly)
    if a.query_on_inc: compact_reads.query_on_inc(assembly)
    if a.query_on_xch: compact_reads.query_on_inc(assembly,second=True)
    if a.ruler_alu or a.merge_jump: compact_alu.fold(assembly,jump=a.merge_jump,digits=a.ruler_alu)
    m, _ = assembly.compile(width=max(512,a.width) if a.factor_ports else a.width,mult=a.mult,
                            port_overlay=a.port_overlay,factor_target=a.width if a.factor_ports else None)
    info = save_checked(m, src, a.dst)
    print(json.dumps({**info,'usage':m.usage},indent=1))


if __name__ == '__main__': main()
