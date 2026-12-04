"""Tensor evidence from a SEPARATE CPU-activity execution trace of the same HIP replay.

rocprof dispatch records do not contain tensor arguments. Do not infer a RAW
edge from timestamps, similar kernel names, or two reads of a shared weight.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

from ._rocm_trace import MOVE, copy_rows

# These ATen operations don't dispatch device work. Unknown operations break a
# launch sequence rather than bridging an unseen library kernel or graph replay.
VIEWS = set('empty empty_like empty_strided as_strided view _unsafe_view reshape transpose t '
            'permute split split_with_sizes unbind narrow slice select detach alias resolve_conj '
            'resolve_neg expand squeeze unsqueeze'.split())
COPIES = set('to _to_copy contiguous clone copy_ index_select gather zero_ fill_'.split())
GEMMS = set('mm bmm addmm baddbmm'.split())


def signatures():
    """The ET records launch arguments but not their access modes. Use the actual loaded ABI."""
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    sigs = {}
    for mod in PyCodeCache.modules:
        for k in vars(mod).values():
            if isinstance(k, CachingAutotuner) and k.filename:
                key = (Path(k.filename).name, k.inductor_meta.get('kernel_name', 'triton kernel'))
                sigs[key] = list(k.triton_meta['signature'])
    return sigs


def _tensors(side):
    # PyTorch execution-trace schema 1.1: TensorImpl ID, storage ID, storage
    # offset, numel, itemsize, device. Keep shape/stride too; don't equate
    # different views of a slab or monitor Python/Torch objects across runs.
    found = {}
    for i, (val, typ, shape) in enumerate(zip(side['values'], side['types'], side['shapes'])):
        if typ.startswith('Tensor(') and isinstance(val, list) and len(val) >= 6:
            strides = side.get('strides', [])
            found[i] = (*val[:6], typ, tuple(shape), tuple(strides[i]) if i < len(strides) else ())
    return found


def lineage(nodes, sigs, updates, device='cuda'):
    ordered = sorted(nodes, key=lambda n: n['id'])  # entry order, not ET JSON (exit order)
    parent = {n['id']: n['ctrl_deps'] for n in nodes}
    copy_nodes = {}
    inner = set()
    pairs, example = Counter(), {}
    logical = []
    previous = {}
    tritons = recognized = 0
    for n in ordered:
        name = n['name']
        aten = name.removeprefix('aten::')
        attrs = {a['name']: a['value'] for a in n['attrs']}
        tid = attrs.get('tid')
        args, outs = _tensors(n['inputs']), _tensors(n['outputs'])
        if attrs.get('kernel_backend') == 'triton':
            tritons += 1
            abi = sigs.get((Path(attrs['kernel_file']).name, name), [])
            # in_ptr*/out_ptr*/in_out_ptr* are the generated Triton ABI, NOT
            # a convention assumed for user kernels or rocBLAS internals.
            directions = {i: abi[i] for i in args if i < len(abi) and isinstance(abi[i], str)}
            rd = {t for i, t in args.items() if directions.get(i, '').startswith(('in_ptr', 'in_out_ptr'))}
            wr = {t for i, t in args.items() if directions.get(i, '').startswith(('out_ptr', 'in_out_ptr'))}
            if wr:
                recognized += 1
            if MOVE.search(name):
                logical.append(('compiled launch outputs/' + name, sum(t[3]*t[4] for t in wr) if wr else None))
        elif aten in COPIES and args and outs:
            target = next(iter(outs.values()))
            if not any(t[5].split(':')[0] == device for t in (*args.values(), target)):
                continue
            no_op = aten in ('to', 'contiguous') and args.get(0) == target
            source = args.get(1 if aten == 'copy_' else 0, target)
            chain = aten
            p = n['ctrl_deps']
            while p in parent and parent[p] != p:
                if p in copy_nodes and copy_nodes[p][1] == target:
                    inner.add(p)  # don't add to > _to_copy > copy_ three times
                    chain = copy_nodes[p][0] + ' > ' + chain
                    break
                p = parent[p]
            label = f'{source[5]}:{source[6]} -> {target[5]}:{target[6]}'
            size = 0 if no_op else target[3]*target[4]
            copy_nodes[n['id']] = (chain, target, label, size)
            if not no_op:
                previous.pop(tid, None)
            continue
        elif aten in GEMMS:  # launch site, not a claim about a particular BLAS algorithm
            if not any(t[5].split(':')[0] == device for t in outs.values()):
                continue
            wr = set(outs.values())
            rd = set(args.values()) - wr  # includes .out variants
        elif aten in VIEWS or not (args or outs):
            continue
        else:
            previous.pop(tid, None)
            continue
        if tid in previous:
            producer, writes = previous[tid]
            for t in writes & rd:
                shape, stride = t[7:9]
                key = producer, name, t[6], shape, stride
                pairs[key] += 1
                example[key] = (t[0], t[1], t[2], t[3]*t[4])
        previous[tid] = (name, wr)
    logical.extend((f'ATen/{chain} [{label}]', size) for i, (chain, _, label, size) in copy_nodes.items() if i not in inner)
    edges = [dict(writer=k[0], reader=k[1], dtype=k[2], shape=k[3], stride=k[4], calls=n,
                  sample_tensor_storage_offset=example[k][:3], tensor_B=example[k][3]) for k,n in pairs.most_common()]
    return dict(copies=copy_rows(logical, updates), edges=edges, triton_launches=tritons, classified_launches=recognized)


def analyze_et(path, sigs, updates, device):
    with gzip.open(path, 'rt') as f:
        return lineage(json.load(f)['nodes'], sigs, updates, device)


def adjacent(trace, edges):
    """Corroborate ET launch-site pairs in native queue order. BLAS names vary by solution."""
    seq = defaultdict(list)
    for d in trace.kernels:
        seq[d.queue].append(d)
    neighbors = set()
    for ds in seq.values():
        ds.sort(key=lambda d: d.start)
        neighbors.update((a.kernel.name, b.kernel.name) for a,b in zip(ds, ds[1:]) if a.end <= b.start)

    def matches(site, name):
        if site.removeprefix('aten::') in GEMMS:
            return re.search(r'gemm|matmul|Cijk_', name, re.I) is not None
        return site == name or re.search(r'(?<!\w)' + re.escape(site) + r'(?!\w)', name) is not None

    neighbors = sorted(neighbors)
    for e in edges:
        # No pointer IDs are joined across processes. This is corroboration of
        # the sequence, not a claim that scratch never alias-reuses storage.
        e['native_pair_example'] = next(([a,b] for a,b in neighbors
                                         if matches(e['writer'], a) and matches(e['reader'], b)), None)
