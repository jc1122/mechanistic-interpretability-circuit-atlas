"""Read a joint block's attention ports and transition units on synthetic public wires (CPU diagnostic)."""
import numpy as np
import torch
from . import general, general_tables as tables, general_chase as chase, isa_single as S
from ... import tasks as T, vocab as V
from ...trainer import tensors


def main(args):
    torch.set_num_threads(4)
    a = general.assemble()
    model, _ = a.compile()
    print(model.usage, flush=True)
    print({k: round(float(p.detach().abs().max()), 2) for k, p in model.named_parameters()}, flush=True)
    owners = a.old.unit_owner + [x[0] for x in a.units]
    sched = chase.Schedule(tables.TAU_IDS)
    label = dict(zip(sched.ids, sched.states))
    for tag in args:
        name, binid, pmax, slot, seed = tag.split(':')
        n, slot, pmax = 8, int(slot), int(pmax)
        split = 'val' if binid in T.bin_lengths(name) else 'ood'
        batch = (S.isa_batch(n, 5, 16, 'v1', seed=int(seed)) if name == 'isa' else T.make_batch(name,n,
                 rng=np.random.default_rng(int(seed)), max_len=256, split=split, bin_weights={binid:1}))
        tok, kind, gold = tensors(batch, model.config, 'cpu')
        active = (kind[0] >= 2).nonzero().flatten().tolist()
        j = active.index(slot if slot >= 0 else active[slot])
        print(name, 'prompt', [V.VOCAB[t] for t in tok[0, kind[0] == 1]], 'gold', gold[0, kind[0]==3].tolist(), flush=True)
        buf = {}
        def save(key, val):
            buf[key] = val[j]
        b = model.blocks[0]
        hooks = [b.out.register_forward_pre_hook(lambda m, args: save('ports', args[0])),
                 b.mlp[0].register_forward_hook(lambda m, args, y: save('preacts', y))]
        with torch.inference_mode():
            for i, st in enumerate(model(tok, kind, passes=pmax, temperature=1., epsilon=0., eta=0., stream=True,
                                         extrapolate=pmax>16)):
                observed = st.logp[0, active[j]]
                values, ids = observed.topk(3)
                pre = buf['preacts'][:len(owners)]
                ports = buf['ports'].reshape(-1,16)
                print(i+1, 'draft', list(zip(ids.tolist(), values.tolist())), [label.get(int(t)) for t in ids],
                      'active', [(owners[t], t, round(float(pre[t]),1)) for t in (pre>1).nonzero().flatten().tolist()][:70])
                print({h.name: [round(float(y),3) for y in ports[z+12, :len(h.v)]] for z,h in enumerate(a.heads)
                       if h.owner in ('wire','chase')})
        for h in hooks:
            h.remove()
