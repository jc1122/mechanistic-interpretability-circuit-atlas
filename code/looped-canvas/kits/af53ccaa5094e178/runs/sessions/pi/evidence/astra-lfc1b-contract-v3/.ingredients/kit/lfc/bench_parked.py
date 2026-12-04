"""CPU fp32 microbenchmark: one routed S1 draw, not an optimizer update or GPU rate."""
from copy import deepcopy
from functools import partial
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import absorbed, routing, tasks, vocab
from .checkpoint import vocab_digest
from .fast import AbsorbedBank, Bank
from .model import Config, LFC, rotary_table, routed


def remat(fn, n=None):  # same checkpoint policy as Kernel(mode='compile'), without JIT
    return partial(checkpoint, fn, use_reentrant=False, preserve_rng_state=False)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(209)
    n, length = 32, 64
    c = Config('language', vocab.size(), vocab_digest(vocab.VOCAB), vocab.PAD, vocab.MASK, 64, 4, 8, 64, 1)
    base = LFC(c)
    x = torch.randn(n, length, c.width, requires_grad=True)
    ids = torch.randint(c.bank_size, (n, length))
    dy = torch.randn_like(x)
    b = tasks.make_batch('add', n, max_len=length, rng=np.random.default_rng(209), bin_weights={'d16/iid': 1})
    valid = torch.from_numpy(b['kind'] != 0)
    ids[b['kind'] < 2] = -1
    rope = rotary_table(x, c.width // c.heads, c.rope_base)
    layouts = (routing.Layout(valid.numpy()), absorbed.QueryLayout(valid.numpy()))
    old_q, old_k, _ = layouts[0].pack(ids.numpy(), c.bank_size)
    new_q, _, _ = layouts[1].pack(ids.numpy(), c.bank_size)
    print(json.dumps(dict(torch=torch.__version__, real_queries=int((ids >= 0).sum()),
                          old_q=old_q.shape, old_k=old_k.shape, new_q=new_q.shape)))

    for packed in (False, True):
        def arm(off):
            m = deepcopy(base)
            if packed:
                bank = AbsorbedBank(m.blocks, remat, remat(absorbed.attend)) if off else Bank(m.blocks, remat(routing.page))
                f = partial(bank.route, x, ids.numpy(), layouts[off], valid if off else rope)
            else:
                f = partial(routed, m.blocks, x, ids, valid, None if off else rope)

            def once():
                m.zero_grad(set_to_none=True)
                x.grad = None
                t0 = perf_counter()
                y = f()
                t1 = perf_counter()
                y.backward(dy)
                if packed:
                    bank.hand_off_grads()
                t2 = perf_counter()
                return (t1 - t0) * 1000, (t2 - t1) * 1000
            return once

        arms = [arm(False), arm(True)]
        results = [[], []]
        for i in range(7):  # two untimed warmup pairs, then five interleaved pairs
            for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                times = arms[j]()
                if i >= 2:
                    results[j].append(times)
        for off, samples in enumerate(results):
            fw, bw = zip(*samples)
            print(json.dumps(dict(packed=packed, rope='off' if off else 'on', forward_ms=median(fw),
                                  backward_ms=median(bw), combined_ms=median(a+b for a, b in samples))))


if __name__ == '__main__':
    main()
