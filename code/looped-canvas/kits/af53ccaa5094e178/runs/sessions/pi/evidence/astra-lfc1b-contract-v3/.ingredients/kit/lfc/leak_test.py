"""CPU counterfactual: same problems and counters, different labels *before packing*.

This checks for data flow from labels, not statistical independence (of course
an operand pair determines its sum). Run with `python -m lfc.leak_test` from
train/, or run this file directly. No torch, model, training or stored rows.
"""
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

if __package__:
    from . import tasks as T
else:
    import tasks as T


class LeakDetected(AssertionError):
    """Something on the public side changed when only the labels changed."""


class _Run(NamedTuple):
    seed: int
    batch: dict
    labels: list


def _call(build, task, seed, n, options, solve):
    with patch.dict(T._SOLVE, {task: solve}):
        return build(task, n, rng=np.random.default_rng(seed), **options)


def _capture(build, task, seed, n, options):
    original = T._SOLVE[task]
    labels = []

    def record(prompt):
        labels.append(original(prompt))
        return labels[-1]

    batch = _call(build, task, seed, n, options, record)
    if len(labels) != n:
        raise AssertionError("did not intercept all semantic labels")
    return _Run(seed, batch, labels)


def _replay(build, task, recipient, donor, options):
    # Exchange batches and rotate the rows: a within-bin permutation that can
    # also change batch aggregates (e.g. the longest answer in a batch).
    permuted = donor.labels[1:] + donor.labels[:1]
    if all(a.answer == b.answer for a, b in zip(recipient.labels, permuted, strict=True)):
        raise AssertionError("vacuous canary: no answer changed")
    it = iter(permuted)
    after = _call(build, task, recipient.seed, len(permuted), options, lambda _: next(it))
    before = recipient.batch
    where = f"{task} {options['split']} {before['meta']['bin']} seed={recipient.seed}"
    if before["tokens"].shape[1] != after["tokens"].shape[1]:
        raise LeakDetected(f"{where}: L changed")
    for key in ("tokens", "kind"):
        a, b = before[key], after[key]
        if a.dtype != b.dtype or not np.array_equal(a, b):
            raise LeakDetected(f"{where}: {key} changed")
    if before["meta"] != after["meta"]:
        raise LeakDetected(f"{where}: meta changed")
    if next(it, None) is not None or not np.array_equal(after["target"], np.roll(donor.batch["target"], -1, axis=0)):
        raise AssertionError(f"{where}: target did not follow the label intervention")


def audit(tasks=T.TASKS, *, build=None, split="train", max_len=256, n=8):
    """Check both directions of a permutation for every fitting bin in split."""
    if build is None:
        build = T.make_batch
    counts = {}
    for task in tasks:
        names = [name for name, length in T.bin_lengths(task, split=split).items() if length <= max_len]
        if not names:
            raise ValueError(f"no fitting bin for {task} ({split})")
        for name in names:
            # Set the bin *before* generation, not by inspecting possibly leaky meta.
            options = dict(max_len=max_len, split=split, bin_weights={name: 1})
            a, b = (_capture(build, task, seed, n, options) for seed in (0, 1))
            if any(run.batch["meta"]["bin"] != name for run in (a, b)):
                raise AssertionError(f"did not exercise {task} {split} {name}")
            _replay(build, task, a, b, options)
            _replay(build, task, b, a, options)
        counts[task] = len(names)
    return counts


def _teacher_forced(*args, **kwargs):
    # Positive control: accidentally seed the draft from gold. Applied on
    # BOTH calls; not a comparison of the clean builder to a different one.
    batch = T.make_batch(*args, **kwargs)
    answer = batch["kind"] == 3
    batch["tokens"][answer] = batch["target"][answer]
    return batch


if __name__ == "__main__":
    for split in ("train", "ood"):
        print(f"PASS {split} matched-input replays (bins):", audit(split=split))
    try:
        audit(("add",), build=_teacher_forced)
    except LeakDetected as err:
        print("PASS caught planted teacher forcing:", err)
    else:
        raise AssertionError("planted leak escaped the canary")
