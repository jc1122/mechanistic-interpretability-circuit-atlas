"""LFC benchmark harness CLI: train-baseline, eval, and table (Markdown + PNG)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
import hashlib
import inspect
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Callable
import zlib

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

if __package__:
    from . import baselines as B, isa, mixture, skills, sudoku as S
    from .resume import CheckpointTimer, resume_args
else:
    import baselines as B, isa, mixture, skills, sudoku as S
    from resume import CheckpointTimer, resume_args

Z_95 = 1.959963984540054
SPLIT_BASE_SEEDS = {"val": 1_000_003, "test": 2_000_003, "ood": 3_000_003}
EVAL_CHUNK_SIZE = 8
OOD_MAX_LEN = 256
PALETTE = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (255, 127, 14), (23, 190, 207)]


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score confidence interval (default 95%)."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial counts k={k}, n={n}")
    if n == 0:
        return (0.0, 1.0)
    p, z2 = k / n, z * z
    denom = 1.0 + z2 / n
    center, half = (p + z2 / (2.0 * n)) / denom, (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def split_seed(task: str, split: str) -> int:
    if split not in SPLIT_BASE_SEEDS:
        raise ValueError(f"unknown eval split {split!r}")
    h = int.from_bytes(hashlib.blake2b(f"{task}:{split}".encode(), digest_size=4).digest(), "little")
    return SPLIT_BASE_SEEDS[split] + (h % 900_000)


def example_hash(tokens_row: np.ndarray, kind_row: np.ndarray) -> bytes:
    """Hash a single INTERFACE problem row (non-PAD tokens + kind; no gold)."""
    valid = kind_row != 0
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(tokens_row[valid], dtype=np.int64).tobytes() + b"|")
    h.update(np.ascontiguousarray(kind_row[valid], dtype=np.int8).tobytes())
    return h.digest()


def _row_bins(batch: dict) -> list[str]:
    meta, n = batch.get("meta") or {}, int(np.asarray(batch["tokens"]).shape[0])
    return [str(b) for b in meta["bins"]] if "bins" in meta and len(meta["bins"]) == n else [str(meta.get("bin", "default"))] * n


def _call_make_batch(fn: Callable, n: int, rng: np.random.Generator, max_len: int, split: str) -> dict:
    kw = {"rng": rng, "max_len": max_len}
    if "split" in inspect.signature(fn).parameters:
        kw["split"] = split
    elif split == "ood":
        raise ValueError("split='ood' requires a generator accepting 'split'; OOD is unsupported for this task")
    return fn(n, **kw)


def _split_bin_cap(tasks_mod: Any, task: str, split: str, **options) -> int | None:
    bin_lengths = getattr(tasks_mod, "bin_lengths", None)
    if not callable(bin_lengths):
        return None
    params = inspect.signature(bin_lengths).parameters
    if "split" in params:
        bins = bin_lengths(task, split=split, **options)
    elif split != "ood":
        bins = bin_lengths(task)
    else:
        return None
    return max((int(v) for v in bins.values()), default=0) if bins else None


def _check_ood_supported(task: str, tasks_mod: Any, make_fn: Callable, **options) -> int | None:
    if "split" not in inspect.signature(make_fn).parameters:
        raise ValueError(f"--split ood is not supported for task {task!r}: generator does not accept 'split'")
    bin_lengths = getattr(tasks_mod, "bin_lengths", None)
    if callable(bin_lengths) and "split" in inspect.signature(bin_lengths).parameters:
        try:
            ood_bins = bin_lengths(task, split="ood", **options)
        except ValueError as exc:
            raise ValueError(f"--split ood is not supported for task {task!r}: {exc}") from exc
        if not ood_bins:
            raise ValueError(f"--split ood is not supported for task {task!r}: no ood bins")
        return max(int(v) for v in ood_bins.values())
    return None


def _hash_batch(batch: dict, dst: set[bytes], limit: int | None = None) -> int:
    toks, kinds = np.asarray(batch["tokens"]), np.asarray(batch["kind"])
    count = int(toks.shape[0]) if limit is None else min(int(toks.shape[0]), limit)
    for i in range(count):
        dst.add(example_hash(toks[i], kinds[i]))
    return count


def _train_stream_hashes(
    make_batch_fn: Callable, *, train_seed: int, train_batch_size: int, dedup_train_n: int, max_len: int,
) -> set[bytes]:
    """Hash the first dedup_train_n samples of the exact (train_seed, train_batch_size) train stream."""
    if train_batch_size < 1:
        raise ValueError(f"train_batch_size must be >= 1, got {train_batch_size}")
    seen: set[bytes] = set()
    t_rng, drawn = np.random.default_rng(train_seed), 0
    while drawn < dedup_train_n:
        added = _hash_batch(
            _call_make_batch(make_batch_fn, train_batch_size, t_rng, max_len, "train"),
            seen,
            limit=dedup_train_n - drawn,
        )
        if added <= 0:
            break
        drawn += added
    return seen


def collect_split_batches(
    make_batch_fn: Callable, *, task: str, split: str, n_examples: int, batch_size: int, max_len: int,
    train_seed: int = 0, dedup_train_n: int = 10_000, train_batch_fn: Callable | None = None,
    train_batch_size: int | None = None, train_max_len: int | None = None,
    finite_batches: list[dict] | None = None, finite_train_batches: list[dict] | None = None,
    eval_chunk_size: int = EVAL_CHUNK_SIZE,
) -> tuple[list[dict], int, int]:
    """Generate fixed-seed split batches in small bin-mixing chunks; deduplicate test/ood against first N train samples."""
    seed, seen_train = split_seed(task, split), set()
    if split == "ood" and finite_batches is None and "split" not in inspect.signature(make_batch_fn).parameters:
        raise ValueError(f"split='ood' is not supported for task {task!r}: generator does not accept 'split'")
    if split in ("test", "ood") and dedup_train_n > 0:
        if finite_train_batches is not None:
            for tb in finite_train_batches:
                _hash_batch(tb, seen_train)
        else:
            t_fn = train_batch_fn or make_batch_fn
            t_bs = train_batch_size if train_batch_size is not None else batch_size
            t_ml = max_len if train_max_len is None else train_max_len
            seen_train = _train_stream_hashes(
                t_fn, train_seed=train_seed, train_batch_size=t_bs, dedup_train_n=dedup_train_n, max_len=t_ml,
            )

    acc_tok, acc_kind, acc_tgt, acc_bins, overlap = [], [], [], [], 0

    def consume(batch: dict) -> None:
        nonlocal overlap
        toks, kinds, tgts = np.asarray(batch["tokens"], np.int64), np.asarray(batch["kind"], np.int8), np.asarray(batch["target"], np.int64)
        for i, bname in enumerate(_row_bins(batch)):
            if seen_train and example_hash(toks[i], kinds[i]) in seen_train:
                overlap += 1
                continue
            acc_tok.append(toks[i]); acc_kind.append(kinds[i]); acc_tgt.append(tgts[i]); acc_bins.append(bname)
            if len(acc_tok) >= n_examples:
                return

    if finite_batches is not None:
        for batch in finite_batches:
            consume(batch)
            if len(acc_tok) >= n_examples:
                break
    else:
        if eval_chunk_size < 1:
            raise ValueError(f"eval_chunk_size must be >= 1, got {eval_chunk_size}")
        draws, chunk_idx, max_draws = 0, 0, max(n_examples * 5, n_examples + 512)
        while len(acc_tok) < n_examples and draws < max_draws:
            chunk_rng = np.random.default_rng(np.random.SeedSequence([seed, chunk_idx]))
            chunk_n = min(eval_chunk_size, n_examples - len(acc_tok))
            batch = _call_make_batch(make_batch_fn, chunk_n, chunk_rng, max_len, split)
            chunk_idx += 1
            got = int(np.asarray(batch["tokens"]).shape[0])
            if got <= 0:
                break
            draws += got
            consume(batch)

    out = []
    for s in range(0, len(acc_tok), batch_size):
        e = min(s + batch_size, len(acc_tok))
        sb = acc_bins[s:e]
        out.append({"tokens": np.stack(acc_tok[s:e]), "kind": np.stack(acc_kind[s:e]), "target": np.stack(acc_tgt[s:e]),
                    "meta": {"task": task, "split": split, "bin": sb[0] if len(set(sb)) == 1 else "mixed", "bins": sb}})
    return out, overlap, seed


def load_any_checkpoint(path: Path | str, *, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        fmt = (f.metadata() or {}).get("format", "")
    if fmt == B.FORMAT:
        model, extra = B.load_checkpoint(path, device=device)
        model.train_streams = extra.get('train_streams', [{'isa': {}}] if extra.get('task') == 'isa' else [])
        return model, {"format": fmt, "model": model.config.model, "is_looped": bool(getattr(model, "is_looped", False)),
                       "params": B.count_params(model), "extra": extra}
    if fmt == "lfc.v1":
        if __package__:
            from . import checkpoint as lfc_ck
        else:
            import checkpoint as lfc_ck
        model = lfc_ck.load(path, device=device)
        return model, {"format": fmt, "model": f"LFC-{model.config.mode}", "is_looped": True, "params": B.count_params(model), "extra": {}}
    raise ValueError(f"unsupported checkpoint format {fmt!r} in {path}")


def _settle_from_logps(logps: list[torch.Tensor], writable: torch.Tensor, *, epsilon: float, eta: float) -> tuple[torch.Tensor, list[torch.Tensor]]:
    t_steps, bsz, device = len(logps), writable.size(0), writable.device
    halted = torch.zeros(bsz, dtype=torch.bool, device=device)
    passes_used = torch.full((bsz,), t_steps, dtype=torch.long, device=device)
    frozen, eff_preds = logps[0].argmax(dim=-1), []
    for t, lp in enumerate(logps):
        cur = lp.argmax(dim=-1)
        frozen = torch.where(halted[:, None], frozen, cur)
        eff_preds.append(frozen)
        if t > 0 and epsilon > 0:
            prev, p = logps[t - 1], lp.exp()
            kl, ent = (p * (lp - prev)).sum(dim=-1).clamp_min(0.0), -(p * lp).sum(dim=-1)
            newly = (~halted) & (((kl < epsilon) & (ent < eta) & (cur == prev.argmax(dim=-1))) | ~writable).all(dim=1)
            passes_used = torch.where(newly, torch.full_like(passes_used, t + 1), passes_used)
            halted = halted | newly
    return passes_used, eff_preds


def _stat_dict(n: int, exact: int, tok_ok: int, tok_n: int, passes_sum: float | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"n": n, "exact_count": exact, "exact_match": exact / n if n else 0.0,
                         "wilson_95": list(wilson_ci(exact, n)), "token_acc": tok_ok / tok_n if tok_n else 0.0}
    if passes_sum is not None:
        d["mean_passes"] = passes_sum / n if n else 0.0
    return d


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module, batches: list[dict], *, device: str | torch.device = "cpu",
    passes: int | None = None, epsilon: float = 1e-3, eta: float = 0.5, eval_temperature: float = 1., info: dict | None = None,
    per_hop: bool = False,
) -> dict:
    """Evaluate baseline or LFC checkpoint; compute exact match, token acc, Wilson 95% CI, bins, and passes."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    is_lfc = info is not None and info.get("format") == "lfc.v1"
    if is_lfc and not 0 < eval_temperature < math.inf:
        raise ValueError('evaluation temperature must be positive and finite')
    is_looped = is_lfc or bool(getattr(model, "is_looped", False))
    t0 = time.perf_counter()

    tot = [0, 0, 0, 0, 0.0]  # n, exact, tok_ok, tok_n, passes_sum
    bins_acc: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0, 0, 0.0])
    pass_acc: list[list[int]] = []
    hops = skills.HopCounts() if per_hop else None

    for batch in batches:
        tokens = torch.as_tensor(batch["tokens"], dtype=torch.long, device=dev)
        kind = torch.as_tensor(batch["kind"], dtype=torch.int8, device=dev)
        target = torch.as_tensor(batch["target"], dtype=torch.long, device=dev)
        ans, writable = (kind == 3) & (target != -100), kind >= 2

        if is_lfc:
            max_p = passes if passes is not None else model.config.depth
            extra = {}
            if max_p > model.config.depth and (batch.get('meta') or {}).get('task') == 'isa':
                extra['extrapolate'] = True
            trace = model(tokens, kind, passes=max_p, epsilon=epsilon, eta=eta, temperature=eval_temperature, **extra)
            logps = [s.logp for s in trace] + [trace[-1].logp] * max(0, max_p - len(trace))
            passes_used = torch.stack([s.awake.any(dim=1).long() for s in trace], dim=0).sum(dim=0).clamp_min(1)
            eff_preds = [lp.argmax(dim=-1) for lp in logps]
        elif is_looped:
            logps = [F.log_softmax(lg.float(), dim=-1) for lg in model.forward_passes(tokens, kind, passes=passes)]
            passes_used, eff_preds = _settle_from_logps(logps, writable, epsilon=epsilon, eta=eta)
        else:
            passes_used, eff_preds = None, [model(tokens, kind).argmax(dim=-1)]

        if hops is not None:
            if batch['meta']['task'] != 'chase':
                raise ValueError('--per-hop needs chase queries')
            ok = torch.stack([pred == target for pred in eff_preds]).cpu().numpy()
            hops.add(np.asarray(batch['tokens']), np.asarray(batch['kind']), ok)
        exact_v = ((eff_preds[-1] == target) | ~ans).all(dim=1)
        tok_ok_v, tok_n_v = ((eff_preds[-1] == target) & ans).sum(dim=1), ans.sum(dim=1)
        bsz = int(tokens.size(0))
        tot[0] += bsz; tot[1] += int(exact_v.sum()); tot[2] += int(tok_ok_v.sum()); tot[3] += int(tok_n_v.sum())
        if is_looped and passes_used is not None:
            tot[4] += float(passes_used.float().sum())
            while len(pass_acc) < len(eff_preds):
                pass_acc.append([0, 0, 0, 0])
            for t_i, pt in enumerate(eff_preds):
                pa = pass_acc[t_i]
                pa[0] += bsz; pa[1] += int(((pt == target) | ~ans).all(dim=1).sum())
                pa[2] += int(((pt == target) & ans).sum()); pa[3] += int(tok_n_v.sum())

        for i, bname in enumerate(_row_bins(batch)):
            ba = bins_acc[bname]
            ba[0] += 1; ba[1] += int(exact_v[i]); ba[2] += int(tok_ok_v[i]); ba[3] += int(tok_n_v[i])
            if is_looped and passes_used is not None:
                ba[4] += float(passes_used[i])

    by_bin = {k: _stat_dict(int(v[0]), int(v[1]), int(v[2]), int(v[3]), v[4] if is_looped else None) for k, v in sorted(bins_acc.items())}
    res: dict[str, Any] = dict(info or {})
    if is_lfc:
        res['eval_temperature'] = eval_temperature
    res.update(_stat_dict(int(tot[0]), int(tot[1]), int(tot[2]), int(tot[3]), tot[4] if is_looped else None))
    res["n_examples"] = res.pop("n")
    if hops is not None:
        res['by_hop'] = hops.report()
    res["by_bin"], res["elapsed_s"] = by_bin, round(time.perf_counter() - t0, 4)
    if is_looped:
        res["accuracy_by_pass"] = [{"pass": t + 1, **{k: v for k, v in _stat_dict(*pa).items() if k != "n"}} for t, pa in enumerate(pass_acc)]
    return res


def collect_eval_records(inputs: list[Path | str]) -> list[dict]:
    files = [fp for p in map(Path, inputs) for fp in (sorted(p.rglob("*.json")) if p.is_dir() else ([p] if p.is_file() else []))]
    records = []
    for fp in files:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "exact_match" in data and "model" in data:
            data.setdefault("_source", str(fp))
            records.append(data)
    return records


def render_markdown_table(records: list[dict]) -> str:
    rows = sorted(records, key=lambda r: (str(r.get("task", "")), str(r.get("split", "")), str(r.get("model", ""))))
    lines = ["# LFC Benchmark Results", "",
             "| Model | Task | Split | Params | N | Exact | Wilson 95% CI | Tok Acc | Mean Passes | Overlap |",
             "|---|---|---|---:|---:|---:|---|---:|---:|---:|"]
    groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in rows:
        ci, mp = r.get("wilson_95") or [0.0, 0.0], f"{r['mean_passes']:.2f}" if r.get("mean_passes") is not None else "-"
        lines.append(
            f"| {r.get('model', '?')} | {r.get('task', '?')} | {r.get('split', '?')} | {int(r.get('params', 0)):,} | "
            f"{int(r.get('n_examples', 0))} | {100 * float(r['exact_match']):.2f}% | "
            f"[{100 * ci[0]:.2f}%, {100 * ci[1]:.2f}%] | {100 * float(r.get('token_acc', 0)):.2f}% | {mp} | {r.get('overlap_count', '-')} |"
        )
        groups[(str(r.get("model", "?")), str(r.get("task", "?")), str(r.get("split", "?")))].append(float(r["exact_match"]))
    hop_rows = [r for r in rows if r.get('by_hop')]
    if hop_rows:
        lines.extend(['', '## Chase exact by hop', '', '| Model | Split | Hops | Correct / queries | Exact | Gain (pp) |',
                      '|---|---|---:|---:|---:|---:|'])
        for r in hop_rows:
            for h, v in sorted(r['by_hop'].items(), key=lambda item: int(item[0])):
                lines.append(f"| {r.get('model', '?')} | {r.get('split', '?')} | {h} | {v['exact_count']} / {v['n']} | "
                             f"{100*v['exact']:.2f}% | {v['gain_pp']:+.2f} |")
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    if multi:
        lines.extend(["", "## Multi-Seed Summary", "", "| Model | Task | Split | Seeds | Exact (mean +/- std) |", "|---|---|---|---:|---:|"])
        for (m, t, sp), vals in sorted(multi.items()):
            arr = np.asarray(vals, dtype=np.float64)
            lines.append(f"| {m} | {t} | {sp} | {len(vals)} | {100 * arr.mean():.2f}% +/- {100 * arr.std(ddof=1):.2f}% |")
    return "\n".join(lines) + "\n"


def _encode_png_rgb(w: int, h: int, rgb: bytearray) -> bytes:
    chunk = lambda tag, data: struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(rgb[y * w * 3 : (y + 1) * w * 3]) for y in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def _draw_line(rgb: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int], dashed: bool = False) -> None:
    steps, cb = max(abs(x1 - x0), abs(y1 - y0), 1), bytes(col)
    for i in range(steps + 1):
        if dashed and (i // 6) % 2:
            continue
        x, y = int(round(x0 + (x1 - x0) * i / steps)), int(round(y0 + (y1 - y0) * i / steps))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if 0 <= x + dx < w and 0 <= y + dy < h:
                    o = ((y + dy) * w + (x + dx)) * 3
                    rgb[o : o + 3] = cb


def render_passes_png(records: list[dict], out_path: Path | str) -> Path:
    """Plot exact-match accuracy vs passes to PNG (matplotlib if installed, else pure-Python PNG)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    looped, flat = [r for r in records if r.get("accuracy_by_pass")], [r for r in records if not r.get("accuracy_by_pass")]
    max_pass = max((len(r["accuracy_by_pass"]) for r in looped), default=1)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=120)
        for r in looped:
            ax.plot([p["pass"] for p in r["accuracy_by_pass"]], [p["exact_match"] for p in r["accuracy_by_pass"]],
                    marker="o", label=f"{r.get('model')} ({r.get('task')}/{r.get('split')})")
        for r in flat:
            ax.axhline(r["exact_match"], linestyle="--", label=f"{r.get('model')} ({r.get('task')}/{r.get('split')})")
        ax.set(xlabel="Passes", ylabel="Exact Match", ylim=(-0.02, 1.02), title="Accuracy vs Passes")
        ax.grid(True, alpha=0.3)
        if looped or flat:
            ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out); plt.close(fig)
        return out
    except ImportError:
        pass

    w, h, rgb = 640, 400, bytearray([255] * (640 * 400 * 3))
    l, r_x, t_y, b_y = 60, w - 30, 30, h - 50
    pw, ph = r_x - l, b_y - t_y
    for i in range(5):
        _draw_line(rgb, w, h, l, t_y + int(ph * i / 4), r_x, t_y + int(ph * i / 4), (225, 225, 225))
    _draw_line(rgb, w, h, l, t_y, l, b_y, (40, 40, 40)); _draw_line(rgb, w, h, l, b_y, r_x, b_y, (40, 40, 40))
    to_xy = lambda pv, a: (l + (int(pw * (pv - 1) / max(max_pass - 1, 1)) if max_pass > 1 else pw // 2), b_y - int(ph * min(max(a, 0.0), 1.0)))
    for idx, rec in enumerate(looped):
        col, pts = PALETTE[idx % len(PALETTE)], [to_xy(p["pass"], float(p["exact_match"])) for p in rec["accuracy_by_pass"]]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            _draw_line(rgb, w, h, x0, y0, x1, y1, col)
        for px, py in pts:
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if 0 <= px + dx < w and 0 <= py + dy < h:
                        o = ((py + dy) * w + (px + dx)) * 3
                        rgb[o : o + 3] = bytes(col)
    for idx, rec in enumerate(flat):
        _, y = to_xy(1, float(rec["exact_match"]))
        _draw_line(rgb, w, h, l, y, r_x, y, PALETTE[(len(looped) + idx) % len(PALETTE)], dashed=True)
    out.write_bytes(_encode_png_rgb(w, h, rgb))
    return out


def _default_vocab_and_tasks():
    if __package__:
        from . import tasks as T, vocab as V
    else:
        import tasks as T, vocab as V
    return V, T


def cmd_train_baseline(a: argparse.Namespace, *, vocab: Any = None, tasks_mod: Any = None) -> dict:
    with CheckpointTimer(a.checkpoint_every_sec) as timer:
        return _train_baseline(a, vocab, tasks_mod, timer)


def _train_baseline(a, vocab, tasks_mod, timer):
    if vocab is None or tasks_mod is None:
        v_def, t_def = _default_vocab_and_tasks()
        vocab, tasks_mod = vocab or v_def, tasks_mod or t_def
    if not (a.task or a.tasks or a.curriculum or a.task_weights or a.isa_mix is not None):
        raise ValueError('train-baseline needs --task, --tasks or an explicit mixture recipe')
    names = mixture.task_names(a, tasks_mod)
    task = names[0] if len(names) == 1 else None
    rng = np.random.default_rng(a.seed)
    digest = hashlib.sha256(json.dumps(list(vocab.VOCAB), ensure_ascii=False).encode()).hexdigest()
    mixed = not a.task or len(a.task) != 1 or any(v is not None for v in (
        a.task_weights, a.curriculum, a.isa_mix, a.isa_ops, a.isa_registers, a.isa_length, a.isa_steps, a.isa_ramp_updates, a.isa_mode))
    extra = {}
    if mixed:
        max_len = a.max_len = 128 if a.max_len is None else a.max_len  # same default cap as lfc train
        spec = mixture.recipe(a, names, baseline=True)
        source = mixture.Source(vocab, tasks_mod, a.sudoku_cache, 'train')
        extra = dict(train_streams=[spec], vocab_sha256=digest)
        stream = None

        def batch_fn(step):
            nonlocal stream
            if stream is None:  # first fetch AFTER TrainingImage restores the RNG and the update index
                stream = mixture.batches(source, spec, rng=rng, start=step)
            return next(stream)
    else:
        # Original single-task baseline stream, including Sudoku split, canvas cap and RNG draws.
        if task == 'sudoku':
            make_fn = S.SudokuDataset.from_cache(a.sudoku_cache, split='train', vocab=vocab).make_batch
            max_len = a.max_len or S.BOARD_CELLS
        else:
            raw_fn = partial(tasks_mod.make_batch, task)
            make_fn = partial(raw_fn, split='train') if 'split' in inspect.signature(raw_fn).parameters else raw_fn
            max_len = a.max_len or max(64, _split_bin_cap(tasks_mod, task, 'train') or 64)

        def batch_fn(_step):
            return make_fn(a.batch_size, rng=rng, max_len=max_len)

    torch.manual_seed(a.seed)
    model = B.build_baseline(a.model, vocab_size=vocab.size(), pad=vocab.PAD, mask=vocab.MASK, params_target=a.params_target,
                             depth=a.depth, passes=a.passes, mlp_mult=a.mlp_mult, heads=a.heads, pos_max_index=a.pos_max_index)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = B.train_baseline(
        model, batch_fn, steps=a.steps, lr=a.lr, weight_decay=a.weight_decay, answer_only=mixed,
        device=a.device, log_every=a.log_every, metrics_path=out_dir / "metrics.jsonl", ckpt_dir=out_dir, save_every=a.save_every,
        extra_meta=dict(task=task, seed=a.seed, batch_size=a.batch_size, max_len=max_len, params_target=a.params_target, **extra),
        data_rng=rng, timer=timer, resume=a.resume,
        data_header=dict(vocab_sha256=digest, sudoku_cache=str(Path(a.sudoku_cache).expanduser().resolve()) if 'sudoku' in names else None),
    )
    return {"checkpoint": str(out_dir / "checkpoint.safetensors"), "metrics": str(out_dir / "metrics.jsonl"),
            "model": a.model, "params": B.count_params(model), "last": history[-1] if history else {}}


def cmd_eval(a: argparse.Namespace, *, vocab: Any = None, tasks_mod: Any = None) -> dict:
    model, info = load_any_checkpoint(a.ckpt, device=a.device)
    extra = info.get("extra") or {}
    task = a.task or extra.get("task")
    if not task:
        raise ValueError("--task is required when checkpoint metadata has no task")
    if vocab is None or (task != "sudoku" and tasks_mod is None):
        v_def, t_def = _default_vocab_and_tasks()
        vocab, tasks_mod = vocab or v_def, tasks_mod or t_def
    n_examples = a.n_examples if a.n_examples is not None else (1000 if a.split == "val" else 5000)
    dedup_n = a.dedup_train_n if a.split in ("test", "ood") else 0
    if dedup_n > 0 and extra.get('train_streams'):
        raise ValueError('bench eval single-task dedup cannot replay a mixed baseline; use gate --g1-skills '
                         'for the paired panel, or --dedup-train-n 0 for an undeduplicated diagnostic')
    train_seed = a.train_seed if a.train_seed is not None else int(extra.get("seed", 0))
    train_bs_arg = getattr(a, "train_batch_size", None)
    train_batch_size = train_bs_arg if train_bs_arg is not None else int(extra.get("batch_size", a.batch_size))

    if task == "sudoku":
        if a.sudoku_cache is None:
            raise ValueError("--sudoku-cache is required for task 'sudoku'")
        max_len = a.max_len or int(extra.get("max_len", S.BOARD_CELLS))
        ds = S.SudokuDataset.from_cache(a.sudoku_cache, split=a.split, vocab=vocab)
        finite_eval = list(ds.iter_batches(a.batch_size, max_len=max_len, rng=np.random.default_rng(split_seed(task, a.split))))
        finite_train = (list(S.SudokuDataset.from_cache(a.sudoku_cache, split="train", vocab=vocab)
                             .iter_batches(a.batch_size, max_len=max_len, limit=dedup_n)) if dedup_n > 0 else None)
        batches, overlap, s_seed = collect_split_batches(ds.make_batch, task=task, split=a.split, n_examples=n_examples, batch_size=a.batch_size,
                                                         max_len=max_len, dedup_train_n=dedup_n, finite_batches=finite_eval, finite_train_batches=finite_train)
    else:
        options = {}
        if task == 'isa' and (info['format'] == 'lfc.v1' or extra.get('train_streams')):
            options['isa_config'] = isa.trained_config(model.train_streams)
        make_fn = partial(tasks_mod.make_batch, task, **options)
        if a.split == "ood":
            ood_cap = _check_ood_supported(task, tasks_mod, make_fn, **options)
            max_len = a.max_len if a.max_len is not None else max(OOD_MAX_LEN, ood_cap or 0, int(extra.get("max_len", 0)))
        elif a.max_len is not None:
            max_len = a.max_len
        elif "max_len" in extra:
            max_len = int(extra["max_len"])
        else:
            max_len = max(64, _split_bin_cap(tasks_mod, task, a.split, **options) or 64)
        train_max_len = int(extra["max_len"]) if "max_len" in extra else max_len
        batches, overlap, s_seed = collect_split_batches(make_fn, task=task, split=a.split, n_examples=n_examples,
                                                         batch_size=a.batch_size, max_len=max_len, train_seed=train_seed,
                                                         train_batch_size=train_batch_size, train_max_len=train_max_len,
                                                         dedup_train_n=dedup_n)
    meta_info = {"ckpt": str(a.ckpt), "format": info["format"], "model": info["model"], "params": info["params"],
                 "task": task, "split": a.split, "max_len": max_len, "split_seed": s_seed, "train_seed": train_seed,
                 "train_batch_size": train_batch_size, "dedup_train_n": dedup_n, "overlap_count": overlap}
    res = evaluate_model(model, batches, device=a.device, passes=a.passes, epsilon=a.epsilon, eta=a.eta,
                         eval_temperature=a.eval_temperature, info=meta_info, per_hop=a.per_hop)
    out_path = Path(a.out) if a.out else Path(a.ckpt).parent / f"eval_{a.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def cmd_table(a: argparse.Namespace) -> dict:
    records = collect_eval_records(a.inputs)
    if not records:
        raise ValueError("no valid eval.json files found")
    Path(a.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_md).write_text(render_markdown_table(records), encoding="utf-8")
    return {"records": len(records), "markdown": str(a.out_md), "png": str(render_passes_png(records, a.out_png))}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LFC benchmark harness CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    tr, ev, tb = sub.add_parser("train-baseline"), sub.add_parser("eval"), sub.add_parser("table")
    for cmd in (tr, ev):
        cmd.add_argument("--batch-size", type=int, default=32 if cmd is tr else 64)
        cmd.add_argument("--max-len", type=int, default=None)
        cmd.add_argument("--device", default="cpu")
    ev.add_argument("--sudoku-cache", type=Path, default=None)
    tr.add_argument("--model", choices=["B1", "B2", "B3"], required=True)
    mixture.task_args(tr)
    mixture.train_args(tr)
    tr.add_argument('--isa-mode', choices=('answer',), help='baselines use only the final ISA answer, never trace targets')
    tr.set_defaults(isa_answer_after=None)
    tr.add_argument("--steps", type=int, required=True)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--out-dir", type=Path, required=True)
    tr.add_argument("--params-target", type=int, default=250_000)
    tr.add_argument("--depth", type=int, default=4)
    tr.add_argument("--passes", type=int, default=8)
    tr.add_argument("--mlp-mult", type=int, default=4)
    tr.add_argument("--heads", type=int, default=None)
    tr.add_argument('--pos-max-index', type=int, default=0, help='B2/B3: opt in to LFC segment positions (base: 256)')
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--log-every", type=int, default=10)
    tr.add_argument("--save-every", type=int, default=0)
    resume_args(tr)

    ev.add_argument("--ckpt", type=Path, required=True)
    ev.add_argument("--split", choices=["val", "test", "ood"], required=True)
    ev.add_argument("--task", default=None)
    ev.add_argument("--out", type=Path, default=None)
    ev.add_argument("--n-examples", type=int, default=None)
    ev.add_argument("--train-seed", type=int, default=None)
    ev.add_argument("--train-batch-size", type=int, default=None)
    ev.add_argument("--dedup-train-n", type=int, default=10_000)
    ev.add_argument("--passes", type=int, default=None)
    ev.add_argument('--per-hop', action='store_true', help='chase: exact destination per queried hop count')
    ev.add_argument("--epsilon", type=float, default=1e-3)
    ev.add_argument("--eta", type=float, default=0.5)
    ev.add_argument("--eval-temperature", type=float, default=1., help="LFC readout/feedback T (not used by baselines)")

    tb.add_argument("inputs", nargs="+", type=Path)
    tb.add_argument("--out-md", type=Path, default=Path("results_table.md"))
    tb.add_argument("--out-png", type=Path, default=Path("accuracy_vs_passes.png"))
    return p


def main(argv: list[str] | None = None, *, vocab: Any = None, tasks_mod: Any = None) -> dict:
    a = build_parser().parse_args(argv)
    res = cmd_train_baseline(a, vocab=vocab, tasks_mod=tasks_mod) if a.cmd == "train-baseline" else (
        cmd_eval(a, vocab=vocab, tasks_mod=tasks_mod) if a.cmd == "eval" else cmd_table(a)
    )
    print(json.dumps(res, allow_nan=False))
    return res


if __name__ == "__main__":
    main()
