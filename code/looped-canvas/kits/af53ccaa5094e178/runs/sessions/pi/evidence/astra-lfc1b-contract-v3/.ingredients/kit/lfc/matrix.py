"""LFC phase-4 benchmark matrix planner, collector, and Markdown/PNG reporter.

Calls LFC trainer/measure/merge strictly via CLI (`python -m lfc ...`), never by
importing `model.py` or `trainer.py`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
import shlex
import sys
from typing import Any

if __package__:
    from . import bench as H
else:
    import bench as H

SCHEMA_PLAN, SCHEMA_RESULTS = "lfc.matrix.plan.v1", "lfc.matrix.results.v1"
MODELS, LFC_MODELS = ("LFC", "A1", "B1", "B2", "B3"), ("LFC", "A1")
BENCHMARK_TASKS = (("P0", "copy"), ("P0", "reverse"), ("P1", "add"), ("P2", "mul"),
                   ("P3", "s5"), ("P3", "z60"), ("P4", "chase"), ("P5", "sudoku"))
PRESETS: dict[str, dict[str, int]] = {
    "dev": dict(width=64, heads=4, s1_depth=8, s1_bank=64, s1_mlp_mult=1, s1_steps=20_000,
                k_levels=2, spec_mlp_mult=4, light_slots=1, s2_steps=10_000, m_members=2, s3_steps=5_000, batch_size=32),
    "mvp": dict(width=256, heads=8, s1_depth=16, s1_bank=128, s1_mlp_mult=1, s1_steps=20_000,
                k_levels=4, spec_mlp_mult=8, light_slots=1, s2_steps=10_000, m_members=2, s3_steps=5_000, batch_size=64),
}
_UNSET = object()


def lfc_merged_params(vocab_size: int, width: int, depth: int, mlp_mult: int, *, tied: bool = False) -> int:
    """Analytical parameter count of a merged LFC model (K levels, 1 block/level)."""
    h = mlp_mult * width
    # New-fit defaults: four kind tables with inclusive segment offsets 0..256.
    ends = ((1 if tied else 2) * vocab_size + 4 * 257 + 2) * width
    return ends + depth * (4 * width * width + 5 * width + h * (2 * width + 1))


def _import_sibling(name: str) -> Any:
    try:
        return __import__(f"{__package__}.{name}" if __package__ else name, fromlist=["*"])
    except Exception:
        return None


def _sh(parts: list[Any]) -> str:
    return " ".join(shlex.quote(str(p)) for p in parts)


def _task_max_len(task: str, tasks_mod: Any, sudoku_mod: Any, override: int | None) -> int:
    if override is not None:
        return override
    if task == "sudoku":
        return int(getattr(sudoku_mod, "BOARD_CELLS", 81))
    try:
        return max(64, max(int(v) for v in tasks_mod.bin_lengths(task, split="train").values()))
    except Exception:
        return 64


def _task_ood_max_len(task: str, tasks_mod: Any, sudoku_mod: Any, override: int | None) -> int | None:
    if task == "sudoku":
        return override if override is not None else int(getattr(sudoku_mod, "BOARD_CELLS", 81))
    make_batch = getattr(tasks_mod, "make_batch", None)
    if callable(make_batch) and "split" not in inspect.signature(make_batch).parameters:
        return None
    bin_lengths = getattr(tasks_mod, "bin_lengths", None)
    if not callable(bin_lengths) or "split" not in inspect.signature(bin_lengths).parameters:
        return None
    try:
        ood_bins = bin_lengths(task, split="ood")
    except ValueError:
        return None
    if not ood_bins:
        return None
    ood_cap = max(int(v) for v in ood_bins.values())
    return max(H.OOD_MAX_LEN, ood_cap, override or 0)


def _run_commands(model: str, cfg: dict[str, Any], out_dir: Path, task: str, seed: int,
                  max_len: int, params_target: int, total_steps: int, ood_max_len: int | None) -> tuple[list[str], list[str], dict[str, int]]:
    py, dev, bs, ebs = cfg["python"], cfg["device"], cfg["batch_size"], cfg["eval_batch_size"]
    sc = ["--sudoku-cache", cfg["sudoku_cache"]] if task == "sudoku" and cfg["sudoku_cache"] else []
    ev_cmds = lambda ck: [_sh([py, "-m", "lfc.bench", "eval", "--ckpt", ck, "--task", task, "--split", sp,
                               "--train-seed", seed, "--train-batch-size", bs, "--batch-size", ebs,
                               "--max-len", (ood_max_len if sp == "ood" else max_len), "--device", dev,
                               "--out", out_dir / f"eval_{sp}.json", *sc])
                          for sp in ("val", "test", *(("ood",) if ood_max_len is not None else ()))]
    if model not in LFC_MODELS:
        tr = [py, "-m", "lfc.bench", "train-baseline", "--model", model, "--task", task, "--seed", seed,
              "--steps", total_steps, "--batch-size", bs, "--max-len", max_len, "--params-target", params_target,
              "--depth", cfg["k_levels"], "--passes", cfg["s1_depth"], "--mlp-mult", cfg["spec_mlp_mult"],
              "--lr", cfg["lr"], "--device", dev, "--out-dir", out_dir, *sc]
        return [_sh(["mkdir", "-p", out_dir]), _sh(tr), *ev_cmds(out_dir / "checkpoint.safetensors")], [], {"train": total_steps}
    com = ["--task", task, "--seed", seed, "--device", dev, "--fast", cfg["fast"], "--batch-size", bs, "--max-len", max_len,
           "--lr", cfg["lr"], "--consistency-weight", cfg["consistency_weight"], *(["--cache-dir", cfg["cache_dir"]] if cfg["cache_dir"] else [])]
    mc = ["--task", task, "--seed", seed, "--device", dev, "--batch-size", ebs, "--max-len", max_len,
          "--batches", cfg["measure_batches"], "--epsilon", 0, "--loss-scope", "nonempty-answer"]
    s1_ck, s2_ck, s3_ck, m_ck = (out_dir / f"{n}.safetensors" for n in ("language", "specialist", "interchange", "merged"))
    s1 = [py, "-m", "lfc", "train", "--mode", "language", *com, "--width", cfg["width"], "--heads", cfg["heads"],
          "--tied" if cfg["tied"] else "--no-tied", "--depth", cfg["s1_depth"], "--bank-size", cfg["s1_bank"],
          "--mlp-mult", cfg["s1_mlp_mult"], "--temp-start", 2, "--temp-end", 1, "--steps", cfg["s1_steps"], "--out", s1_ck]
    notes = ([f"A1 unshuffled stage-1 base uses {cfg['a1_stage1_flag']!r} in `lfc train`"]
             if model == "A1" and (s1.extend(shlex.split(cfg["a1_stage1_flag"])) or True) else [])
    s2 = [py, "-m", "lfc", "train", "--mode", "specialist", "--init", s1_ck, *com, "--depth", cfg["k_levels"],
          "--mlp-mult", cfg["spec_mlp_mult"], "--light-slots", cfg["light_slots"], "--p-start", 1, "--p-end", 0, "--steps", cfg["s2_steps"], "--out", s2_ck]
    s3 = [py, "-m", "lfc", "train", "--mode", "interchange", "--init", s2_ck, *com, "--bank-size", cfg["m_members"], "--steps", cfg["s3_steps"], "--out", s3_ck]
    rd = lambda cmd, fn: f"{_sh(cmd)} > {shlex.quote(str(out_dir / fn))}"
    cmds = [_sh(["mkdir", "-p", out_dir]), rd(s1, "train_language.jsonl"), rd(s2, "train_specialist.jsonl"),
            rd([py, "-m", "lfc", "measure", "--checkpoint", s2_ck, *mc, "--light-p", 1], "measure_specialist.json"),
            rd(s3, "train_interchange.jsonl"), rd([py, "-m", "lfc", "measure", "--checkpoint", s3_ck, *mc], "measure_interchange.json"),
            rd([py, "-m", "lfc", "merge", "--checkpoint", s3_ck, "--out", m_ck, *mc], "merge.json"),
            rd([py, "-m", "lfc", "measure", "--checkpoint", m_ck, *mc], "measure_merged.json"), *ev_cmds(m_ck)]
    return cmds, notes, {"language": cfg["s1_steps"], "specialist": cfg["s2_steps"], "interchange": cfg["s3_steps"]}


def build_plan(cfg: dict[str, Any], *, vocab: Any = _UNSET, tasks_mod: Any = _UNSET, sudoku_mod: Any = _UNSET) -> list[dict[str, Any]]:
    """Build JSONL plan rows (planned runs + skipped-task notes) for the benchmark matrix."""
    vocab = _import_sibling("vocab") if vocab is _UNSET else vocab
    tasks_mod = _import_sibling("tasks") if tasks_mod is _UNSET else tasks_mod
    sudoku_mod = _import_sibling("sudoku") if sudoku_mod is _UNSET else sudoku_mod
    v_sz = int(vocab.size()) if vocab is not None and hasattr(vocab, "size") else int(cfg.get("vocab_size", 466))
    avail = set(getattr(tasks_mod, "TASKS", ())) if tasks_mod is not None else set()
    p_tgt = lfc_merged_params(v_sz, cfg["width"], cfg["k_levels"], cfg["spec_mlp_mult"], tied=cfg["tied"])
    tot_steps = cfg["s1_steps"] + cfg["s2_steps"] + cfg["s3_steps"]
    out_root, rows = Path(cfg["out_root"]), []
    skip = lambda p, t, m, n: rows.append({"schema": SCHEMA_PLAN, "status": "skipped", "problem": p, "task": t, "model": m, "note": n})
    for prob, task in BENCHMARK_TASKS:
        if task == "sudoku" and (sudoku_mod is None or not cfg["sudoku_cache"]):
            skip(prob, task, "ALL", "skipped: " + ("lfc.sudoku loader is missing" if sudoku_mod is None else "--sudoku-cache not set for P5 sudoku"))
            continue
        if task != "sudoku" and task not in avail:
            skip(prob, task, "ALL", f"skipped: task generator {task!r} missing from lfc.tasks.TASKS")
            continue
        ml = _task_max_len(task, tasks_mod, sudoku_mod, cfg["max_len"])
        ood_ml = _task_ood_max_len(task, tasks_mod, sudoku_mod, cfg["max_len"])
        eval_ood = ood_ml is not None
        for model in cfg["models"]:
            if task == "sudoku" and model in LFC_MODELS and "sudoku" not in avail:
                skip(prob, task, model, "skipped: 'sudoku' not exposed in lfc.tasks.TASKS for `python -m lfc train`")
                continue
            for seed in cfg["seeds"]:
                od = out_root / task / model / f"seed{seed}"
                cmds, notes, stages = _run_commands(model, cfg, od, task, seed, ml, p_tgt, tot_steps, ood_ml)
                rows.append({"schema": SCHEMA_PLAN, "status": "planned", "run_id": f"{task}__{model}__seed{seed}", "problem": prob,
                             "task": task, "model": model, "seed": seed, "out_dir": str(od), "params_target": p_tgt,
                             "budget_updates": tot_steps, "batch_size": cfg["batch_size"], "budget_examples": tot_steps * cfg["batch_size"],
                             "stage_updates": stages, "max_len": ml, "ood_max_len": ood_ml, "device": cfg["device"],
                             "fast": cfg["fast"] if model in LFC_MODELS else "autocast", "ood_eval": eval_ood,
                             "command": " && ".join(cmds), "commands": cmds, "notes": notes})
    return rows


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    for chunk in ((text, *reversed(text.splitlines())) if text else ()):
        try:
            if isinstance(obj := json.loads(chunk.strip()), dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _parse_run_dir(out_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any], float | None]:
    evals: dict[str, dict[str, Any]] = {}
    lfc_m: dict[str, Any] = {"light_gap": None, "within_level_gaps": {}, "cross_level_gaps": {},
                             "merge_delta": None, "effective_rank_per_pass": None, "stages": {}}
    meta: dict[str, Any] = {}
    unwrap = lambda d: next((d[k] for k in ("report", "metrics", "measure") if isinstance(d.get(k), dict)), d)
    if out_dir.is_dir():
        for fp in sorted(out_dir.glob("eval*.json")):
            if (d := _load_json(fp)) and "exact_match" in d:
                sp = str(d.get("split") or ("ood" if "ood" in fp.stem else ("val" if "val" in fp.stem else "test")))
                if "wilson_95" not in d and "exact_count" in d and "n_examples" in d:
                    d["wilson_95"] = list(H.wilson_ci(int(d["exact_count"]), int(d["n_examples"])))
                d.setdefault("_source", str(fp)); evals[sp] = d
        sr: dict[str, list[float]] = {}
        for fp in sorted(out_dir.glob("measure*.json*")):
            if (raw := _load_json(fp)):
                d, st = unwrap(raw), fp.stem.removeprefix("measure_").removeprefix("measure") or "default"
                lfc_m["stages"][st] = d
                if lfc_m["light_gap"] is None and d.get("light_gap") is not None:
                    lfc_m["light_gap"] = float(d["light_gap"])
                for gk in ("within_level_gaps", "cross_level_gaps"):
                    if not lfc_m[gk] and isinstance(d.get(gk), dict) and d[gk]:
                        lfc_m[gk] = {k: float(v) for k, v in d[gk].items()}
                if isinstance(d.get("per_pass"), list) and (rks := [float(p["effective_rank"]) for p in d["per_pass"] if p.get("effective_rank") is not None]):
                    sr[st] = rks
                if lfc_m["merge_delta"] is None and isinstance(d.get("merge_delta"), dict):
                    lfc_m["merge_delta"] = d["merge_delta"]
        lfc_m["effective_rank_per_pass"] = next((sr[k] for k in ("merged", "interchange", "specialist", "default", "language", *sr) if k in sr), None)
        for fp in sorted(out_dir.glob("merge*.json*")):
            if (raw := _load_json(fp)) and (("loss_change" in (d := unwrap(raw))) or ("before" in d and "after" in d)):
                md, b, a = dict(d), d.get("before"), d.get("after")
                if "exact_change" not in md and isinstance(b, dict) and isinstance(a, dict) and b.get("answer_exact") is not None and a.get("answer_exact") is not None:
                    md["exact_change"] = float(a["answer_exact"]) - float(b["answer_exact"])
                lfc_m["merge_delta"] = md; break
        for nm in ("run_meta.json", "meta.json", "cost.json"):
            meta.update(_load_json(out_dir / nm) or {})
    el = meta.get("wall_s", meta.get("elapsed_s"))
    if el is None and out_dir.is_dir():
        vals = [float(r["elapsed_s"]) for pat in ("metrics.jsonl", "train_*.jsonl") for fp in sorted(out_dir.glob(pat)) if (r := _load_json(fp)) and r.get("elapsed_s") is not None]
        el = sum(vals) if vals else None
    gpu_h = float(meta["gpu_hours"]) if meta.get("gpu_hours") is not None else (float(el) / 3600.0 if el is not None else None)
    rate = float(meta["hourly_rate_usd"]) if meta.get("hourly_rate_usd") is not None else None
    usd = float(meta["cost_usd"]) if meta.get("cost_usd") is not None else (gpu_h * rate if gpu_h is not None and rate is not None else None)
    flops = meta.get("flops_per_sample") or next((evals[s]["flops_per_sample"] for s in ("test", "val", "ood") if s in evals and evals[s].get("flops_per_sample") is not None), None)
    return evals, lfc_m, {"gpu_hours": gpu_h, "cost_usd": usd, "hourly_rate_usd": rate, "host": meta.get("host"), "elapsed_s": float(el) if el is not None else None}, (float(flops) if flops is not None else None)


def collect_results(*, plan_path: Path | None = None, roots: list[Path] | None = None) -> dict[str, Any]:
    """Walk planned and/or discovered run dirs and collect evals, LFC measures, and cost."""
    planned, skipped, seen = [], [], set()
    if plan_path is not None:
        for line in Path(plan_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                (skipped if row.get("status") == "skipped" else planned).append(row)
                if row.get("status") != "skipped":
                    seen.add(Path(row["out_dir"]).resolve())
    pmap = {t: p for p, t in BENCHMARK_TASKS}
    for root in (roots or []):
        if not (r := Path(root)).is_dir():
            continue
        cands = {fp.parent.resolve() for pat in ("eval*.json", "measure*.json*", "merge*.json*", "run_meta.json") for fp in r.rglob(pat)}
        for d in sorted(cands - seen):
            seen.add(d)
            meta = _load_json(d / "run_meta.json") or _load_json(d / "meta.json") or {}
            ev0 = next((x for fp in sorted(d.glob("eval*.json")) if (x := _load_json(fp))), {})
            st = d.parts[-1].removeprefix("seed") if d.parts and d.parts[-1].startswith("seed") else ""
            seed = int(meta.get("seed", ev0.get("train_seed", int(st) if st.isdigit() else 0)))
            model = str(meta.get("model") or (d.parts[-2] if len(d.parts) >= 2 else ev0.get("model", "unknown")))
            task = str(meta.get("task") or ev0.get("task") or (d.parts[-3] if len(d.parts) >= 3 else "unknown"))
            planned.append({"run_id": f"{task}__{model}__seed{seed}", "problem": pmap.get(task, "?"), "task": task, "model": model,
                            "seed": seed, "out_dir": str(d), "params_target": meta.get("params_target"),
                            "budget_updates": meta.get("budget_updates"), "batch_size": meta.get("batch_size")})
    runs = []
    for e in planned:
        evals, lfc_m, cost, flops = _parse_run_dir(Path(e["out_dir"]))
        has_m = any(lfc_m[k] for k in ("light_gap", "within_level_gaps", "cross_level_gaps", "merge_delta", "effective_rank_per_pass"))
        status = "complete" if "test" in evals else ("partial" if (evals or has_m) else "missing")
        params = next((int(ev["params"]) for ev in evals.values() if ev.get("params") is not None), e.get("params_target"))
        runs.append({**{k: e.get(k) for k in ("run_id", "task", "model", "params_target", "budget_updates", "batch_size")},
                     "problem": e.get("problem", "?"), "seed": int(e["seed"]), "out_dir": str(e["out_dir"]),
                     "status": status, "params": params, "evals": evals, "lfc_measures": lfc_m, "cost": cost, "flops_per_sample": flops})
    tasks = [t for _, t in BENCHMARK_TASKS if any(r["task"] == t for r in runs) or any(s.get("task") == t for s in skipped)]
    tasks.extend(sorted({r["task"] for r in runs} - set(tasks)))
    models = [m for m in MODELS if any(r["model"] == m for r in runs)] + sorted({r["model"] for r in runs} - set(MODELS))
    return {"schema": SCHEMA_RESULTS, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_path": str(plan_path) if plan_path else None, "tasks": tasks, "models": models,
            "seeds": sorted({r["seed"] for r in runs}), "skipped": skipped, "runs": runs}


def _fmt_ms(vals: list[float], *, pct: bool = False, fmt: str = ".3f") -> str:
    if not vals:
        return "MISSING"
    m = sum(vals) / len(vals)
    s, sf = (math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) if len(vals) >= 2 else None), fmt.lstrip("+")
    return (f"{100 * m:.2f}% ± {100 * s:.2f}%" if s is not None else f"{100 * m:.2f}% ± n/a") if pct else (
        f"{m:{fmt}} ± {s:{sf}}" if s is not None else f"{m:{fmt}} ± n/a")


def _fmt_flops(val: float | None) -> str:
    if val is None:
        return "-"
    return next((f"{val / s:.2f}{u}" for u, s in (("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)) if val >= s), f"{val:.1f}")


def _plot_records(task: str, split: str, models: list[str], by_tm: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    recs = []
    for m in models:
        if not (runs := [r for r in by_tm.get((task, m), []) if split in r.get("evals", {})]):
            continue
        if (curves := [r["evals"][split]["accuracy_by_pass"] for r in runs if r["evals"][split].get("accuracy_by_pass")]):
            avg = [{"pass": i + 1, "exact_match": sum(float(c[i]["exact_match"]) for c in curves if i < len(c))
                    / sum(1 for c in curves if i < len(c))} for i in range(max(len(c) for c in curves))]
            recs.append({"model": m, "task": task, "split": split, "accuracy_by_pass": avg, "exact_match": avg[-1]["exact_match"]})
        else:
            recs.append({"model": m, "task": task, "split": split, "exact_match": sum(float(r["evals"][split]["exact_match"]) for r in runs) / len(runs)})
    return recs


def render_report(results: dict[str, Any], *, out_md: Path, plots_dir: Path | None = None, split: str = "test") -> dict[str, Any]:
    """Write phase-4 Markdown results note section and one accuracy-vs-passes PNG per task."""
    out_md, pdir = Path(out_md), Path(plots_dir) if plots_dir is not None else Path(out_md).parent / "plots"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    rel_plots = Path(pdir.name) if pdir.parent == out_md.parent else pdir
    runs, tasks, models = results.get("runs", []), results.get("tasks", []), results.get("models") or list(MODELS)
    by_tm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        by_tm[(r["task"], r["model"])].append(r)
    n_done, n_part, n_miss = (sum(r.get("status") == st for r in runs) for st in ("complete", "partial", "missing"))
    lines = ["# LFC Phase-4 Benchmark Results", "",
             f"Collected **{len(runs)}** planned runs ({n_done} complete, {n_part} partial, {n_miss} missing); primary split `{split}`.", ""]
    if results.get("skipped"):
        lines.extend(["## Skipped Tasks / Arms", "", "| Problem | Task | Model | Note |", "|---|---|---|---|",
                      *[f"| {s.get('problem', '?')} | {s.get('task', '?')} | {s.get('model', 'ALL')} | {s.get('note', '')} |" for s in results["skipped"]], ""])
    plots: dict[str, str] = {}
    for task in tasks:
        if not (truns := [r for r in runs if r["task"] == task]):
            continue
        has_ood = any("ood" in r.get("evals", {}) for r in truns)
        lines.extend([f"## {truns[0].get('problem', '?')} — `{task}`", "",
                      "| Model | Seeds | Exact (mean ± std) | Per-seed Exact [Wilson 95% CI] | OOD Exact (mean ± std) | Mean Passes | FLOPs / sample |",
                      "|---|---|---|---|---|---:|---:|"])
        for model in models:
            if not (mruns := sorted(by_tm.get((task, model), []), key=lambda x: x["seed"])):
                lines.append(f"| {model} | 0 (MISSING) | MISSING | MISSING | {'MISSING' if has_ood else '-'} | - | - |"); continue
            ok = [r for r in mruns if split in r.get("evals", {})]
            miss_s = [f"s{r['seed']}" for r in mruns if split not in r.get("evals", {})]
            cis = [f"s{r['seed']}: MISSING" if (ev := r.get("evals", {}).get(split)) is None else
                   (lambda ci: f"s{r['seed']}: {100 * float(ev['exact_match']):.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]")(
                       ev.get("wilson_95") or list(H.wilson_ci(int(ev.get("exact_count", 0)), int(ev.get("n_examples", 0)))))
                   for r in mruns]
            ood_v = [float(r["evals"]["ood"]["exact_match"]) for r in mruns if "ood" in r.get("evals", {})]
            mp_v = [float(r["evals"][split]["mean_passes"]) for r in ok if r["evals"][split].get("mean_passes") is not None]
            fl_v = [float(r["flops_per_sample"]) for r in mruns if r.get("flops_per_sample") is not None]
            scol = f"{len(ok)}/{len(mruns)}" + (f" (missing: {', '.join(miss_s)})" if miss_s else "")
            lines.append(f"| {model} | {scol} | {_fmt_ms([float(r['evals'][split]['exact_match']) for r in ok], pct=True)} | "
                         f"{'; '.join(cis)} | {_fmt_ms(ood_v, pct=True) if ood_v else ('MISSING' if has_ood else '-')} | "
                         f"{f'{sum(mp_v) / len(mp_v):.2f}' if mp_v else '-'} | {_fmt_flops(sum(fl_v) / len(fl_v)) if fl_v else '-'} |")
        png = pdir / f"acc_vs_passes_{task}.png"
        H.render_passes_png(_plot_records(task, split, models, by_tm), png); plots[task] = str(png)
        lines.extend(["", f"![{task} accuracy vs passes]({(rel_plots / png.name).as_posix()})", ""])

    lines.extend(["## LFC Measures", "",
                  "| Task | Model | Seeds | Light-Block Gap | Within-Level Swap Gap | Cross-Level Swap Gap | Merge Δ (loss / exact) | Effective Rank / Pass |",
                  "|---|---|---|---|---|---|---|---|"])
    for task in tasks:
        for model in [m for m in models if m in LFC_MODELS]:
            if not (mruns := sorted(by_tm.get((task, model), []), key=lambda x: x["seed"])):
                continue
            lm = [r["lfc_measures"] for r in mruns]
            lg = [float(m["light_gap"]) for m in lm if m.get("light_gap") is not None]
            wg = [sum(m["within_level_gaps"].values()) / len(m["within_level_gaps"]) for m in lm if m.get("within_level_gaps")]
            cg = [sum(m["cross_level_gaps"].values()) / len(m["cross_level_gaps"]) for m in lm if m.get("cross_level_gaps")]
            ml = [float(m["merge_delta"]["loss_change"]) for m in lm if (m.get("merge_delta") or {}).get("loss_change") is not None]
            me = [float(m["merge_delta"]["exact_change"]) for m in lm if (m.get("merge_delta") or {}).get("exact_change") is not None]
            rks = [m["effective_rank_per_pass"] for m in lm if m.get("effective_rank_per_pass")]
            rk_s = ("[" + ", ".join(f"{sum(rk[i] for rk in rks if i < len(rk)) / sum(1 for rk in rks if i < len(rk)):.1f}"
                                    for i in range(max(len(rk) for rk in rks))) + "]") if rks else "MISSING"
            m_s = "MISSING" if not ml and not me else f"{_fmt_ms(ml, fmt='+.4f')} nat / {_fmt_ms(me, pct=True) if me else '-'}"
            n_m = sum(any(m.get(k) for k in ("light_gap", "within_level_gaps", "merge_delta", "effective_rank_per_pass")) for m in lm)
            lines.append(f"| {task} | {model} | {n_m}/{len(mruns)} | {_fmt_ms(lg, fmt='+.4f')} | {_fmt_ms(wg, fmt='+.4f')} | {_fmt_ms(cg, fmt='+.4f')} | {m_s} | {rk_s} |")

    lines.extend(["", "## Cost Summary", "", "| Model | Runs (reported / total) | GPU-h | Cost ($) | Missing Cost Runs |", "|---|---:|---:|---:|---:|"])
    tot = [0.0, 0.0, 0, 0, 0, 0]
    for model in models:
        if not (mruns := [r for r in runs if r["model"] == model]):
            continue
        hs = [float(r["cost"]["gpu_hours"]) for r in mruns if r.get("cost", {}).get("gpu_hours") is not None]
        cs = [float(r["cost"]["cost_usd"]) for r in mruns if r.get("cost", {}).get("cost_usd") is not None]
        mc = len(mruns) - len(hs)
        tot = [t + v for t, v in zip(tot, (sum(hs), sum(cs), len(hs), len(cs), len(mruns), mc))]
        lines.append(f"| {model} | {len(hs)}/{len(mruns)} | {f'{sum(hs):.2f}' if hs else 'MISSING'} | {f'${sum(cs):.2f}' if cs else 'MISSING'} | {mc} |")
    lines.append(f"| **Total** | **{int(tot[2])}/{int(tot[4])}** | **{f'{tot[0]:.2f}' if tot[2] else 'MISSING'}** | **{f'${tot[1]:.2f}' if tot[3] else 'MISSING'}** | **{int(tot[5])}** |")
    if (inc := [r for r in runs if r.get("status") != "complete"]):
        lines.extend(["", "## Missing or Partial Runs", "", "| Run ID | Status | Output Dir |", "|---|---|---|",
                      *[f"| `{r['run_id']}` | {r['status'].upper()} | `{r['out_dir']}` |" for r in inc]])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"markdown": str(out_md), "plots": plots, "runs": len(runs), "complete": n_done, "missing": n_miss, "partial": n_part}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LFC phase-4 benchmark matrix CLI (plan / collect / report)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl, co, rp = sub.add_parser("plan"), sub.add_parser("collect"), sub.add_parser("report")
    for fl, kw in (("--preset", dict(choices=sorted(PRESETS), default="dev")), ("--out-root", dict(type=Path, default=Path("runs/lfc_phase4"))),
                   ("--out", dict(type=Path, default=None)), ("--python", dict(default=sys.executable)), ("--device", dict(default="cuda")),
                   ("--fast", dict(choices=["off", "compile", "graphs"], default="off")), ("--cache-dir", dict(default=None)),
                   ("--sudoku-cache", dict(default=None)), ("--seeds", dict(type=int, nargs="+", default=[1, 2, 3])),
                   ("--models", dict(nargs="+", choices=list(MODELS), default=list(MODELS))), ("--max-len", dict(type=int, default=None)),
                   ("--eval-batch-size", dict(type=int, default=64)), ("--measure-batches", dict(type=int, default=16)),
                   ("--lr", dict(type=float, default=3e-4)), ("--consistency-weight", dict(type=float, default=0.1)),
                   ("--tied", dict(action=argparse.BooleanOptionalAction, default=False)),
                   ("--a1-stage1-flag", dict(default="--unshuffled")),
                   *((f"--{k.replace('_', '-')}", dict(type=int, default=None)) for k in PRESETS["dev"])):
        pl.add_argument(fl, **kw)
    co.add_argument("--plan", type=Path, default=None); co.add_argument("--root", type=Path, action="append", default=[]); co.add_argument("--out", type=Path, required=True)
    rp.add_argument("--results", type=Path, required=True); rp.add_argument("--out-md", type=Path, required=True)
    rp.add_argument("--plots-dir", type=Path, default=None); rp.add_argument("--split", choices=["val", "test", "ood"], default="test")
    return p


def main(argv: list[str] | None = None, *, vocab: Any = _UNSET, tasks_mod: Any = _UNSET, sudoku_mod: Any = _UNSET) -> Any:
    a = build_parser().parse_args(argv)
    if a.cmd == "plan":
        cfg = {**PRESETS[a.preset], **{k: getattr(a, k) for k in PRESETS[a.preset] if getattr(a, k) is not None},
               **{k: (str(getattr(a, k)) if k == "out_root" else getattr(a, k)) for k in vars(a) if k not in (*PRESETS[a.preset], "cmd", "preset", "out")}}
        rows = build_plan(cfg, vocab=vocab, tasks_mod=tasks_mod, sudoku_mod=sudoku_mod)
        body = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
        if a.out is None:
            sys.stdout.write(body)
        else:
            a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(body, encoding="utf-8")
            print(json.dumps({"plan": str(a.out), "planned": sum(r["status"] == "planned" for r in rows), "skipped": sum(r["status"] == "skipped" for r in rows)}))
        return rows
    if a.cmd == "collect":
        if a.plan is None and not a.root:
            raise ValueError("collect requires --plan and/or --root")
        res = collect_results(plan_path=a.plan, roots=a.root)
        a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"results": str(a.out), "runs": len(res["runs"]), "skipped": len(res["skipped"])}))
        return res
    summary = render_report(json.loads(a.results.read_text(encoding="utf-8")), out_md=a.out_md, plots_dir=a.plots_dir, split=a.split)
    print(json.dumps(summary, allow_nan=False))
    return summary


if __name__ == "__main__":
    main()
