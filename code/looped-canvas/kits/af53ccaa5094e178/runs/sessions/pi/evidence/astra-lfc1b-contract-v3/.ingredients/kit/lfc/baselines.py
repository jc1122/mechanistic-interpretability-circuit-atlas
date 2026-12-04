"""Baseline models (B1 skip, B2 untied transformer, B3 looped UT) for LFC v1.

Consumes INTERFACE batches ({tokens, kind, target, meta}) and returns vocabulary
logits [N, L, V] for every slot. Ships checkpoints as safetensors only.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import Tensor, nn
import torch.nn.functional as F

if __package__:
    from .positions import SegmentPositions
    from .resume import TrainingImage
else:
    from positions import SegmentPositions
    from resume import TrainingImage

FORMAT = "lfc.baseline.v1"


@dataclass(frozen=True)
class BaselineConfig:
    model: str  # "B1", "B2", "B3"
    vocab_size: int
    pad: int
    mask: int
    width: int
    heads: int = 1
    depth: int = 4      # K untied blocks for B2
    passes: int = 8     # T passes for B3
    mlp_mult: int = 4
    mlp_hidden: int | None = None
    rope_base: float = 10000.0
    params_target: int = 0
    pos_max_index: int = 0  # opt in to the base's learned input positions

    def fields(self):
        fields = asdict(self)
        if not self.pos_max_index:
            del fields['pos_max_index']  # preserve legacy exports and resume images
        return fields

    def resolved_mlp_hidden(self) -> int:
        return self.mlp_mult * self.width if self.mlp_hidden is None else self.mlp_hidden

    def __post_init__(self) -> None:
        if self.model not in ("B1", "B2", "B3"):
            raise ValueError(f"unknown baseline model: {self.model!r}")
        if self.pos_max_index and (self.model == 'B1' or self.pos_max_index < 256):
            raise ValueError('--pos-max-index needs B2/B3 and an index >= 256 (0 disables)')
        if self.vocab_size < 2 or self.width < 2 or self.width % 2 != 0:
            raise ValueError("vocab_size >= 2 and even width >= 2 required")
        if self.model != "B1" and (self.heads < 1 or self.width % (2 * self.heads) != 0):
            raise ValueError("RoPE requires width divisible by 2 * heads")
        if min(self.depth, self.passes, self.mlp_mult, self.resolved_mlp_hidden()) < 1 or self.rope_base <= 0:
            raise ValueError("depth, passes, mlp_mult, mlp_hidden, and rope_base must be positive")
        if not (0 <= self.pad < self.vocab_size and 0 <= self.mask < self.vocab_size and self.pad != self.mask):
            raise ValueError("invalid PAD/MASK token ids")


def rotary_table(seq_len: int, dim: int, base: float, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    calc = torch.float64 if dtype == torch.float64 else torch.float32
    angles = torch.outer(torch.arange(seq_len, device=device, dtype=calc), base ** (-torch.arange(0, dim, 2, device=device, dtype=calc) / dim))
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def sinusoidal_pass_encoding(passes: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    calc = torch.float64 if dtype == torch.float64 else torch.float32
    half = width // 2
    angles = torch.arange(passes, device=device, dtype=calc)[:, None] * torch.exp(
        torch.arange(half, device=device, dtype=calc) * (-math.log(10000.0) / max(half, 1))
    )[None, :]
    return torch.cat((angles.sin(), angles.cos()), dim=-1).to(dtype) * (width ** -0.5)


class TransformerBlock(nn.Module):
    """Pre-norm bidirectional (non-causal) transformer block with RoPE."""

    def __init__(self, width: int, heads: int, mlp_hidden: int) -> None:
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, width))

    def forward(self, x: Tensor, valid: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        bsz, seq_len, width = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).reshape(bsz, seq_len, 3, self.heads, width // self.heads).unbind(dim=2)
        cos, sin = rope[0][None, :, None, :], rope[1][None, :, None, :]
        q, k = apply_rope(q, cos, sin).transpose(1, 2), apply_rope(k, cos, sin).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=valid[:, None, None, :], is_causal=False)
        x = x + self.out(y.transpose(1, 2).reshape(bsz, seq_len, width))
        return x + self.mlp(self.mlp_norm(x))


def _prepare_inputs(tokens_or_batch: Tensor | dict, kind: Tensor | None, cfg: BaselineConfig, device: torch.device) -> tuple[Tensor, Tensor]:
    if isinstance(tokens_or_batch, dict):
        tokens = torch.as_tensor(tokens_or_batch["tokens"], dtype=torch.long, device=device)
        kind_t = torch.as_tensor(tokens_or_batch["kind"], dtype=torch.int8, device=device)
    else:
        if kind is None:
            raise ValueError("kind tensor is required when passing tokens directly")
        tokens = torch.as_tensor(tokens_or_batch, dtype=torch.long, device=device)
        kind_t = torch.as_tensor(kind, dtype=torch.int8, device=device)
    return tokens.masked_fill(kind_t >= 2, cfg.mask).masked_fill(kind_t == 0, cfg.pad), kind_t


class B1Skip(nn.Module):
    """B1 skip baseline: embedding + RoPE -> LayerNorm -> linear readout, no blocks."""

    is_looped = False

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.width)
        nn.init.normal_(self.embed.weight, std=config.width ** -0.5)
        self.norm = nn.LayerNorm(config.width)
        self.readout = nn.Linear(config.width, config.vocab_size, bias=False)

    def forward(self, tokens_or_batch: Tensor | dict, kind: Tensor | None = None) -> Tensor:
        inp, _ = _prepare_inputs(tokens_or_batch, kind, self.config, self.embed.weight.device)
        x = self.embed(inp)
        cos, sin = rotary_table(x.size(1), self.config.width, self.config.rope_base, x.device, x.dtype)
        return self.readout(self.norm(apply_rope(x, cos[None, :, :], sin[None, :, :])))


class B2Transformer(nn.Module):
    """B2 standard two-way (non-causal) transformer with K untied blocks."""

    is_looped = False

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.width)
        nn.init.normal_(self.embed.weight, std=config.width ** -0.5)
        h = config.resolved_mlp_hidden()
        self.blocks = nn.ModuleList(TransformerBlock(config.width, config.heads, h) for _ in range(config.depth))
        self.norm = nn.LayerNorm(config.width)
        self.readout = nn.Linear(config.width, config.vocab_size, bias=False)
        self.pos = SegmentPositions(config.pos_max_index, config.width) if config.pos_max_index else None

    def forward(self, tokens_or_batch: Tensor | dict, kind: Tensor | None = None, *, bypass=False) -> Tensor:
        inp, kind = _prepare_inputs(tokens_or_batch, kind, self.config, self.embed.weight.device)
        x = self.embed(inp)
        if self.pos is not None:
            x = x + self.pos.at(kind)
        if not bypass:
            valid = kind != 0
            rope = rotary_table(x.size(1), self.config.width // self.config.heads, self.config.rope_base, x.device, x.dtype)
            for block in self.blocks:
                x = block(x, valid, rope)
        return self.readout(self.norm(x))


class B3Looped(nn.Module):
    """B3 Universal-Transformer-style shared block looped for T passes with draft self-conditioning."""

    is_looped = True

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.width)
        nn.init.normal_(self.embed.weight, std=config.width ** -0.5)
        self.block = TransformerBlock(config.width, config.heads, config.resolved_mlp_hidden())
        self.draft_proj = nn.Linear(config.width, config.width, bias=False)
        nn.init.normal_(self.draft_proj.weight, std=0.02)
        self.norm = nn.LayerNorm(config.width)
        self.readout = nn.Linear(config.width, config.vocab_size, bias=False)
        self.pos = SegmentPositions(config.pos_max_index, config.width) if config.pos_max_index else None

    def forward_passes(self, tokens_or_batch: Tensor | dict, kind: Tensor | None = None, *, passes: int | None = None, bypass=False) -> list[Tensor]:
        inp, kind = _prepare_inputs(tokens_or_batch, kind, self.config, self.embed.weight.device)
        valid, writable = kind != 0, kind >= 2
        t_steps = self.config.passes if passes is None else passes
        if t_steps < 1:
            raise ValueError("passes must be >= 1")
        x0 = self.embed(inp)
        if self.pos is not None:
            x0 = x0 + self.pos.at(kind)
        rope = rotary_table(x0.size(1), self.config.width // self.config.heads, self.config.rope_base, x0.device, x0.dtype)
        pass_enc = sinusoidal_pass_encoding(t_steps, self.config.width, x0.device, x0.dtype)
        w_mask = writable.unsqueeze(-1)
        h, draft, outputs = x0, None, []
        for t in range(t_steps):
            u = torch.where(w_mask, (x0 if draft is None else h + self.draft_proj(draft)) + pass_enc[t], x0)
            h = torch.where(w_mask, u if bypass else self.block(u, valid, rope), x0)
            logits = self.readout(self.norm(h))
            outputs.append(logits)
            if t + 1 < t_steps:
                draft = F.softmax(logits.detach().float(), dim=-1).to(x0.dtype) @ self.embed.weight
        return outputs

    def forward(self, tokens_or_batch: Tensor | dict, kind: Tensor | None = None, *, passes: int | None = None, return_all_passes: bool = False) -> Tensor | list[Tensor]:
        outputs = self.forward_passes(tokens_or_batch, kind, passes=passes)
        return outputs if return_all_passes else outputs[-1]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def analytical_params(model: str, width: int, vocab_size: int, depth: int = 4, mlp_mult: int = 4,
                      mlp_hidden: int | None = None, pos_max_index: int = 0) -> int:
    ends = (2 * vocab_size + 2 + (4 * (pos_max_index + 1) if pos_max_index else 0)) * width
    if model == "B1":
        return ends
    h = mlp_mult * width if mlp_hidden is None else mlp_hidden
    per_block = 4 * width * width + 5 * width + h * (2 * width + 1)
    if model == "B2":
        return ends + depth * per_block
    if model == "B3":
        return ends + per_block + width * width
    raise ValueError(f"unknown baseline model: {model!r}")


def _pick_heads(width: int) -> int:
    half = width // 2
    divisors = [h for h in range(1, min(half, 16) + 1) if half % h == 0]
    target = max(1, round(width / 32))
    return min(divisors, key=lambda h: (abs(h - target), -h))


def match_width(
    model: str, params_target: int, vocab_size: int, *, depth: int = 4, mlp_mult: int = 4, heads: int | None = None,
    pos_max_index: int = 0,
) -> tuple[int, int, int | None]:
    """Choose (width, heads, mlp_hidden) matching params_target within tight tolerance."""
    if params_target < 1:
        raise ValueError("params_target must be positive")
    if model == "B1":
        d_lo = max(2, int((params_target / (2 * vocab_size + 2)) // 2) * 2)
        cands = range(max(2, d_lo - 4), d_lo + 8, 2)
        return min(cands, key=lambda d: abs(analytical_params("B1", d, vocab_size) - params_target)), 1, None
    if model == "B2":
        a, b, n_blk = depth * (4 + 2 * mlp_mult), 2 * vocab_size + 2 + depth * (mlp_mult + 5), depth
    elif model == "B3":
        a, b, n_blk = 5 + 2 * mlp_mult, 2 * vocab_size + mlp_mult + 7, 1
    else:
        raise ValueError(f"unknown baseline model: {model!r}")

    def params(d, h=None):
        return analytical_params(model, d, vocab_size, depth, mlp_mult, h, pos_max_index)

    b += 4 * (pos_max_index + 1) if pos_max_index else 0
    d_star = (-b + math.sqrt(b * b + 4 * a * params_target)) / (2 * a)
    step = 2 * heads if heads is not None else 2
    d_center = max(step, int(round(d_star / step)) * step)
    cands = list(range(max(step, d_center - 8 * step), d_center + 8 * step + 1, step))
    err = lambda d: abs(params(d) - params_target) / params_target
    if heads is not None:
        best_d, res_heads = min(cands, key=err), heads
    else:
        good = [d for d in cands if err(d) <= 0.025 and _pick_heads(d) >= 2]
        best_d = min(good, key=err) if good else min(cands, key=err)
        res_heads = _pick_heads(best_d)

    # Fine-tune mlp_hidden only if discrete width stepping leaves >2% gap.
    mlp_hidden: int | None = None
    if err(best_d) > 0.02:
        base_p = params(best_d, 0)
        delta_per_h = n_blk * (2 * best_d + 1)
        h_adj = max(best_d, int(round((params_target - base_p) / delta_per_h)))
        if abs(params(best_d, h_adj) - params_target) < abs(params(best_d) - params_target):
            mlp_hidden = h_adj
    return best_d, res_heads, mlp_hidden


def _instantiate(cfg: BaselineConfig) -> B1Skip | B2Transformer | B3Looped:
    return {"B1": B1Skip, "B2": B2Transformer, "B3": B3Looped}[cfg.model](cfg)


def build_baseline(
    model: str, *, vocab_size: int, pad: int, mask: int, params_target: int,
    depth: int = 4, passes: int = 8, mlp_mult: int = 4, heads: int | None = None, rope_base: float = 10000.0,
    pos_max_index: int = 0,
) -> B1Skip | B2Transformer | B3Looped:
    width, res_heads, mlp_hidden = match_width(model, params_target, vocab_size, depth=depth, mlp_mult=mlp_mult,
                                              heads=heads, pos_max_index=pos_max_index)
    return _instantiate(BaselineConfig(model, vocab_size, pad, mask, width, res_heads, depth, passes, mlp_mult,
                                       mlp_hidden, rope_base, params_target, pos_max_index))


def save_checkpoint(path: Path | str, model: nn.Module, *, extra: dict | None = None) -> Path:
    path = Path(path)
    if path.suffix != ".safetensors":
        raise ValueError("checkpoint path must end with .safetensors")
    meta = {"format": FORMAT, "config": json.dumps(model.config.fields()), "params": str(count_params(model))}
    if extra:
        meta["extra"] = json.dumps(extra)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_checkpoint(path: Path | str, *, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"not a baseline checkpoint (format={meta.get('format')!r})")
        model = _instantiate(BaselineConfig(**json.loads(meta["config"])))
        model.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True, assign=True)
        extra = json.loads(meta["extra"]) if "extra" in meta else {}
    return model.to(device).eval(), extra


def bf16_supported(device: str | torch.device) -> bool:
    dev = torch.device(device)
    if dev.type == "cuda":
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if dev.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        return bool(xpu is not None and xpu.is_available() and getattr(xpu, "is_bf16_supported", lambda: True)())
    return False


def cosine_lr(step: int, total_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    warmup = min(max(1, total_steps // 20), 100) if total_steps >= 20 else 0
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(max((step - warmup) / max(1, total_steps - 1 - warmup), 0.0), 1.0)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def compute_ce_loss(model: nn.Module, tokens: Tensor, kind: Tensor, target: Tensor, *, final_only=False) -> tuple[Tensor, Tensor]:
    if not final_only and getattr(model, "is_looped", False):
        pass_logits = model.forward_passes(tokens, kind)
        return torch.stack([F.cross_entropy(lg.float().transpose(1, 2), target, ignore_index=-100) for lg in pass_logits]).mean(), pass_logits[-1]
    logits = model(tokens, kind)
    return F.cross_entropy(logits.float().transpose(1, 2), target, ignore_index=-100), logits


def train_baseline(
    model: nn.Module, batch_fn: Callable[[int], dict], *, steps: int, lr: float = 3e-4, weight_decay: float = 0.01,
    grad_clip: float = 1.0, device: str | torch.device = "cpu", log_every: int = 10,
    metrics_path: Path | str | None = None, ckpt_dir: Path | str | None = None, save_every: int = 0, extra_meta: dict | None = None,
    data_rng=None, data_header: dict | None = None, timer=None, resume: str | None = None, answer_only=False,
) -> list[dict]:
    """Train with plain CE (ignore -100), AdamW, cosine LR, and bf16 autocast where supported."""
    if steps < 1 or lr <= 0:
        raise ValueError("steps must be >= 1 and lr > 0")
    dev = torch.device(device)
    model = model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    use_bf16, history, t0 = bf16_supported(dev), [], time.perf_counter()
    image, start, state = None, 0, {}
    if timer is not None:
        recipe = dict(trainer='baseline', data={**(extra_meta or {}), **(data_header or {})},
                      lr_schedule=dict(name='cosine', steps=steps, peak=lr), weight_decay=weight_decay,
                      grad_clip=grad_clip, bf16=use_bf16, log_every=log_every)
        if answer_only:
            recipe['answer_only'] = True
        image = TrainingImage(ckpt_dir, recipe, model, opt, data_rng)
        start, state = image.restore(resume)
    elif resume:
        raise ValueError('baseline resume requires checkpointing')
    t0 -= state.get('elapsed_s', 0.)
    with ExitStack() as stack:
        mfile = None
        if metrics_path is not None:
            Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
            mfile = stack.enter_context(Path(metrics_path).open('a+' if state else 'w', encoding='utf-8'))
            if state:
                # SIGKILL may leave later records or a partial line past the image.
                mfile.truncate(min(mfile.tell(), state['metrics_pos']))
                mfile.seek(0)
                history.extend(json.loads(line) for line in mfile)

        def save(step):
            if mfile is not None:
                mfile.flush()
                os.fsync(mfile.fileno())
            image.save(step, dict(metrics_pos=mfile.tell() if mfile is not None else 0, elapsed_s=time.perf_counter() - t0))

        completed = stack.enter_context(timer.updates(start, save)) if timer is not None else None
        for step in range(start, steps):
            cur_lr = cosine_lr(step, steps, lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            batch = batch_fn(step)
            tokens = torch.as_tensor(batch["tokens"], dtype=torch.long, device=dev)
            kind = torch.as_tensor(batch["kind"], dtype=torch.int8, device=dev)
            target = torch.as_tensor(batch["target"], dtype=torch.long, device=dev)
            if answer_only:
                target = target.masked_fill(kind != 3, -100)
            final_only = answer_only and batch['meta']['task'] == 'isa'
            opt.zero_grad(set_to_none=True)
            with (torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()):
                loss, logits = compute_ce_loss(model, tokens, kind, target, final_only=final_only)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            if step + 1 == steps or (log_every > 0 and (step + 1) % log_every == 0):
                with torch.no_grad():
                    preds, ans = logits.argmax(dim=-1), (kind == 3) & (target != -100)
                    tok_acc = float((preds[ans] == target[ans]).float().mean().item()) if ans.any() else 0.0
                    exact = float(((preds == target) | ~ans).all(dim=1).float().mean().item())
                rec = {"step": step + 1, "loss": float(loss.detach().item()), "lr": cur_lr, "tok_acc": tok_acc,
                       "exact": exact, "bf16": use_bf16, "elapsed_s": round(time.perf_counter() - t0, 4)}
                history.append(rec)
                if mfile is not None:
                    mfile.write(json.dumps(rec) + "\n")
                    mfile.flush()
            if ckpt_dir is not None and save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < steps:
                save_checkpoint(Path(ckpt_dir) / f"step_{step + 1:06d}.safetensors", model, extra=dict(extra_meta or {}, step=step + 1))
            if completed is not None:
                completed(step + 1)
        if ckpt_dir is not None:
            save_checkpoint(Path(ckpt_dir) / "checkpoint.safetensors", model, extra=dict(extra_meta or {}, step=steps))
    return history
