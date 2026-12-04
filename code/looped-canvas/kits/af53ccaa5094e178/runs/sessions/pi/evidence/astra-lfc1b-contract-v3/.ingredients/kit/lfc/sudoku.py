"""P5 Sudoku-Extreme loader (sapientinc/sudoku-extreme) mapped to INTERFACE batches.

Downloads public train.csv / test.csv to an explicit local cache dir outside the
repository (no token). Maps 81 cells: givens -> fixed input (kind=1), blanks ->
answer slots (kind=3, tokens=MASK, gold in target). Bins difficulty by givens.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator, Sequence
import urllib.request

import numpy as np

REPO_ID = "sapientinc/sudoku-extreme"
SPLIT_FILES = {"train": "train.csv", "test": "test.csv"}
BOARD_CELLS = 81
DEFAULT_VAL_HOLDOUT = 1000
VAL_SPLIT_SEED = 20261129
CSV_PARSE_CHUNK_ROWS = 65_536

_Q_LUT = np.full(256, 255, dtype=np.uint8)
for _d in range(1, 10):
    _Q_LUT[ord("0") + _d] = _d
for _blank in (".", "0", " "):
    _Q_LUT[ord(_blank)] = 0

_A_LUT = np.full(256, 255, dtype=np.uint8)
for _d in range(1, 10):
    _A_LUT[ord("0") + _d] = _d


def _find_repo_root(start: Path) -> Path | None:
    for p in (start.resolve(), *start.resolve().parents):
        if (p / ".git").exists():
            return p
    return None


def validate_cache_dir(cache_dir: Path | str) -> Path:
    """Ensure cache_dir is a local path outside the git repository."""
    path = Path(cache_dir).expanduser().resolve()
    repo_root = _find_repo_root(Path(__file__).parent)
    if repo_root is not None and (path == repo_root or repo_root in path.parents):
        raise ValueError(f"sudoku cache_dir must be outside the repository ({repo_root}), got {path}")
    return path


def givens_bin(n_givens: int) -> str:
    if n_givens <= 21:
        return "givens_17_21"
    if n_givens <= 26:
        return "givens_22_26"
    if n_givens <= 31:
        return "givens_27_31"
    return "givens_32_plus"


def resolve_vocab_ids(vocab: Any) -> tuple[int, int, np.ndarray]:
    """Extract (PAD, MASK, digit_ids[0..9]) from an INTERFACE-compatible vocab object."""
    vlist = list(vocab.VOCAB)
    return int(vocab.PAD), int(vocab.MASK), np.array([vlist.index(str(d)) for d in range(10)], dtype=np.int64)


def ensure_split_csv(split: str, cache_dir: Path | str, *, allow_download: bool = True) -> Path:
    """Return local path to train.csv or test.csv, downloading from HF if missing."""
    if split not in SPLIT_FILES:
        raise ValueError(f"published split must be 'train' or 'test', got {split!r}")
    cdir = validate_cache_dir(cache_dir)
    filename = SPLIT_FILES[split]
    local_path = cdir / filename
    if local_path.is_file():
        return local_path
    if not allow_download:
        raise FileNotFoundError(f"missing local Sudoku CSV {local_path} and download disabled")
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(repo_id=REPO_ID, filename=filename, repo_type="dataset", local_dir=str(cdir), token=False))
    except ImportError:
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{filename}"
        tmp = local_path.with_suffix(".csv.tmp")
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(local_path)
        finally:
            tmp.unlink(missing_ok=True)
        return local_path


def _parse_grid_chunk(q_strs: list[str], a_strs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(q_strs)
    try:
        q_raw = np.frombuffer("".join(q_strs).encode("ascii"), dtype=np.uint8).reshape(n, BOARD_CELLS)
        a_raw = np.frombuffer("".join(a_strs).encode("ascii"), dtype=np.uint8).reshape(n, BOARD_CELLS)
    except UnicodeEncodeError as exc:
        raise ValueError("invalid non-ASCII Sudoku cell character") from exc
    q = _Q_LUT[q_raw]
    a = _A_LUT[a_raw]
    if (q == 255).any() or (a == 255).any():
        raise ValueError("invalid Sudoku cell character")
    if not (q == 0).any(axis=1).all():
        raise ValueError("Sudoku puzzle has no blank cells")
    if ((q != 0) & (q != a)).any():
        raise ValueError("Sudoku given disagrees with answer")
    return q, a


def _iter_csv_chunks(
    csv_path: Path, *, max_rows: int | None = None, chunk_rows: int = CSV_PARSE_CHUNK_ROWS,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            fields = next(reader)
        except StopIteration:
            raise ValueError(f"empty Sudoku CSV {csv_path}") from None
        q_col = "question" if "question" in fields else "puzzle"
        a_col = "answer" if "answer" in fields else "solution"
        if q_col not in fields or a_col not in fields:
            raise ValueError(f"expected question/answer columns in {csv_path}, got {fields}")
        q_idx, a_idx = fields.index(q_col), fields.index(a_col)
        min_cols = max(q_idx, a_idx) + 1

        q_buf: list[str] = []
        a_buf: list[str] = []
        total = 0
        for row in reader:
            if len(row) < min_cols:
                raise ValueError(f"malformed Sudoku CSV row with {len(row)} columns in {csv_path}")
            qs, as_ = row[q_idx].strip(), row[a_idx].strip()
            if len(qs) != BOARD_CELLS or len(as_) != BOARD_CELLS:
                raise ValueError(f"expected 81-char Sudoku grid, got lengths {len(qs)} and {len(as_)}")
            q_buf.append(qs)
            a_buf.append(as_)
            total += 1
            if len(q_buf) >= chunk_rows or (max_rows is not None and total >= max_rows):
                yield _parse_grid_chunk(q_buf, a_buf)
                q_buf.clear()
                a_buf.clear()
                if max_rows is not None and total >= max_rows:
                    return
        if q_buf:
            yield _parse_grid_chunk(q_buf, a_buf)
        if total == 0:
            raise ValueError(f"no puzzles loaded from {csv_path}")


def _cache_paths(csv_path: Path, cdir: Path) -> tuple[Path, Path, Path]:
    stem = csv_path.stem
    return cdir / f"{stem}.questions.npy", cdir / f"{stem}.answers.npy", cdir / f"{stem}.npy.meta.json"


def _csv_fingerprint(csv_path: Path) -> dict[str, Any]:
    st = csv_path.stat()
    return {"csv_name": csv_path.name, "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns), "version": 1}


def _cache_valid(csv_path: Path, q_npy: Path, a_npy: Path, meta_path: Path) -> bool:
    if not (q_npy.is_file() and a_npy.is_file() and meta_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    fp = _csv_fingerprint(csv_path)
    return all(meta.get(k) == v for k, v in fp.items())


def _write_raw_to_npy(raw_f: Any, dst_npy: Path, n_rows: int, cdir: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=cdir, prefix=dst_npy.name + ".", suffix=".tmp.npy", delete=False) as tf:
        tmp_npy = Path(tf.name)
    try:
        mm = np.lib.format.open_memmap(tmp_npy, mode="w+", dtype=np.uint8, shape=(n_rows, BOARD_CELLS))
        raw_f.seek(0)
        offset = 0
        chunk_bytes = CSV_PARSE_CHUNK_ROWS * BOARD_CELLS
        while offset < n_rows:
            buf = raw_f.read(chunk_bytes)
            if not buf:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(-1, BOARD_CELLS)
            mm[offset : offset + arr.shape[0]] = arr
            offset += arr.shape[0]
        if offset != n_rows:
            raise RuntimeError(f"short raw copy: wrote {offset} of {n_rows} rows")
        mm.flush()
        del mm
        os.replace(tmp_npy, dst_npy)
    finally:
        tmp_npy.unlink(missing_ok=True)


def _build_npy_cache(csv_path: Path, cdir: Path) -> tuple[Path, Path]:
    cdir = validate_cache_dir(cdir)
    cdir.mkdir(parents=True, exist_ok=True)
    q_npy, a_npy, meta_path = _cache_paths(csv_path, cdir)
    fp = _csv_fingerprint(csv_path)
    total_rows = 0
    with tempfile.TemporaryFile(dir=cdir) as q_raw, tempfile.TemporaryFile(dir=cdir) as a_raw:
        for q_chunk, a_chunk in _iter_csv_chunks(csv_path):
            q_raw.write(np.ascontiguousarray(q_chunk, dtype=np.uint8).tobytes())
            a_raw.write(np.ascontiguousarray(a_chunk, dtype=np.uint8).tobytes())
            total_rows += int(q_chunk.shape[0])
        _write_raw_to_npy(q_raw, q_npy, total_rows, cdir)
        _write_raw_to_npy(a_raw, a_npy, total_rows, cdir)
    fp["rows"] = total_rows
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cdir, prefix=meta_path.name + ".", suffix=".tmp", delete=False) as mf:
        tmp_meta = Path(mf.name)
        json.dump(fp, mf)
    try:
        os.replace(tmp_meta, meta_path)
    finally:
        tmp_meta.unlink(missing_ok=True)
    return q_npy, a_npy


def load_csv_grids(
    csv_path: Path | str, *, max_rows: int | None = None, cache_dir: Path | str | None = None, use_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (questions, answers) uint8 arrays [N, 81]; 0 denotes blank in questions.

    Uses a vectorized parser and caches full splits as .npy in cache_dir (outside
    the git repository), returning memory-mapped arrays thereafter.
    """
    path = Path(csv_path)
    if max_rows is not None and max_rows < 1:
        raise ValueError(f"max_rows must be >= 1, got {max_rows}")
    if use_cache:
        cdir = validate_cache_dir(cache_dir if cache_dir is not None else path.parent)
        q_npy, a_npy, meta_path = _cache_paths(path, cdir)
        if _cache_valid(path, q_npy, a_npy, meta_path):
            q_mm, a_mm = np.load(q_npy, mmap_mode="r"), np.load(a_npy, mmap_mode="r")
            return (q_mm[:max_rows], a_mm[:max_rows]) if max_rows is not None else (q_mm, a_mm)
        if max_rows is None:
            _build_npy_cache(path, cdir)
            return np.load(q_npy, mmap_mode="r"), np.load(a_npy, mmap_mode="r")
    q_parts, a_parts = [], []
    for qc, ac in _iter_csv_chunks(path, max_rows=max_rows):
        q_parts.append(qc)
        a_parts.append(ac)
    return np.concatenate(q_parts, axis=0), np.concatenate(a_parts, axis=0)


def val_holdout_indices(
    n: int, val_holdout: int = DEFAULT_VAL_HOLDOUT, *, seed: int = VAL_SPLIT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint sorted (train_indices, val_indices) partitioning range(n)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if val_holdout <= 0 or n == 1:
        return np.arange(n, dtype=np.int64), np.empty(0, dtype=np.int64)
    k = min(val_holdout, n // 2)
    rng = np.random.default_rng(seed)
    val_idx = np.sort(rng.choice(n, size=k, replace=False).astype(np.int64))
    mask = np.ones(n, dtype=np.bool_)
    mask[val_idx] = False
    train_idx = np.flatnonzero(mask).astype(np.int64)
    return train_idx, val_idx


def encode_puzzles(
    questions: np.ndarray, answers: np.ndarray, *, vocab: Any,
    max_len: int = BOARD_CELLS, split: str = "train", indices: Sequence[int] | None = None,
) -> dict:
    """Map [N, 81] uint8 Sudoku grids to an INTERFACE batch dict."""
    if max_len < BOARD_CELLS:
        raise ValueError(f"sudoku requires max_len >= {BOARD_CELLS}, got {max_len}")
    if questions.ndim != 2 or questions.shape[1] != BOARD_CELLS or answers.shape != questions.shape:
        raise ValueError(f"expected matching [N, 81] grids, got {questions.shape} and {answers.shape}")
    pad, mask, digit_ids = resolve_vocab_ids(vocab)
    n = questions.shape[0]
    tokens = np.full((n, max_len), pad, dtype=np.int64)
    kind = np.zeros((n, max_len), dtype=np.int8)
    target = np.full((n, max_len), -100, dtype=np.int64)

    is_given = questions > 0
    tokens[:, :BOARD_CELLS] = np.where(is_given, digit_ids[questions], mask)
    kind[:, :BOARD_CELLS] = np.where(is_given, 1, 3).astype(np.int8)
    target[:, :BOARD_CELLS] = np.where(~is_given, digit_ids[answers], -100)

    givens_counts = [int(g) for g in is_given.sum(axis=1).tolist()]
    bins = [givens_bin(g) for g in givens_counts]
    meta: dict[str, Any] = {
        "task": "sudoku", "split": split, "bin": bins[0] if len(set(bins)) == 1 else "mixed",
        "bins": bins, "givens": givens_counts,
    }
    if indices is not None:
        meta["indices"] = [int(i) for i in indices]
    return {"tokens": tokens, "kind": kind, "target": target, "meta": meta}


class SudokuDataset:
    """Memory-mapped Sudoku-Extreme split preserving published train/test separation."""

    def __init__(
        self, questions: np.ndarray, answers: np.ndarray, *, split: str, vocab: Any,
        indices: np.ndarray | None = None,
    ) -> None:
        self._questions, self._answers, self.split, self.vocab = questions, answers, split, vocab
        self._indices = None if indices is None else np.asarray(indices, dtype=np.int64)

    @property
    def questions(self) -> np.ndarray:
        return self._questions if self._indices is None else self._questions[self._indices]

    @property
    def answers(self) -> np.ndarray:
        return self._answers if self._indices is None else self._answers[self._indices]

    @property
    def givens(self) -> np.ndarray:
        n = len(self)
        out = np.empty(n, dtype=np.int32)
        for start in range(0, n, CSV_PARSE_CHUNK_ROWS):
            end = min(start + CSV_PARSE_CHUNK_ROWS, n)
            sub = self._questions[start:end] if self._indices is None else self._questions[self._indices[start:end]]
            out[start:end] = (sub > 0).sum(axis=1)
        return out

    def __len__(self) -> int:
        return int(self._questions.shape[0]) if self._indices is None else int(self._indices.shape[0])

    @classmethod
    def from_cache(
        cls, cache_dir: Path | str, *, split: str, vocab: Any,
        val_holdout: int = DEFAULT_VAL_HOLDOUT, max_rows: int | None = None, allow_download: bool = True,
        val_seed: int = VAL_SPLIT_SEED,
    ) -> "SudokuDataset":
        if split not in ("train", "val", "test", "ood"):
            raise ValueError(f"unknown split {split!r}; expected train|val|test|ood")
        cdir = validate_cache_dir(cache_dir)
        csv_path = ensure_split_csv("train" if split in ("train", "val") else "test", cdir, allow_download=allow_download)
        q, a = load_csv_grids(csv_path, max_rows=max_rows, cache_dir=cdir)
        n = int(q.shape[0])
        indices: np.ndarray | None = None
        if split in ("train", "val"):
            train_idx, val_idx = val_holdout_indices(n, val_holdout=val_holdout, seed=val_seed)
            if split == "train":
                indices = train_idx
            else:
                if len(val_idx) == 0:
                    raise ValueError(f"cannot create non-empty val split from n={n}, val_holdout={val_holdout}")
                indices = val_idx
        elif split == "ood":
            g = np.empty(n, dtype=np.int32)
            for start in range(0, n, CSV_PARSE_CHUNK_ROWS):
                end = min(start + CSV_PARSE_CHUNK_ROWS, n)
                g[start:end] = (q[start:end] > 0).sum(axis=1)
            hard = np.flatnonzero(g <= 21)
            indices = hard if len(hard) > 0 else np.flatnonzero(g == g.min())
        return cls(q, a, split=split, vocab=vocab, indices=indices)

    def make_batch(self, n: int, *, rng: np.random.Generator, max_len: int = BOARD_CELLS) -> dict:
        if n < 1:
            raise ValueError("n must be >= 1")
        pos = rng.integers(0, len(self), size=n)
        row_idx = pos if self._indices is None else self._indices[pos]
        return encode_puzzles(self._questions[row_idx], self._answers[row_idx], vocab=self.vocab, max_len=max_len, split=self.split, indices=pos.tolist())

    def iter_batches(self, batch_size: int, *, max_len: int = BOARD_CELLS, limit: int | None = None, rng: np.random.Generator | None = None):
        order = rng.permutation(len(self)) if rng is not None else np.arange(len(self))
        if limit is not None:
            order = order[:limit]
        for start in range(0, len(order), batch_size):
            pos = order[start : start + batch_size]
            row_idx = pos if self._indices is None else self._indices[pos]
            yield encode_puzzles(self._questions[row_idx], self._answers[row_idx], vocab=self.vocab, max_len=max_len, split=self.split, indices=pos.tolist())
