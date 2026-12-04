# Looped canvas: inference and reproduction

This package reloads the hand-built block described in the [entry](../../entries/looped-canvas.md). It contains no student checkpoint or training state. It is an LFC model, not a Transformers checkpoint. The Python chart is part of the architecture: keep the runtime as well as the tensors.

The **certified stage-1 stack** (entry §5.3) has its own manifest, runtime and check in [`stage1/`](stage1/README.md): `python looped-canvas/stage1/deck.py` from `code/` fetches its five safetensors files from Hugging Face at the pinned revision and reruns the certification parity deck. The commands below concern the 2026-12-02 preview block, whose export is not published.

## Run on CPU

Use the dependency versions in [the recorded environment](evidence/roundtrip.json) (`versions`). Install CPU PyTorch from its CPU distribution, then install the remaining [requirements](requirements.txt) with `python -m pip install -r looped-canvas/requirements.txt` from `code/`. No account or service is required. From the atlas `code/` directory:

```sh
python looped-canvas/load.py
python looped-canvas/test_roundtrip.py
python looped-canvas/reproduce.py
python looped-canvas/render.py --check
```

The first command verifies the weight and runtime hashes and loads the config and strict state dict. For use from Python, with the package directory on the import path:

```python
from load import load_model
model = load_model()                 # CPU, eval mode; no learning or compiler invocation
```

The second command is the export test. It checks all tensor bytes (including integer buffers), names, dtypes, shapes, architecture, sharing and metadata before and after serialising to a **fresh** safetensors archive. It requires the re-exported payload and canonical header to match, not a particular ordering of equivalent header keys.

The third command makes one deterministic public validation problem for each skill, attaches the STATUS slot and starts every writable cell at MASK. It runs the whole clock without sleeping or stopping at DONE. It repeats the same row and clock with the bank bypassed and fails on a wrong normal read **or** a correct bypass read. The seeds share inputs; they do not increase the data sample size. Exactness includes EMPTY answer slots. ED uses the edit-distance companion generator and clock since it has no stock G1 bin. The test only checks answers at two read points; the `done` fields are observations, not a self-repair or quantisation certificate.

## Files and slots

| File | What it selects or records |
|---|---|
| `manifest.json` | Weights, complete config, source runtime and lock, deck and tool hashes. Paths are relative to the manifest. All weight-loading commands also accept `--manifest PATH`. |
| `exports/` | The byte-identical safetensors archive at `weights`. `companions` names any additional certified safetensors members, e.g. a separate veto; it is empty for the preview. |
| `kits/` | `b7643c35317e6b2c/`: the preview's reviewed, versioned `lfc` inference modules, vocabulary and synthetic generators. `af53ccaa5094e178/`: the certified stack's certification runtime, byte for byte, with its own file list. No pickle or custom binary is needed. |
| `stage1/` | The certified stage-1 stack: `stack.json` (members, Hugging Face revision, runtime pins), `deck.py` (the parity check) and its evidence. |
| `deck.json` | Light bin names and paired route seeds. |
| `paper.json` | Named paths and hashes of the article templates and evidence. |
| `evidence/roundtrip.json`, `smoke.json` | Results of running the two public CLI programs on the archive and runtime selected by this manifest. |
| `evidence/observations.json`, `views.json` | Named source reports, hashes, line ranges, excerpts and extraction rules for the article and [study tables](STUDIES.md). |
| `evidence/g1-bins.json`, `flops-bins.json` | Detailed original G1 and compute measurements. |
| `project_reports.py` | Maintainer's extraction from frozen upstream reports; requires the upstream text packet, build receipt and certification pins. See `--help`. |
| `render.py`, `entry.md.in`, `studies.md.in` | Deterministic Markdown generation using the shipped excerpts. Works offline; `--check` does not overwrite files. |

## Preparing a replacement

A maintainer with the original reports supplies one JSON object mapping slot names to paths. The working directory determines relative source paths. `prepare.py --slots S --out B` verifies `weights`, `build`, `kit_receipt` and the `certification` binding (export identity and digests of the matching reports), and assembles the `runtime`, `companions` and `deck` into a fresh B. The runtime can be a complete versioned `lfc/` source tree. No optimiser runs. Use the actual architecture, including any tied scales and veto, never inferred tensor shapes or a retrofit of an unscored part.

When `companions` is nonempty it names safetensors files and maps their tensor names onto registered model state: `{role: {file, prefix, rename?}}`. Their hashes must be in both scored receipts. The release's trusted runtime supplies `lfc.release_codec` with `load(primary, members)`, `save(primary, members, model)` and `construct(primary, members)` (construct the declared architecture from the headers). The smoke test still calls a normal two-input model. Until all the veto state, known answers and architecture pass the same round trip and the full system has its own gate results, it is not a replacement.

Run the CPU check scripts against `B/manifest.json`, recording `roundtrip` and `smoke` JSON in the corresponding slots. The remaining paper inputs are `merge`, `panel`, `join`, `metrics`, `g1_bars`, `g2_bars`, `g1_bins`, `flops_bins`, `ladder`, `ladder_join`, `scratch`, `sidecar`, `toybasin`, `pregrok`, `grok_base`, `grok`, `compound_base`, `compound`, `architecture_note`, `archive_note`, `views`, `article_template` and `annex_template`. Their source basenames and pins for this edition are in the [source map](evidence/observations.json).

Use `snapshot.py --slots S --out packet.json`, then `project_reports.py --packet packet.json --model B/manifest.json --deck B/deck.json --out NEW`. The packet is for the maintainer only; do not ship raw operational reports. Bind the new model bundle to its generated article, annex and evidence. Run `render.py --check` on the combined tree. A change of width or file SHA in isolation is not a conversion. See [the recorded limitations](../../entries/looped-canvas.md#6-limitations-and-open-questions) before using any score.
