# Certified stage-1 stack

The certified stage-1 deployment stack of the [looped-canvas entry](../../../entries/looped-canvas.md#53-certified-stage-1-stack): the Q1 hand-built block (D3456) with the ISA frame veto, the prompt veto and the segment veto installed on its readout. The entry's §5.3 gives the gates; this folder holds the manifest, the check and the evidence.

## Files

The five members are safetensors only (no pickle), published on [Hugging Face](https://huggingface.co/jc1122/circuit-atlas-nets/tree/81fcd2233edf44e45f83670b34c603d19d3b3ab7/looped-canvas) at revision `81fcd2233edf44e45f83670b34c603d19d3b3ab7`. The [stack manifest](stack.json) pins each by SHA-256, together with that revision and the runtime. A local copy under `exports/0e29533b0baf9c4f/` (ignored by git) is used first when present.

*Table S1. Members of the certified stack, in install order.*

| Member | File | SHA-256 (first 16) | Bytes | Loader |
|---|---|---|--:|---|
| Block: Q1 switch block, D3456 (tied scales, vo4, g2) | `block.safetensors` | `0e29533b0baf9c4f` | 1,080,268 | `recovery.load` |
| Part: ISA standalone, the veto's twin template | `part.safetensors` | `79e74457aeb26632` | 96,264 | `recovery.load` |
| Frame veto (ISA): twin, margin gate, known answers | `veto.safetensors` | `3c1a86d62061e1b0` | 186,668 | `doneveto.load(file, part)` |
| Prompt veto: per-frame alphabet and one-op tables | `pv.safetensors` | `eea5accd3210fa07` | 240,168 | `promptveto.load` |
| Segment veto: one prompt run per canvas | `sv.safetensors` | `1ed9fc8fb6fb4c94` | 376 | `segveto.load` |

## Runtime

[`kits/af53ccaa5094e178/`](../kits/af53ccaa5094e178/) is the certification runtime byte for byte: the stage the gates ran from (archive SHA-256 `af53ccaa…`), with its own file list `contents.sha256` (pinned in `stack.json`). Paths inside it keep their original layout; the certification driver is `…/opus-lfc1b-certfinal-v1/kit5/certfinal.py` and its recorded parity reference is `par-ref.json` beside it. It boots the `q1` chart into a temporary directory and writes nothing into the tree. The preview runtime `kits/b7643c35317e6b2c/` cannot load this stack. The bar-4 quantisation driver [`a4c.py`](a4c.py) (SHA-256 `02dbc10f…`, pinned in `stack.json`) is shipped in this folder, unchanged; its literal rule is stated in `stack.json` and Table 5 of the entry.

## Check

From the atlas `code/` directory, with CPU PyTorch, NumPy, safetensors and `huggingface_hub`:

```sh
python looped-canvas/stage1/deck.py --out deck.json
```

[`deck.py`](deck.py) verifies the runtime's file list, fetches any missing member at the pinned revision (anonymous), checks every SHA-256, installs the whole stack on one block and reruns the seven certification parity tiles (three clean tiles; prompt, twin, gate and segment firing tiles) from a blank canvas past the recovery deadline. It passes when the argmax ids at every tick, the row tokens and every veto counter equal the recorded reference and every firing tile fired. It is a parity check of the shipped files and runtime; it does not rerun the gates. The [fresh-clone receipt](evidence/deck-fresh-clone.json) records one pass on CPU from a fresh clone of commit `8e2f87ae`, with the five files downloaded anonymously from the pinned revision (the batch machine itself had no Hub access, so the download ran beside it): 7 of 7 tiles equal, each firing tile fired 224 times.

## Rebuild and reproduce

```sh
python looped-canvas/stage1/rebuild.py --out rebuild.json
python looped-canvas/stage1/reproduce.py --jobs 4 --out repro.json
```

[`rebuild.py`](rebuild.py) rebuilds the five members from the shipped source on CPU and compares each with the published file: tensor names, dtypes, shapes and bytes, and the metadata dict (not the file SHA-256, which depends on the metadata key order). It runs no training, search or sampling. [`rebuild-inputs.json`](rebuild-inputs.json) holds its recorded inputs:

- the part's parent configuration (the compiler reads no parent tensor);
- the veto's calibration settings;
- the provenance metadata strings: the intermediate veto file's SHA-256, the block the veto and the prompt veto were first bound to, and the task names;
- one veto tensor, `kat.0.soft`: the known-answer case's converged soft canvas. It was computed under the earlier calibration runtime; this runtime recomputes it within 1 ulp with the same argmax. The script checks that bound and keeps the published values.

It prints `OK` per member and `REBUILD PASS` in about an hour on one CPU core (the block takes most of it).

[`reproduce.py`](reproduce.py) reruns a fixed sample with the certification's unit code (`certfinal.py` in the runtime, [`a4c.py`](a4c.py) for bar 4): one G1 bin per frame, four A2 repair units (ISA and chase, blank and `start10`), bar 4 at ternary/shift/1701 on every frame, and the seven parity tiles. It compares them with the recorded certification tiles and the published joins in [`evidence/joins/`](evidence/joins/) (the selected records are in [`repro-ref.json`](repro-ref.json)). It prints `PASS` per task and `REPRODUCE PASS 20/20 tasks`.

Fresh-clone receipts, both on CPU from a clone of commit `e5531ea8` with the five files downloaded anonymously at the pinned revision: [`evidence/rebuild-fresh-clone.json`](evidence/rebuild-fresh-clone.json) (`REBUILD PASS`, five of five members equal, 62 min on one core) and [`evidence/repro-fresh-clone.json`](evidence/repro-fresh-clone.json) (`REPRODUCE PASS 20/20`, 26 min with `--jobs 4`, 1.4 CPU-hours in total).

## Round trip

Each member went archive → deployed loader → model rebuilt from the header alone (strict, `assign`) → fresh safetensors file → deployed loader again, on CPU, with the certification runtime. The [receipt](evidence/roundtrip.json) records the result.

*Table S2. Round trip of each member.*

| Member | Tensors | Bytes, names, dtypes, shapes | Metadata | Rebuilt architecture and alias topology | Loaded objects |
|---|--:|---|---|---|---|
| Block | 141 (77 parameters) | bit-identical | equal | config, module tree, sharing, temperature, ends pin equal | state bit-identical |
| Part | 30 (8,424 parameters) | bit-identical | equal | equal | state bit-identical |
| Frame veto | 38 | bit-identical | equal | — | twin, gate, known answer, snap equal |
| Prompt veto | 7 | bit-identical | equal | — | rule tables equal |
| Segment veto | 1 | bit-identical | equal | — | limit equal |

The tensor payload hash and the tensor header are identical for every member. The re-exported files differ from the originals in file SHA-256 only, because the JSON header's metadata keys are serialised in a different order.

**Deck pass.** With all five members installed on one block, the seven certification parity tiles (three clean tiles; prompt, twin, gate and segment firing tiles) gave identical argmax tokens at every cell and tick and identical counters on every veto, for the original files and for the re-exported files. Both runs also matched the recorded certification reference, and each firing tile fired (224 vetoes or swaps each).

## Evidence

- [`evidence/gates-j-0631.md`](evidence/gates-j-0631.md): the kit-5 gate join (2026-12-04 06:31 CET), Table 4 of the entry.
- [`evidence/bar4-b4f-0407.json`](evidence/bar4-b4f-0407.json): the bar-4 join of the whole stack (04:07 CET).
- [`evidence/role-groups.json`](evidence/role-groups.json): the 74 frame-local role groups of the 77 block gains and the 14 literal instances carried as row scales.
- [`evidence/roundtrip.json`](evidence/roundtrip.json): the round trip and deck pass above.
- [`evidence/joins/`](evidence/joins/): the G1, R and bar-4 unit joins that `reproduce.py` compares against.
- [`evidence/rebuild-fresh-clone.json`](evidence/rebuild-fresh-clone.json), [`evidence/repro-fresh-clone.json`](evidence/repro-fresh-clone.json): the fresh-clone rebuild and reproduce runs above.
