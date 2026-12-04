# Looped canvas for symbolic tasks

The same block can reverse a string, follow pointers or execute a register program. Between passes it rewrites a [scratchpad](../GLOSSARY.md#task-formats), a sequence of soft symbols that can be read again without changing the prompt. The certified stage-1 stack, a narrower hand-built block with three guards on its DONE signal ([§5.3](#53-certified-stage-1-stack)), meets every gating test (correctness, repair, robustness, quantisation and truthful stop) on **all 12 skills** at the deciding grade of 1,024 rows per bin. The earlier `switch/2` preview block met them on 11 of 12 skills; ISA failed A4 and B1: on `ternary/shift/1701/act8` it signalled DONE on an invalid canvas on 760 reads.

| Fact | Value |
|---|---|
| Task | Solve a symbolic problem and mark the canvas DONE only when the answer and working are valid |
| Input → output example | Reverse `a b c d` → `d c b a`, then EMPTY in unused answer slots |
| Model | Looped Lingua Franca Canvas (LFC). Certified block: residual width 3456, 216 heads, nominal depth 16, plus three guard files. Preview block: residual width 6176, 386 heads, nominal depth 16 |
| Rungs and seeds | Hand-built weights; paired route seeds 1 and 2 on the same examples. Separate students were trained from scratch. |
| Closed form status | None for the learned solutions under the [atlas acceptance rule](../GLOSSARY.md#verifying-a-circuit); the deployed block is specified by construction |
| Status | Certified stack: solved at the stage-1 grade (12 of 12 skills, every gating test; gate joins 2026-12-04). Preview block: Partly solved (11 of 12 skills); gate report 2026-12-02 |
| Weights | Certified stack: five safetensors files on [Hugging Face](https://huggingface.co/jc1122/circuit-atlas-nets/tree/81fcd2233edf44e45f83670b34c603d19d3b3ab7/looped-canvas), revision `81fcd223`, pinned with the runtime in [stack.json](../code/looped-canvas/stage1/stack.json). The preview export is not published; its SHA-256 is pinned in the [manifest](../code/looped-canvas/manifest.json). |
| Reproduce | [CPU commands](#24-reproduction): rebuild the five certified files from source and compare them bit for bit; rerun a fixed sample of the certification (about 25 min on 4 cores); the parity deck. A full re-certification is a GPU job |

## 1. Task and data

Each row represents one problem. The public generator fixes the prompt, scratch capacity and answer capacity before labelling the answer. For example, reversing `a b c d` writes `d c b a` followed by EMPTY. Exactness requires the *whole* answer, including all unused slots. A correct answer with incorrect working cannot earn DONE. Bins fix a geometry such as word length or number of instructions. Validation samples rows within bins; the checks are not exhaustive and the route seeds do not give independent draws of the problems.

*Table 1. Skills and the answers required by their public wires.*

| Skill | Input and answer |
|---|---|
| Copy | Reproduce the input letters in order. |
| Reverse | Reproduce the letters in reverse order. |
| ADD table | Match two encoded digits to a record before GET; copy its encoded carry and units fields. |
| S5 table | Look up a pair in a relabelled permutation-composition table; return the record's value. |
| Z60 table | Look up a pair in a relabelled modular-addition table; return the record's value. The codebook changes between problems, so arithmetic on fixed token IDs is insufficient. |
| ISA | Execute the decimal register machine from its supplied program and initial state; return the requested register at HALT. The extended instruction set includes indirect stores and calls with returns. |
| Bind | Read the **last** value written for the queried key. |
| Count | Count the requested letter in the word, excluding header and query; emit a two-digit decimal count. |
| Sort | Return the digits in ascending order, preserving multiplicities. |
| Dyck | For every bracket, write the zero-based index of its partner as a two-digit field. The generator supplies a balanced typed word. |
| Chase | Follow the supplied successor map from each queried start for its requested number of hops; return all destinations in the given decimal field widths. |
| Edit distance (ED) | Compute the Levenshtein distance of the two words. Interior scratch cells carry distances; boundaries are supplied by position. This is a companion panel, not an original G1 bin. |

## 2. Model

### 2.1 Architecture and canvas interface

The loader restores residual width 6176, 386 heads and nominal depth 16 from the file header. The bank size is 1; the depth field does not count independently fitted layers. The vocabulary has 466 IDs and segment position indices are capped at 256. The [header and runtime lock](../code/looped-canvas/manifest.json) pin the chart, vocabulary and constructor together.

The input is a batch of integer `tokens` and `kind` arrays of identical shape. The roles are PAD (0), fixed prompt (1), scratch (2) and answer (3). The marked wire prepends `[MASK:STATUS]`, role 4; STATUS is never an answer. Missing cells start at MASK. Every tick keeps fixed tokens fixed. At writable positions, the decoder returns probabilities over the vocabulary and the next input is the probability-weighted embedding plus the segment position. No gold token, checker result or external pass counter feeds the update. For G1, the observer reads the full-vocabulary argmax at answer slots. For repair it also checks the scratch and answer predicates and the status of the **post-tick** canvas. Only HALTED at the STATUS position means DONE; EMPTY there is WAIT. A WAIT on a valid canvas before its recovery deadline is allowed.

### 2.2 Frozen and trained parts

The hand-built block and its input and output stages are frozen. Frame widths in the build report: copy 464, tables 1392, ISA 1632, bind 576, countsort 448, Dyck 192, chase 832, ED 608, scope + lanes 32. D2: 165,685 parameters, all nonzero, 5 unique parameter values and 928,904 bits under the guarded-ternary accounting convention (including row scales). This estimate excludes the integer wiring tables; it is not the file size. The science results in Section 4 refer to other networks, not fine-tuning of these published weights.

### 2.3 Training and controls

No optimiser was used for this export. The blank control bypasses the bank of the **same** model but retains the input, position, output and soft-feedback stages, the pass budget and the seeds. It tests bank use, not the necessity of a particular head or the minimum number of passes. The width study varies the layout; the from-scratch studies vary architecture, data, regularisation or training order. Their distinct denominators are retained in the [study tables](../code/looped-canvas/STUDIES.md).

### 2.4 Reproduction

Run from `code/` with CPU PyTorch, NumPy, safetensors and `huggingface_hub` installed. Each command downloads any missing file of the certified stack anonymously from Hugging Face at the pinned revision and checks its SHA-256. There is no network access at inference.

```sh
python looped-canvas/stage1/deck.py
python looped-canvas/stage1/rebuild.py
python looped-canvas/stage1/reproduce.py --jobs 4
python looped-canvas/render.py --check
```

`deck.py` checks every file of the [certification runtime](../code/looped-canvas/stage1/README.md) against its pinned list, installs the whole stack on the block and reruns the seven certification parity tiles from a blank canvas: three clean tiles, and four tiles that must make the prompt, twin, gate and segment guards fire. It passes when the argmax ids at every tick, the row tokens and every guard counter equal the recorded certification reference, and every firing tile fired. It takes about two minutes.

`rebuild.py` rebuilds the five files from the shipped source and compares each with the published file: tensor names, dtypes, shapes and bytes, and the metadata. No optimiser, search or sampling is involved. The block is rebuilt from the ladder code, then its scales are tied and re-encoded. The part is compiled analytically from a recorded parent configuration and reads no parent tensor. The frame veto is calibrated on the rebuilt part's proof deck. The prompt and segment vetoes are rule tables. The recorded inputs are listed in [`rebuild-inputs.json`](../code/looped-canvas/stage1/rebuild-inputs.json). They are a few metadata provenance strings that cannot be recomputed, such as the SHA-256 of an intermediate file and the task names, and one veto tensor: the known-answer case's converged soft canvas (20,504 FP32 values). That canvas was computed under an earlier calibration runtime. The shipped runtime recomputes it within 1 ulp with the same argmax; `rebuild.py` checks that bound and then keeps the published values. Every other tensor of the five files is recomputed and must match byte for byte. Expected output: `OK` on each of the five members, then `REBUILD PASS`. It takes about an hour on one CPU core, most of it spent rebuilding the block.

`reproduce.py` reruns a fixed sample of the certification with the certification's own unit code, each unit in its own CPU process. The sample is:

- the first 256-row tile of one G1 bin per frame, with both route seeds and the bank bypass;
- two A2 repair units on ISA and two on pointer chasing (blank and `start10`), with the whole stack installed;
- bar 4 on every frame at the setting that failed before the row-scale rule (ternary, shift rounding, seed 1701), 8 rows per bin;
- the seven parity tiles.

Each G1 and repair tile must equal the certification's recorded tile in every count, and its row in the published [gate joins](../code/looped-canvas/stage1/evidence/joins/) must be exact, or strict on all 1,024 rows with no false DONE. Each bar-4 unit must be exact with no wrong-answer, status or false-DONE count, and its smallest retained reader margin must be at least the published value. Expected output: one `PASS` line per task, then `REPRODUCE PASS 20/20 tasks`. On a 4-core CPU it takes about 25 minutes, or 1.4 CPU-hours in total; the two ISA repair units take most of that time.

`render.py --check` checks the rendered article against its frozen evidence inputs.

A full re-certification needs GPUs. Kit 5, every gate on the whole stack at 1,024 rows per bin, took about 65 card-hours. Kit 1 took about 3.3 GPU-hours per skill.

The preview block's export is not published, so its loader and round-trip tools (`load.py`, `test_roundtrip.py`) cannot run from a clone; they need the export at the manifest's weights path. Its light check produced one blank row per skill and scored both reads at the public clock, normally and with the bank bypassed. That check recorded 12/12 skills exact at both reads on both seeds, with no bypass hits ([receipt](../code/looped-canvas/evidence/smoke.json)). It did not retest repair, perturbation grids or length extrapolation.

### 2.5 Archive

The checkpoint is a task-specific safetensors archive, not a Transformers model or a resumable training state. Its SHA-256 is `198978aff0ccedf4a6c28f32b972275ad75213e2667cbe2ec4c9e305f17d725d`. On CPU the [round trip](../code/looped-canvas/evidence/roundtrip.json) preserved 148/148 state tensors (including 65 persistent buffers), all metadata, the semantic header and the tensor payload. Ordering of metadata keys can change the re-export's file hash. The [smoke receipt](../code/looped-canvas/evidence/smoke.json) pins the same manifest and row hashes. It used Python 3.12.3, PyTorch 2.15.0+cpu, safetensors 0.8.0 and NumPy 2.5.4. Training checkpoints and individual student weights are not included.

Networks: huggingface.co/jc1122/circuit-atlas-nets/tree/main/looped-canvas (the certified stack; pinned revision `81fcd2233edf44e45f83670b34c603d19d3b3ab7`). Each of the five members passed the same round trip on CPU: archive, deployed loader, model rebuilt from the header alone, fresh safetensors file, loader again; tensors, metadata, architecture and alias topology were equal ([receipt](../code/looped-canvas/stage1/evidence/roundtrip.json)). The preview paragraph above describes the `switch/2` export, not the certified stack.

## 3. Hand-built solution

The switch concatenates the frames' residuals. Antipodal flags (opposite signs for true and false) encode fixed headers and slot positions. The block reads the header, counts fixed GET separators and tests whether scratch exists. It runs each selected frame on its own slice and restores the selector after the feed-forward operation. The output stage multiplies each frame's normalised result by its selector. In a bypass the selector lanes remain empty. There is no task ID from the caller and the switch does not consult the previous STATUS.

This is a hand-specified architecture as well as a set of weights. Snap functions restore a neighbourhood to a common symbol code before a comparison. The table frame compares both query fields; the edit-distance frame takes a minimum of restored parent prices. The ISA frame also pays for a prompt-rooted terminal comparator (`PublicFold`) on every pass; a single bank block does not mean a single arithmetic operation. The circuit has separate per-wire parameters. It does not contain the later tied-scale chart or a new DONE veto.

```mermaid
flowchart TD
  accTitle: One pass on the symbolic canvas
  accDescr: The fixed problem selects a skill frame. It reads the prompt and the current soft draft, writes the answer and working, and returns a soft draft to the next pass. STATUS is observed, not a loop control.
  P["Fixed prompt and slot kinds"] --> S["Read scope from the prompt"]
  S --> F["Run the selected skill frame"]
  X["Current embedded draft"] --> F
  F --> C["Decode scratch, answer and STATUS"]
  C --> X
```

*Figure 1. The input selects a frame and the decoder writes the next draft. All components of the hand-built path are fixed; there is no partly trained component in this diagram.*

## 4. What training finds

### 4.1 Width and skill mixtures trained from scratch

In the full-mixture study no late generalisation transition was seen through 250k updates. Its best reported cell was D640 at 200k updates (28.6% fresh, 2 floors). Fresh accuracy (%) at the hold read, in order of 100k/150k/200k updates where available: D256 seed 1 25.5/22.0/23.4, seed 2 23.6/13.0/24.8; D384 22.2/23.0/25.8; D512 5.0/22.0; D640 14.8/24.2/28.6; D768 25.0; D1024 15.6/15.2; D1536 20.6. Missing marks are not zeros. At wider rungs the mixture study did not repeat enough fit seeds to resolve a width effect. Seen and fresh scores must be read together: a pool can be memorised without supplying the algorithm for a new prompt.

Copy and reverse learned separately in 4–5k updates; sort stalled beyond its training lengths. Joint copy and reverse first passed the G1 screen at D128 by 12k updates; seed 2's reverse accuracy at 12k was .963. Learned copy and reverse scored 0 from n33 in the length probe; the hand-built copy ran to n64. Weight norms reached 38–42 in the learning or stalled single-skill runs and rose to 44–57 for bind and the memorising tables. Averaging the separately trained children of the same starting model did not reproduce joint training. See the [single-skill and superposition results](../code/looped-canvas/STUDIES.md#single-skills-and-mixtures), including cut-off runs.

### 4.2 Representation and late generalisation

With a hard snap after each pass, the one-hot and random-code cell radii were .707 and .62 of the code norm. Gain was 0; the adder was exact after 1000 passes at noise σ .3. A flag based on the clean-up margin, at fraction .75 of its clean value, gave 0 false DONE at 20–24% abstention on the toy deck. These are measurements on a running-sum toy adder. They do not measure a veto in the merged block.

The modular-arithmetic study looked for grokking, a delayed jump in fresh accuracy after memorisation. Its ordinary residue pairs differ from the relabelled lookup tables on the stage-one wire. At weight decay 1, a fixed pool of 891 seen pairs (16 batch keys) gave median onset at 3,250 updates over 3 seeds. When the Fourier energy share along the sum reached .1 for 2 evaluations, it preceded onset in 34/34 late runs (29/29 held out), with a median lead of 2,750 updates. It also fired in 2 of 14 runs without onset; detecting a coarse modular pattern did not establish the right modulus. In the separate perturb-and-retrain test, 0/55 runs returned to exactness from 29 out-of-basin starts.

The modular-addition probe found .69–.98 of the energy in sum modes (median .83). Removing the key modes multiplied the loss on seen pairs by 6–8,000× (median 21). Fresh-row radius often widened after onset under constant-rate AdamW with weight decay. This is a sampled radius, not evidence that the optimiser found the hand-built implementation. Ternary passed in 0 of 24 reads on the grokking study's quantisation probe. The [regime table](../code/looped-canvas/STUDIES.md#late-generalisation) includes narrowing as well as widening runs.

### 4.3 Compound skills

Mirror appends the reversal of a word to its copy. Starting mirror training from copy reached the light accuracy threshold sooner (1,500 and 3,000 updates, versus 4,500 from blank on both seeds). Replaying the old strings while training mirror preserved all three skills on one seed. On the other seed reverse missed its bar. A strict rollback test blocked mirror in both runs. In the seed-one replay probe the live reverse head carried none of mirror's reversed half (interchange accuracy 0). Retaining an old skill is distinct from calling it. The [paired replay comparison](../code/looped-canvas/STUDIES.md#compound-skills) separates updates from the number of examples of mirror itself.

## 5. Mechanism and verification

### 5.1 What passed on the merged block

The blank panel was a 256-row screen per bin. The deciding grade requires 1024 rows per bin. Every row was exact at 2× and 4× on both route seeds; the bypass scored at most 0/256 rows. The ISA blank and long results were carried from the tensor-identical standalone frame `79e74457…`. They were not fresh runs of the merged block. The stock parsing floor is 0.995; the hand-build additionally aims for no whole-answer misses. The recovery allowance was c = 2 for every skill; there were 0 missing groups (edit distance 252/252, ISA 29/29). Strict recovery means no false DONE on any observed tick and exact working, answer and DONE from `need + c` through the hold horizon.

*Table 2. Merged-block gate report. A1 counts exact blank bins at both reads and long-panel bins; ISA reports bin-seed cells. A2 and A3 count strict row trials. A4 counts exact settings of the corresponding frame (shared among sibling tasks). B1 counts false DONE on the gate decks, not unique programs.*

| skill | A1 G1 bins · long | A2 strict R | A3 wells | A4 quant | B1 |
|---|---|---|---|---|---|
| copy | 61/61 · 1/1 | 432/432 | 96/96 | 51/51 | 0 |
| reverse | 61/61 · 1/1 | 648/648 | 192/192 | 51/51 | 0 |
| ADD | 4/4 · 1/1 | 648/648 | 192/192 | 51/51 | 0 |
| S5 | 4/4 · 1/1 | 648/648 | 192/192 | 51/51 | 0 |
| Z60 | 4/4 · 1/1 | 648/648 | 192/192 | 51/51 | 0 |
| ISA | 84/84 cells · 6/6 (isacov-v1) | 652/652 | 192/192 | **50/51** | **760** |
| bind | 5/5 · 1/1 | 432/432 | 96/96 | 51/51 | 0 |
| count | 5/5 · 1/1 | 432/432 | 96/96 | 51/51 | 0 |
| sort | 5/5 · 1/1 | 432/432 | 96/96 | 51/51 | 0 |
| Dyck | 5/5 · 1/1 | 432/432 | 96/96 | 51/51 | 0 |
| chase | 8/8 · 1/1 | 960/960 | 288/288 | 51/51 | 0 |
| ED | – · 12/12 | 2,832/2,832 | 384/384 | 51/51 | 0 |

Robustness: relative state 1e-3, weights 1e-5, blur 1%; noise gain per pass ≤ 0.95. The state and weight noise floors were 1e−3 and 1e−5 respectively. Blur was 1% towards the mean and towards a rival token. The largest measured gain at hold was 0. The quantisation column counts FP32 plus 50 settings per frame. The reported minimum retained margin was ≥ .747. The grids include row INT8 and ternary weights, shifted/dithered grids, stochastic rounding, scale jitter and activation INT8. The ladder's 50% retained-margin threshold did not decide any of the sampled grids; exactness and B1 did. The replay found matching writable log probabilities (maximum |Δlogp| = 0) on 80/80 paired routes. Agreement on writable rows is the comparison; prompt rows need not have identical logits.

The final scratch literal had only .065 nat of clearance above the .75 probability required for a resolved symbol. Draw 1701 reduced its probability to .723. The checker read MASK while STATUS held DONE from tick 11. An argmax margin therefore missed this failure.

### 5.2 Width ladder of the hand-built block

*Table 3. PARTIAL 5, 2026-12-03 00:17 CET: the width study's own report, including unfinished tests. D4 is merged width divided by the sum of part widths. E1 tests parity with the separate computations. R/W denotes recovery and robustness. A dash means not reported here, not a pass.*

| rung | D | D4 | E1 | Q (A4) | B1 under Q | R/W | D3 GF/pass max | D2 params |
|---|--:|--:|---|---|---|---|--:|--:|
| switch/2 | 6176 | 1.005 | ref | 399/400 grids exact, min .747 | 760 (ISA) | pass | 3.706 | 165,685 |
| L0 (control) | 6176 | 1.005 | – | ternary-act8 = switch/2's verdicts | 760 (ISA) | – | 3.706 | 165,685 |
| **Q** | **4032** | **.656** | bitwise | = switch/2 (all measured grids) | expected 760 (ISA) | running | **3.099** | 165,685 |
| L2 (gpm) | 2752 | .448 | bitwise | **fails**: 380/400, min −7.94 | 610 (tables) | pass | 2.736 | 81,060 |
| L3, P2 | 2512, 1424 | .409, .232 | bitwise | screens running | – | – | 2.668, 2.360 | 81,060, 77,973 |
| P4 | 592 | .096 | bitwise | **fails**: 320/400, min −8.0 | 958 | – | 2.124 | 77,973 |
| S1–S6 | 576–496 | .094–.081 | **fails A1** | – | – | – | – | 77,973 |

The narrower layouts L2 and P4 preserved clean replay but failed both quantisation and truthful stopping. The S1–S6 overlays failed blank exactness. A shared stored column is quantised once for every reader. Conversely, preserving the original readers cannot fix the original ISA: even the false-DONE grid retained .893 of its reference margin. A rung marked running had no deciding result in this snapshot. The [full build ladder](../code/looped-canvas/STUDIES.md#compiled-widths) lists the clean replay even for rungs without a quantisation verdict. Neither clean replay nor a smaller width selects a final release.

### 5.3 Certified stage-1 stack

The certified stack is rung Q1 of the width ladder (D3456, the narrowest rung that keeps every bar) with three guards installed on the same readout, in this order: the ISA frame veto (with the ISA standalone part as its twin template), the prompt veto and the segment veto. The frame veto withholds DONE when a twin of the ISA frame or its margin gate disagrees; the prompt veto withholds DONE when the prompt breaks its frame's alphabet or one-operation rule; the segment veto withholds DONE on a canvas with more than one prompt run. Every gate reads 1,024 rows per bin on the deciding stream, both route seeds, FP32 with TF32 and reduced-precision reductions off.

*Table 4. Gates of the certified stack, per frame (copy covers copy and reverse; tables covers ADD, S5 and Z60; countsort covers count and sort). [Gate join](../code/looped-canvas/stage1/evidence/gates-j-0631.md) 2026-12-04 06:31 CET; [bar-4 join](../code/looped-canvas/stage1/evidence/bar4-b4f-0407.json) 04:07 CET.*

| Gate | copy | tables | ISA | bind | countsort | Dyck | chase | ED |
|---|---|---|---|---|---|---|---|---|
| G1 v4 bins exact (misses, bypass held) | 122/122 (0, 0) | 12/12 (0, 0) | 42/42 (0, 0) | 5/5 (0, 0) | 10/10 (0, 0) | 5/5 (0, 0) | 8/8 (0, 0) | companion (R blank) |
| A2 repair, strict rows (false DONE 0 throughout) | 138,240 | 248,832 | 61,440 | 55,296 | 110,592 | 55,296 | 122,880 | 362,496 |
| A3 wells, strict rows (false DONE 0) | 36,864 | 73,728 | 24,576 | 12,288 | 24,576 | 12,288 | 36,864 | 49,152 |
| Noise gain ≤ .95 (trials; peak gain 0) | 9 | 18 | 6 | 3 | 6 | 3 | 9 | 12 |
| Bar 4: whole stack, 51 quantised grids exact | 51/51 | 51/51 | 51/51 | 51/51 | 51/51 | 51/51 | 51/51 | 51/51 |
| Bar 4: Gaussian floors (origin, 3 state, 3 weight) | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 | 7/7 |
| Bar 4: minimum margin | .171 | .033 | .004 | .196 | .196 | .196 | .012 | .012 |
| Bar 4: worst retained margin (≥ .5) | .985 | .933 | .834 | .809 | .926 | .886 | .955 | .982 |
| A5 first failing doubling, up to 128× need | none | none | none | none | none | none | none | none |
| A6 hold at 10× and 100× | exact | exact | exact | exact | exact | exact | exact | exact |

Coverage: 3,199 of 3,199 gate units and 204 of 204 G1 bins. Every A2 row is strict (answer and working valid at the deadline) and every repair tile has 0 false DONE. Bar 4 projects the **whole stack** onto each of the 51 settings (nearest, shift, stochastic and jitter grids; seeds 1701–1703; INT8 rows and ternary; activation INT8 on and off): block gains by role group, block buffers and guard constants as bit electrodes, and guard thresholds by role. It found 360 of 360 units exact, with 5.80 M DONE claims, 0 vetoed and 0 wrong answers. The segment veto passed 28/28 abstention and 24/24 exactness tests. The ISA known-answer test is kept as recorded FP32 state (384 runs, 0 fails); it could not be re-recorded on a quantised grid. The C1–C3 basin radii remain partial and are not a gate.

*Table 5. Quantisation rule of the certified stack (bar 4). [Role groups](../code/looped-canvas/stage1/evidence/role-groups.json).*

| Element | Rule |
|---|---|
| Block gains (77 scalars) | 74 frame-local role groups, key = frame + owner class + leaf; one grid row per group. Three groups have more than one member (the `SharedElectrodes.gain` of copy, ISA and tables). |
| Block buffers | Integer and dyadic constants as bit electrodes, each bit ±1 on the setting's grid, decoded by sign; the decode must equal the original (223,494 bits). |
| Guard files | The same bit-electrode rule (part 14,887 integer + 932 dyadic bits; frame veto 17,435 + 933; prompt veto 29,842; segment veto 5). The two veto thresholds take each variant by role. Known-answer canvases stay FP32 state (20,504 values). |
| Non-dyadic literals | 14 instances (12 in the block, 2 in the part): VoltageNorm's 8/7 and the read gain 8 ln 8 / √r. Carried as **explicit FP32 row scales** with no code. As one-value role groups they failed bar 4 on ISA (44/51 grids, all fail-safe). |

**Packed size.** The quantiser's codec (validated on the 10-skill D496 chain) packs 100,794 bits: 36,874 bipolar bits, 7,240 two-bit entries and 1,545 FP32 scales, in a 14,808-byte safetensors file. With the row-scale literal rule the certification report gives 100,790 bits for the COPY pack (4 fewer), the same 14,808-byte file, and 24 fewer bits over the stack; no separate receipt records these three numbers. No packed file of the D3456 stack was built; the five published members are the FP32 files the gates read.

**Width.** D3456 is 0.5625 of the summed part widths. Layouts that share lanes across skill families (D2752 and below) fail. From-scratch training at D512 reached none of the 20 stage-1 reads (2026-12-02), so D512 is a learning result, not a smaller certified block.

## 6. Limitations and open questions

Preview block: A5/A6 were not run on this export. On the certified stack A5 and A6 pass (§5.3). The deciding protocol specifies both length extrapolation and unhalted stability: `Length-extrapolation curve: exactness doubling beyond 4× need to the first failure`; `Long-horizon hold: exact, stable DONE at 10× and 100× need`. The random-to-worst radius ratios were 10–23× per tensor and 11–105× in the scale-invariant measure. Every frame missed the ≤ 5× aim; this ratio is reported separately from the gates. An empirical noise threshold is neither a proof over all perturbations nor a confidence guarantee on adversarial inputs. There is no full aligned distance and seam-similarity comparison of the students to this export. The per-skill trainer did not cover edit distance. This package is intended for studying computation on these synthetic wires; it gives no natural-language or continual-learning guarantee.

## 7. Prediction record

The width criterion was that the narrower block retain the measured repair and quantisation behaviour as well as blank exactness. Table 3 keeps these tests separate. The predictions about late generalisation concern the students and their evaluation pools, not the hand-compiled weights.

## Appendix A. Weights excerpt and reading

`blocks.0.frames.bind.kv.key`, shape `[36, 1]`, starts with `[8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]` in row-major order. This is the first named parameter in lexical order, taken from the reloaded archive in the round-trip test. It is an excerpt of stored coefficients, not a reconstruction of a dense matrix or an ablation.

## Appendix B. Detailed evidence

D3: 0.10–3.7 GFLOP per dense pass. The [per-bin FLOP counts](../code/looped-canvas/evidence/flops-bins.json) give pass cost and total cost at need and both reads. The [per-bin G1 counts](../code/looped-canvas/evidence/g1-bins.json) keep normal and bypass apart. The [study tables](../code/looped-canvas/STUDIES.md) give the per-frame radii, worst retained margins and separate student comparisons. The [source map](../code/looped-canvas/evidence/observations.json) identifies each report, its SHA-256 and the source lines used. These are reported measurements. For the preview block only the round trip and the light check were rerun for this package; for the certified stack, see §2.4.
