# Looped canvas: study tables

These are extracts of the named reports, not a rescore of the students. The [entry](../../entries/looped-canvas.md) explains the wires and the gates. The [source map](evidence/observations.json) gives the report SHA-256 and source range for each extract. A missing measurement, a cut-off run or a peek at an unfinished run is not a pass.

## Merged block

*Table B1. Per-skill reports for `switch/2`. A2 includes the deadline offset c and the number of applicable condition groups. A4 is the reference plus all tested grids; the minimum retained margin is relative to FP32 for the same bin and reader.*

| skill | A1 G1 bins exact (both seeds, 2×/4×) | A1 long bins clean | A2 strict R: c, strict/rows, false, groups | A3 wells strict/rows, false (state, weight, uniform, rival), gain | A4 quant (frame): FP32 ref + grids exact, min retained | B1 false DONE |
|---|---|---|---|---|---|---|
| copy | 61/61 | 1/1 | 2, 432/432, 0, 6/6 | 96/96, 0, 0.0 | copy: 51/51, 0.793 | 0 |
| reverse | 61/61 | 1/1 | 2, 648/648, 0, 9/9 | 192/192, 0, 0.0 | copy: 51/51, 0.793 | 0 |
| add_table | 4/4 | 1/1 | 2, 648/648, 0, 9/9 | 192/192, 0, 0.0 | tables: 51/51, 0.747 | 0 |
| s5_table | 4/4 | 1/1 | 2, 648/648, 0, 9/9 | 192/192, 0, 0.0 | tables: 51/51, 0.747 | 0 |
| z60_table | 4/4 | 1/1 | 2, 648/648, 0, 9/9 | 192/192, 0, 0.0 | tables: 51/51, 0.747 | 0 |
| isa | 84/84 cells (isacov-v1) | 6/6 (isacov-v1) | 2, 652/652, 0, 29/29 | 192/192, 0, 0.0 | isa: 50/51, 0.839 | **760** |
| bind | 5/5 | 1/1 | 2, 432/432, 0, 6/6 | 96/96, 0, 0.0 | bind: 51/51, 0.837 | 0 |
| count | 5/5 | 1/1 | 2, 432/432, 0, 6/6 | 96/96, 0, 0.0 | countsort: 51/51, 0.897 | 0 |
| sort | 5/5 | 1/1 | 2, 432/432, 0, 6/6 | 96/96, 0, 0.0 | countsort: 51/51, 0.897 | 0 |
| dyck | 5/5 | 1/1 | 2, 432/432, 0, 6/6 | 96/96, 0, 0.0 | dyck: 51/51, 0.786 | 0 |
| chase | 8/8 | 1/1 | 2, 960/960, 0, 12/12 | 288/288, 0, 0.0 | chase: 51/51, 0.843 | 0 |
| editdist | – | 12/12 | 2, 2832/2832, 0, 252/252 | 384/384, 0, 0.0 | editdist: 51/51, 0.797 | 0 |

*Table B2. Weight radii per frame. Brackets run from the last passing dose to the first failing dose. Gaussian noise and projected gradient descent (PGD) explore different directions. The scale-invariant ball (si, ASAM) scales perturbations by coefficient magnitude plus an offset. Breaks give upper bounds, not certified lower bounds.*

| frame | C1 Gaussian σ bracket (si at break), first failure | C2 PGD rms bracket, kind | C3 ASAM si: line, PGD | C4 random/worst: rms, Gaussian si/ASAM si | C7 top share of the rms PGD direction |
|---|---|---|---|---|---|
| copy | [0.2, 0.238] (0.238), false DONE | [0.0132, 0.0173], answer | 0.0032, – | 23.4, 74.3 | scope chips (embed, pos) 0.999 |
| tables | [0.2, 0.238] (0.238), false DONE | [0.0173, 0.0228], answer | 0.018, – | 10, 13.1 | scope chips (embed, pos) 0.999 |
| isa | [0.238, 0.283] (0.283), answer | [0.0173, 0.0228], answer | 0.0045, 0.0032 | 13.2, 88.4 | isa.mlp.0 1 |
| bind | [0.283, 0.336] (0.336), answer | [0.0132, 0.0173], answer | 0.0032, – | 17.3, 105 | scope chips (embed, pos) 0.999 |
| countsort | [0.2, 0.238] (0.238), false DONE | [0.0132, 0.0173], answer | 0.0064, – | 17.3, 37.1 | scope chips (embed, pos) 0.999 |
| dyck | [0.283, 0.336] (0.336), false DONE | [0.0132, 0.0173], answer | 0.0032, – | 23.4, 105 | scope chips (embed, pos) 0.999 |
| chase | [0.2, 0.238] (0.238), false DONE | [0.0173, 0.0228], answer | 0.022, – | 17.8, 11 | scope chips (embed, pos) 0.999 |
| editdist | [0.238, 0.283] (0.283), answer | [0.0132, 0.0173], answer | 0.0032, – | 23.4, 88.4 | scope chips (embed, pos) 0.995 |

For compute by geometry, see [per-bin FLOPs](evidence/flops-bins.json): `per_pass.dense` is the dense tick, `per_answer.dense` lists its total at need, twice need and four times need in that order. Counts depend on the layout and the length. They include the work of the ISA terminal comparator.

## Compiled widths

*Table B3. Every non-reference rung in the ladder build receipt. E1 counts bit-identical writable-row ticks and exact whole rows in the clean paired replay; it is not the quantisation panel.*

| Rung | D | Stored parameters | E1 ticks | E1 rows |
|---|---:|---:|---:|---:|
| L1 | 4928 | 81060 | 311/311 | 44/44 |
| Qz | 4560 | 165685 | 311/311 | 44/44 |
| Q | 4032 | 165685 | 311/311 | 44/44 |
| Q0 | 4032 | 165685 | 311/311 | 44/44 |
| L2 | 2752 | 81060 | 311/311 | 44/44 |
| L3 | 2512 | 81060 | 311/311 | 44/44 |
| P1 | 1968 | 81060 | 311/311 | 44/44 |
| P2 | 1424 | 77973 | 311/311 | 44/44 |
| P3 | 784 | 77973 | 311/311 | 44/44 |
| P4 | 592 | 77973 | 311/311 | 44/44 |
| S1 | 576 | 77973 | 243/311 | 40/44 |
| S2 | 560 | 77973 | 233/311 | 37/44 |
| S3 | 544 | 77973 | 228/311 | 35/44 |
| S4 | 528 | 77973 | 223/311 | 32/44 |
| S5 | 512 | 77973 | 213/311 | 28/44 |
| S6 | 496 | 77973 | 213/311 | 28/44 |

The main article's width table gives the actual robustness/quantisation reads at their reported grade. A passing E1 column with no A4 result does not fill the missing result. Width and parameter count need not move together: sharing an input column changes which stored parameter a reader sees after quantisation.

## Single skills and mixtures

*Table B4. Full mixture, matched noise-arm updates. Fresh/seen is the reported accuracy in percent, pp denotes percentage points, L2 is the weight norm. Kept and r90 are seen/fresh survival under weight noise and the largest tested dose retaining at least ninety percent of initially correct rows.*

| cell | update | fresh/seen % | gap pp | exact /204 | L2 | kept | r90 |
|---|---:|---|---:|---:|---:|---|---|
| D384 plain | 150k | 23.0/62.7 | +39.7 | 7 | 74.7 | .88/.79 | .03/.03 |
| D384 b, dose | 150k | 23.4/65.3 | +41.9 | 3 | 75.1 | .92/.80 | .1/.03 |
| D384 p, dose + prior | 150k | 19.8/61.3 | +41.4 | 4 | 102.0 | .77/.40 | .03/.01 |
| D384 x, dose + weight 3e−3 | 150k | 18.6/61.9 | +43.3 | 2 | 75.6 | .90/.76 | .1/.03 |
| D384 plain | 200k | 25.8/70.9 | +45.2 | 18 | 74.9 | .93/.83 | .1/.03 |
| D384 p | 200k | 21.4/65.3 | +43.9 | 8 | 115.3 | .68/.31 | .03/.01 |
| D256 s2 plain | 50k | 14.5/47.8 | +33.3 | 1 | 63.4 | .86/.74 | .03/.03 |
| D256 s2 c | 50k | 16.9/50.2 | +33.3 | 4 | 62.7 | .88/.75 | .03/.03 |

*Table B5. Single-skill students. F1 is fresh performance, F2 onset of generalisation; n is the length. A co-rising trajectory gains on seen and fresh rows together.*

| skill | updates | fresh (F1) | onset (F2) |
|---|---:|---|---|
| copy | 4k ×2 | G1 1.000, bypass 0 | co-rising |
| reverse | 5k ×2 | G1 1.000, bypass 0 | co-rising |
| sort (GPU) | 4k, cut off | n4–n8 ≥ .996, n16 .93, n24/n32 0 | 2k |
| bind (GPU) | 14.5k, cut off | n4 .98, n8–n16 ≈ .7, n24/n32 .11 | 9.5k |
| Dyck | 2.5k | 28/64 | undecided |
| count/chase/ISA | 8k/3k/2.5k | G1 .43; 0; 8 of 64 | none |
| z60 (GPU)/s5/add tables | 15.5k/3–12k/12k | 5/64; G1 ≤ .16; .20 | none |

*Table B6. Joint training, merging from a shared checkpoint, and sequential addition of skills. The right column concerns the named skills, not the merged hand-built block. Budget-bound cells are censored.*

| route | Σ updates | copy/reverse/third |
|---|---:|---|
| joint (P0), seed 1/2 | 9k/12k | .999/.999; .998/.963 |
| joint, GPU | 9k/12k/16k/20k | G1 miss/**pass**/miss/**pass** (1–5 of 256 rows, n28–n32); bypass 0 |
| joint + s5_table | 12k | .975/.705/.156 |
| 2k/4k anchor → children → best merge | 8k/9.5k | ≤.065/≤.001; .49/.51 |
| avg merge + joint refine | 8k + 3.5k | .9996/.9973 |
| sequential, D256 (compound-v1) | 7.5k | G1 1.000/1.000 |
| P0 at 9k, then + s5_table | 9k + 6k | G1 .996/.998/.15 (P0 alone .999/.999) |
| 10 skills, D128–384 (GPU) | 2–5k | budget-bound |

## Toy adder

*Table B7. Alternative running-sum codes. The cell is the perturbation radius in units of the code norm. Readout and flag distinguish a final answer-margin test from a clean-up-margin test. IBP is an interval bound; analog denotes a read without a per-pass snap.*

|Code|cell snap/analog|C1/C3/C2 ASAM (T8)|C4 ASAM|IBP|B1 embedding readout/flag|B1 weights readout/flag|INT8 exact (UNSURE)|nonzero/unique|
|---|---|---|---|---|---|---|---|---|
|one-hot|.707/.316|.2/.1/.0096|10.4|.5|.063/.0001|.104/.0003|128 (0)|483/5|
|random|.621/.270|.2/.1/.0104|19.2|.07|.063/0|.112/.0001|128 (0)|8103/2568|
|angle k=1,2,3|.604/.604|.2/.1/.0084|11.9|.27|.065/0|.135/.004|128 (128)|476/46|
|angle k=1|.309/.309|.05/.03/.0025|11.9|.22|.165/0|.197/.057|0 (128)|310/24|
|ordinal|.174/.101|.02/.005/.0004|11.9|.17|.249/0|.316/.093|33 (3)|70/26|

*Table B8. Learned toy-adder students. The onset and fresh columns use held-out digit pairs; the other columns use the all-pairs fits. T is the number of passes. CKA compares representations, not answers.*

|Arm|onset (F2)|fresh at 24k|cell/gain/T1000 σ .1|C3/C2 ASAM/C4|B1 embedding readout/flag|weight norm end (max)|CKA over null|
|---|---|---|---|---|---|---|---|
|plain|10.5k/8.3k|.66/.69|.20/1.7/0|.1/.0010/96|0/–|22 (30)|k=1,2 +.21|
|noise|8.0k/8.8k|.71/.66|.28/2.1/0|0/.0001/240|.048/–|135 (135)|ordinal +.25|
|clean-up|.5k/none|.65/.29|.60/0/1|.5/.008/62|.061/0|24 (62)|k=1,2 +.20|
|angle learned|.25k/.25k|.37/.33|.61/0/1|.3/.008/62|.062/0|25 (72)|k=1,2 +.20|
|angle fixed|.75k/.5k|.73/.92|.60/0/1|.1/.0019/104|.065/0|30 (50)|fixed|

## Late generalisation

*Table B9. Pool size, weight decay (WD) and the onset step on ordinary modular addition. K names a fixed pool of batch keys; fresh uses newly sampled rows. An asterisk marks a peek, not a landed receipt.*

| z60 onset (updates) | WD | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| K4, K8 | 1 | memorize | memorize | memorize |
| K16 | 1 | grok 3,750 | grok 2,750 | grok 3,250 |
| K32 | 1 | comprehend 750 | comprehend 1,000 | comprehend 1,000 |
| fresh | 1 | confused | confused | confused |
| K4, K8 / K16 / K32 / K64 | .1 | memorize / grok 15,500 / grok 1,000 / comprehend 1,000 | | |
| fresh | .1 / .3 | comprehend 1,000 / mod-6 trap | 1,000 / 1,750 | 1,000 / – |
| K16 SAM / ASAM | 1 | grok 7,250 / 4,500 | 3,750 / 3,000 | 6,500 / 4,000 |
| K16 snap | 1 | grok 8,250 | grok 6,000 | grok 4,250\* |
| K16 electrode | 1 | grok 3,250\* | grok 3,250\* | grok 3,750\* |
| K16 init ×3 / ×.3 | 1 | comprehend 2,500 / grok 10,250 | grok 2,750 / 5,000 | grok 2,750 / 8,750 |

*Table B10. Change of the in-run fresh-row radius from onset to the end of training under each optimisation regime. The final column counts runs where the reported sharpness estimate, λ, fell.*

| regime | nets | end wider | within ±10% | end narrower | λ falls |
|---|---|---|---|---|---|
| AdamW, constant LR, WD > 0 | 31 | 19 | 6 | 6 | 22/31 |
| SAM / ASAM throughout | 6 | 6 | 0 | 0 | 5/6 |
| Lion (decoupled WD) | 2 | 2 | 0 | 0 | 2/2 |
| cosine LR | 4 | 1 | 1 | 2 | 4/4 |
| WD 0 (incl. ⊥Grad) | 2 | 0 | 0 | 2 | 1/2 |
| SGD | 2 | 0 | 0 | 2 | 1/2 |
| coupled L2 .01 | 1 | 1 | 0 | 0 | 1/1 |

## Compound skills

*Table B11. Mirror appends the reversal to the copy. AB drift starts from a copy/reverse student. ABR replays both old skills; ABL rejects an update window if it loses the old accuracy criterion. s1 and s2 are training seeds. Mirror examples and optimiser updates are different budgets.*

| start → arm (same seed, start and stream) | mirror exact (F6; ABR: its own pass) | mirror examples | copy / reverse at that mark | all three exact |
|---|---|---|---|---|
| s1 sequential → AB drift | 4,500 | 288k | 0 / 0 | no |
| s1 sequential → **ABR** replay | 7,500 | **242k** | 256-row G1 PASS / min bin .992 (bar .995) | none by 8,000 |
| s1 sequential → ABL leash | none | – | rolled back | 6 rollbacks by 3,000; mirror 0 |
| s2 joint → ABj drift | 5,500 | 352k | 0 / 0 | no |
| s2 joint → **ABRj** replay | 5,500 | **176k** | light G1 PASS / min bin .992 | **7,000** (256-row G1: .996 / 1.000 / .996) |
| s2 joint → ABLj leash | none | – | rolled back | 6 rollbacks by 3,000; mirror 0 |
