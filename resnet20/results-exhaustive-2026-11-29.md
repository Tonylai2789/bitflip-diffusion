# Every single-bit weight fault in ResNet-20: exact results (Nov 29, 2026)

We flipped every bit of every convolution and linear weight, one at a time, in both trained networks. Each fault was run on all 10,000 test images. These are exact counts for these two trained networks, so they have no sampling error. They replace the estimates from the 9,600-fault samples in [`results-2026-11-20.md`](results-2026-11-20.md) and [`analysis-damage-2026-11-23.md`](analysis-damage-2026-11-23.md). Section 6 lists the statements in those two files that the full data changes.

**Words used** (same as before): **SDC** = all scores finite, but at least one of the 10,000 predictions changed. **Large SDC** = SDC where accuracy fell by more than 0.1 pp (more than 10 images). **Damaging** = large SDC or non-finite.

## 1. Main findings

| | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| Faults (weights × 16 bits) | 4,288,768 | 4,293,376 |
| Masked | 2,698,822 (62.93%) | 1,898,103 (44.21%) |
| SDC | 1,585,951 (36.98%) | 2,377,298 (55.37%) |
| Non-finite (all from bit 14) | 3,995 (0.09%) | 17,975 (0.42%) |
| **Damaging** | **130,823 (3.05%)** | **200,350 (4.67%)** |

1. **SDC is less common than the 47% / 64% we reported.** Those totals counted the four layer groups equally. In the real network, stage 3 holds 76% of the weights and has the lowest SDC share, so the network-wide figures are 37% / 55%. With equal group weights, the exact figures are 46.88% / 64.32%, against 47.14% / 64.29% in the sample. So the sample was accurate, but it answered a different question.
2. **Most SDC is still tiny.** In 92.0% (Fashion-MNIST) and 92.3% (CIFAR-10) of SDC faults, accuracy fell by at most 10 images or went up.
3. **Bit 14 causes 96.7% / 86.1% of all damaging faults.** Bit 12 is next, with 2.6% / 10.0%.
4. **`fc` is not the most fragile tensor. The stem (`conv1`) is.** Its damaging share is 2.0 / 1.7 times that of `fc` (section 4). The sample had only 1 and 3 stem weights, too few to show this.
5. **Most damage is in stage 3**, because most weights are there: 74% / 67% of damaging faults. `fc` has 0.5% / 0.4%.

## 2. Checks

| Check | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| Rows in `faults.csv` = planned faults, each fault exactly once | yes | yes |
| Sampled campaign rows found unchanged in the full run | 9,600 of 9,600 | 9,600 of 9,600 |
| `faults.csv` size (bytes) | 364,720,704 | 359,020,600 |
| Finished | Nov 25, 09:45 | Nov 26, 23:02 |
| Loop time | 30.3 h after the resume (the first 956 weights ran before it) | 37.3 h |
| Recorded commit | `b532da7`, clean; resumed at `f2a865d`, clean | `f2a865d`, **`git_dirty: true`** |

`faults.csv` SHA-256, recomputed on Nov 29 and equal to the value in each `run.json`:

- Fashion-MNIST: `89a0cd5ee8a5a5f0ecdbd096b9555d53ff2ae39acf7433d271da8230243d5ff8`
- CIFAR-10: `fd72aafbf44ca356e04967ebd7dbba1e9d703f9984141e3379456ce38bb6ac20`

- **The Fashion-MNIST run stopped once and was resumed** at weight 956 on Nov 24. Its restart is recorded in `run.json`. The row count and the check that each fault appears once show that the resume left no gaps or duplicates.
- **The CIFAR-10 run is marked `git_dirty: true`.** An uncommitted row in the work log (`plan-resnet20-week2.md`) is the likely cause: on Nov 29 it was the only modified tracked file. Git can't show what was modified when the run started. But the SHA-256 hashes of `resnet20_fault.py`, `bitflip.py` and `resnet20.json` recorded at the start are the same as those of the clean Fashion-MNIST run. On Nov 29, git showed no changes in `src/` or `configs/` against `f2a865d`. (`bitflip.py`'s hash differs from git's stored copy only in line endings: Windows CRLF against LF.)
- **The run was done once, not twice.** The check for repeatability is the 9,600-row overlap per dataset, which is about 0.2% of the faults.
- The full `faults.csv` files are kept only on the PC, not in git.

## 3. Results by bit

Shares of all faults at each bit, network-wide (268,048 / 268,336 faults per bit). The last two columns are the exact damaging counts. Source: `per_bit.csv` in each run folder and [`logs/exhaustive_damage_tables.md`](logs/exhaustive_damage_tables.md).

| Bit | F-MNIST SDC % | CIFAR-10 SDC % | F-MNIST damaging | CIFAR-10 damaging |
|---|---|---|---|---|
| 0 | 6.9 | 13.2 | 0 | 0 |
| 1 | 9.0 | 17.1 | 0 | 0 |
| 2 | 11.4 | 21.2 | 0 | 0 |
| 3 | 13.6 | 25.6 | 0 | 0 |
| 4 | 15.7 | 30.2 | 0 | 0 |
| 5 | 17.7 | 35.2 | 0 | 0 |
| 6 | 19.7 | 41.1 | 0 | 0 |
| 7 | 22.1 | 48.6 | 0 | 0 |
| 8 | 26.1 | 57.8 | 0 | 3 |
| 9 | 33.5 | 68.3 | 2 | 33 |
| 10 | 45.0 | 77.9 | 17 | 207 |
| 11 | 55.7 | 85.0 | 123 | 3,176 |
| 12 | 87.9 | 94.9 | 3,360 | 20,046 |
| 13 | 61.7 | 87.1 | 702 | 2,699 |
| 14 | 98.3 (+1.5 non-finite) | 93.3 (+6.7 non-finite) | 126,537 | 172,548 |
| 15 (sign) | 67.5 | 89.5 | 82 | 1,638 |

- **Mantissa damage is very rare, but not zero:** 2 faults on Fashion-MNIST (both bit 9 in the stem) and 36 on CIFAR-10 (bits 8–9). The worst cost 32 and 25 images.
- **Bit 14 is masked in a few cases:** 527 on Fashion-MNIST (all in stage 3) and 7 on CIFAR-10.
- **Bit 14 damages 47.2% / 64.3% of the weights it hits.** Its median SDC drop is only 0.06 / 0.21 pp, because the outcomes split into two groups: almost no effect, or a collapse. The lowest accuracy after any bit-14 fault was 1.41% / 1.66%.

## 4. Where the faults are

### Number of weights against share of faults

Every weight gets 16 faults, so each group's share of the faults tested is exactly its share of the weights. The useful comparison is therefore with its share of the *SDC* and *damaging* faults:

| Group | % of weights (F / C) | % of SDC (F / C) | % of damaging (F / C) | % of non-finite (F / C) |
|---|---|---|---|---|
| stem + stage 1 | 5.2 / 5.3 | 8.9 / 8.2 | 6.1 / 9.0 | 7.9 / 6.5 |
| stage 2 | 18.9 / 18.9 | 30.0 / 24.8 | 19.0 / 23.2 | 27.2 / 13.4 |
| stage 3 | 75.6 / 75.6 | 60.9 / 66.8 | 74.3 / 67.3 | 59.5 / 77.6 |
| `fc` | 0.24 / 0.24 | 0.23 / 0.22 | 0.53 / 0.44 | 5.4 / 2.5 |

- **Yes, there is a relationship in the totals:** bigger groups contain more of the harmful faults. For damage on Fashion-MNIST, the three conv groups almost match their share of the weights.
- **It is not exactly proportional.** Per fault, the stem, stage 1 and stage 2 cause more SDC than stage 3. On CIFAR-10, they also cause more damage. `fc` has about twice its share of damage, and 22 / 10 times its share of non-finite outputs.
- **Size alone doesn't explain the differences per fault.** Over the 19 conv tensors, size against SDC share has a Spearman rank correlation of −0.93 / −0.95. For damaging share, it is −0.40 / −0.93. But in this network, smaller also means earlier.
- **The closest comparison at similar depth gives a mixed answer.** The first conv of stages 2 and 3 has half the weights of the others in its stage. On CIFAR-10 it does more damage (8.0% against 5.5%, and 5.8% against 4.0%). On Fashion-MNIST it doesn't (2.9% against 3.1%, and 3.0% against 3.0%). That conv is also the first in its stage and uses stride 2, so this doesn't separate out the effect of size.

### Rates per fault: the stem and `fc`

| | Faults (F / C) | Damaging % (F / C) | Non-finite % (F / C) | Bit-14 faults that are damaging (F / C) |
|---|---|---|---|---|
| **stem `conv1`** | 2,304 / 6,912 | **13.41 / 14.92** | 0.95 / 1.37 | **144 of 144 / 432 of 432** |
| **`fc`** | 10,240 / 10,240 | 6.72 / 8.69 | **2.09 / 4.32** | **640 of 640 / 640 of 640** |
| stem + stage 1 (group) | 223,488 / 228,096 | 3.60 / 7.88 | 0.14 / 0.51 | 7,590 of 13,968 / 12,464 of 14,256 |
| stage 2 | 811,008 / 811,008 | 3.06 / 5.74 | 0.13 / 0.30 | 24,459 of 50,688 / 38,987 of 50,688 |
| stage 3 | 3,244,032 / 3,244,032 | 3.00 / 4.16 | 0.07 / 0.43 | 93,848 of 202,752 / 120,457 of 202,752 |

**So is the final layer the highest?** It depends on what you compare:

- **Of the four groups, `fc` has the highest damaging share:** 6.72% on Fashion-MNIST and 8.69% on CIFAR-10. The other groups are at 3.0–3.6% and 4.2–7.9%.
- **Of the individual tensors, `fc` comes second.** The stem is highest on both datasets. In the group table, the stem's 144 / 432 weights are hidden among the 13,824 weights of stage 1.
- **`fc` has the highest *rate* of non-finite outputs of any tensor, but not the highest *count*.** Most of the count is in stage 3.
- **`fc` is not highest on SDC share:** 36.1% / 50.0%, against 62.9% / 85.8% for stem + stage 1.

### Why: bit 14 in each place

- **`fc`:** all 640 bit-14 flips are damaging on both datasets.
  - **The outcome follows from one line of arithmetic.** The score of one class changes by (w_new − w) × a_j, where a_j ≥ 0 is the `fc` input this weight multiplies. For bit 14, that predicts the class (SDC or non-finite) of all 640 faults on both datasets. For every bit-14 fault where the new weight is finite, the predicted accuracy is within one image of the measured one (632 / 603 faults).
  - **No ReLU comes after `fc` to cut off a large negative score.** A large positive score makes nearly every image that class. A large negative score means that class is almost never predicted.
  - **The non-finite outputs are mostly overflow:**

    | Cause of `fc`'s non-finite outputs | Fashion-MNIST | CIFAR-10 |
    |---|---|---|
    | 1 ≤ \|w\| < 2, so bit 14 makes the weight inf or NaN | 8 | 37 |
    | the weight stays finite, but a class score overflows FP16 | 206 | 405 |
    | total | 214 | 442 |

- **Other conv layers:** the sign rule from the Nov 23 analysis, sign(w) × sign(batch-norm γ), separates collapses from milder outcomes, but it isn't perfect:

  | Prediction (stem not included) | Fashion-MNIST | CIFAR-10 |
  |---|---|---|
  | "up": fell by more than 50 pp or became non-finite | 119,460 of 121,562 (98.3%) | 121,401 of 123,202 (98.5%) |
  | "down": damaging | 4,330 of 145,702 (3.0%) | 48,295 of 144,062 (33.5%) |
  | "down": in the 1–5 pp bin | 17 | 1,748 |
  | "down": in the bins above 5 pp (the largest is 20–50 pp) | 0 | 135 |
  | "down": non-finite | 0 | 1 |

  On CIFAR-10, a third of the "down" faults are damaging, usually by 0.1–1 pp. The rule therefore predicts *collapse* well, but not whether a fault is *damaging*.
- **Stem:** every bit-14 flip is damaging, whether the rule says "up" or "down". The stem reads normalized pixels, which can be negative. A huge weight can then give large positive values at some pixels whichever sign it has, and these pass the ReLU. That would explain why neither direction is safe. *We haven't measured the activations, so this explanation is untested.*

## 5. How good were the samples?

Full comparison: [`logs/exhaustive_vs_sampled.txt`](logs/exhaustive_vs_sampled.txt), made by [`src/compare_exact.py`](src/compare_exact.py).

**Network-wide.** Here each group's sampled share is weighted by its real size:

| | F-MNIST sampled | F-MNIST exact | CIFAR-10 sampled | CIFAR-10 exact |
|---|---|---|---|---|
| SDC % | 36.76 | 36.98 | 54.49 | 55.37 |
| Damaging % | 3.09 [2.67, 3.50] | 3.05 | 4.28 [3.82, 4.75] | 4.67 |
| Non-finite % | 0.020 | 0.093 | 0.226 | 0.419 |

The damaging intervals are the ones from the Nov 23 analysis, and both contain the exact value. Non-finite faults were badly underestimated. Few of the sampled faults in the conv groups were non-finite (stage 3 had 0 and 4), and those groups hold most of the weights.

**Did the sampled 95% Wilson intervals contain the exact value?**

| | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| SDC, by group | 4 of 4 | **3 of 4** (stage 2: exact 72.6%, interval [73.7, 77.1]) |
| Non-finite, by group | 4 of 4 | **3 of 4** (stage 3: exact 0.430%, just above the interval's top end, which rounds to 0.43%) |
| Damaging, by group | 4 of 4 | 4 of 4 |
| SDC, by bit | 16 of 16 | 16 of 16 |
| Damaging, by bit | 16 of 16 | 16 of 16 |
| SDC, by group and bit (64 cells) | 60 of 64 | 58 of 64 |

- **By bit:** the sampled shares count the four groups equally, so the check uses the exact shares averaged the same way. They should not be compared with the network-wide shares in section 3. For example, bit 0 on Fashion-MNIST has 16.0% SDC in the sample, 15.8% in the exact equal-group average and 6.9% network-wide. Many of the 16 damaging checks are easy to pass, because both the sample and the exact share are zero or close to it.
- **By group:** 22 of the 24 intervals contain the exact value. These intervals treat the 2,400 faults in a group as independent, but they come from only 150 weights, so they are generally too narrow. That can't be the whole explanation for CIFAR-10 stage 2: the analysis's wider interval, which resamples weights, was [73.2, 77.6] and misses 72.6% too. One sample can't tell us whether a particular miss was just bad luck.
- **By group and bit:** each of these cells has one fault per sampled weight, so that problem doesn't apply within a cell. For SDC, 118 of 128 cells (92%) contain the exact value. The cells in a group share the same 150 weights, so the misses aren't independent, and this is only a rough check of the 95% level.

## 6. Earlier statements that the full data changes

I haven't edited the two earlier files. These statements need a correction, or a note that they describe only the sample:

| Earlier statement | Full data |
|---|---|
| Results, finding 1: 47% / 64% of faults are SDC | True when the groups count equally. Network-wide: 37.0% / 55.4% |
| Results, finding 2: 4.1% / 6.3% are damaging or non-finite | The same issue. Network-wide: 3.05% / 4.67% |
| Results, finding 3 and analysis: bit 14 gives 93% / 79% of the damage | Network-wide: 96.7% / 86.1% |
| Results, finding 6 and section 5: non-finite outputs come mostly from `fc`. Analysis: `fc` gives 93% / 79% of them | Only when the groups count equally. `fc` has the highest *rate*, but 5.4% / 2.5% of the non-finite faults in the network. Stage 3 has 59.5% / 77.6% |
| Results, section 3: bit 12 has the most SDC | Network-wide, bit 14 has more on Fashion-MNIST (98.3% against 87.9%). Bit 12 is still highest on CIFAR-10 (94.9% against 93.3%) |
| Results, section 3: bit 14 never masks, and half of its faults or more are damaging SDC | It masks 527 / 7 faults. Damaging (large) SDC is 45.7% / 57.6% of its faults |
| Results, section 3: median bit-14 SDC drop 6.44 / 1.00 pp; worst accuracy 4.6% / 8.1% | Median 0.06 / 0.21 pp network-wide. Worst after any bit-14 fault: 1.41% / 1.66% |
| Results, section 5: on CIFAR-10, `fc` and stem + stage 1 tie on damage | `fc` is higher as a group (8.69% against 7.88%), but the stem tensor alone is 14.92% |
| Both: no mantissa fault is damaging | 2 / 36 are |
| Analysis, short answer 3: no "down" fault fell by 1 pp or more (Fashion-MNIST) or 5 pp or more (CIFAR-10) | 17 fell into the 1–5 pp bin on Fashion-MNIST. On CIFAR-10, 135 are in the bins above 5 pp, and 1 is non-finite |
| Analysis, short answer 2 and section 2: `fc` is the most fragile layer per weight | Not for damage: the stem's damaging share is 2.0 / 1.7 times as high |
| Analysis, short answer 1: the half-size first conv shows no consistent effect on damage, and differs in only one of four comparisons | It is higher in both CIFAR-10 stages and neither Fashion-MNIST stage, but this can't be separated from its position and stride |
| Analysis, section 1: size against damaging share −0.18 / −0.88 | −0.40 / −0.93 |

**What held up:**

- Damage is rare, and most of it is from bit 14.
- SDC is mostly tiny.
- The sample's network-wide damaging intervals contain the exact values.
- Every bit-14 fault in `fc` is damaging, and one line of arithmetic predicts its outcome.
- `fc`'s non-finite outputs are mostly overflow rather than inf/NaN weights.

## 7. Limits

- The counts are exact only for these two trained networks. A network trained again would have different weights and therefore different counts.
- Only conv and linear weights were tested, one bit at a time. Biases and batch-norm values were not.
- A fault is SDC if even one prediction changes. "Damaging" depends on the 0.1 pp cut-off. This matters most for the CIFAR-10 "down" faults, because many of them are in the 0.1–1 pp bin.
- **The damage tables include some wording meant for the sampled data.** The sentence "Groups were sampled equally, so the overall X% treats `fc` … like stage 3" is wrong for the full data. The numbers are not affected.

## 8. Reproduction

Run from `resnet20/`, using its own environment:

```
.venv\Scripts\python.exe src\resnet20_fault.py exhaustive --model logs\fmnist_train\model_fp32.pt --run-name exhaustive_fmnist
.venv\Scripts\python.exe src\resnet20_fault.py exhaustive --model logs\cifar10_train\model_fp32.pt --run-name exhaustive_cifar10
.venv\Scripts\python.exe src\resnet20_fault.py summarize logs\exhaustive_fmnist
.venv\Scripts\python.exe src\resnet20_fault.py summarize logs\exhaustive_cifar10
.venv\Scripts\python.exe src\resnet20_fault.py overlap logs\exhaustive_fmnist logs\fmnist_campaign_a
.venv\Scripts\python.exe src\resnet20_fault.py overlap logs\exhaustive_cifar10 logs\cifar10_campaign_a
.venv\Scripts\python.exe src\analyze_damage.py logs\exhaustive_fmnist\faults.csv logs\exhaustive_cifar10\faults.csv
.venv\Scripts\python.exe src\compare_exact.py
```

The last two commands print their output. It is saved in `logs/exhaustive_damage_tables.md` (with full paths shortened, and the lines about figure files removed) and `logs/exhaustive_vs_sampled.txt`. The `lo` / `hi` columns in the full runs' `per_*.csv` files and the error bars in `per_bit.png` are Wilson intervals added automatically by `summarize`. Ignore them: every fault was counted, so these shares have no sampling error.
