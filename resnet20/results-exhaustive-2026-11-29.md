# Every single-bit weight fault in ResNet-20: exact results (Nov 29, 2026)

We flipped every bit of every convolution and linear weight, one at a time, in both trained networks. Each fault was run on all 10,000 test images. These are exact counts for these two trained networks, so they have no sampling error.

This note covers only what the full runs found. How these results compare with last week's 9,600-fault samples, and which of last week's explanations hold up, is in [`hypotheses-check-2026-11-30.md`](hypotheses-check-2026-11-30.md). (Updated Nov 30: figures and tables added; the comparison sections moved to that note.)

How the runs and the analysis were done, step by step: [`procedure-week3.md`](procedure-week3.md).

**Words used** (same as before): **SDC** = all scores finite, but at least one of the 10,000 predictions changed. **Large SDC** = SDC where accuracy fell by more than 0.1 pp (more than 10 images). **Damaging** = large SDC or non-finite.

## 1. Main findings

| | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| Faults (weights × 16 bits) | 4,288,768 | 4,293,376 |
| Masked | 2,698,822 (62.93%) | 1,898,103 (44.21%) |
| SDC | 1,585,951 (36.98%) | 2,377,298 (55.37%) |
| Non-finite (all from bit 14) | 3,995 (0.09%) | 17,975 (0.42%) |
| **Damaging** | **130,823 (3.05%)** | **200,350 (4.67%)** |

1. **37% (Fashion-MNIST) and 55% (CIFAR-10) of all single-bit weight faults are SDC.** These are lower than last week's 47% / 64%, because last week's totals counted the four layer groups equally and stage 3, which holds 76% of the weights, has the lowest SDC share. See the [hypotheses note](hypotheses-check-2026-11-30.md#2-the-weighting-error-in-last-weeks-totals).
2. **Most SDC is still tiny.** In 92.0% (Fashion-MNIST) and 92.3% (CIFAR-10) of SDC faults, accuracy fell by at most 10 images or went up.
3. **Bit 14 causes 96.7% / 86.1% of all damaging faults.** Bit 12 is next, with 2.6% / 10.0%.
4. **The most fragile layer is the first one (the stem, `conv1`), then the final layer (`fc`).** 13.4% / 14.9% of the stem's faults are damaging, 2.0 / 1.7 times the share in `fc` (section 4).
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
- **The CIFAR-10 run is marked `git_dirty: true`.** An uncommitted row in the work log (now [`work-log.md`](work-log.md)) is the likely cause: on Nov 29 it was the only modified tracked file. Git can't show what was modified when the run started. But the SHA-256 hashes of `resnet20_fault.py`, `bitflip.py` and `resnet20.json` recorded at the start are the same as those of the clean Fashion-MNIST run. On Nov 29, git showed no changes in `src/` or `configs/` against `f2a865d`. (`bitflip.py`'s hash differs from git's stored copy only in line endings: Windows CRLF against LF.)
- **The run was done once, not twice.** The check for repeatability is the 9,600-row overlap per dataset, which is about 0.2% of the faults.
- The full `faults.csv` files (about 360 MB each) are too large for git. They are kept on the PC, and a compressed copy is in a shared Google Drive folder as 6 parts per dataset, split by layer group. Joined in order, the parts give back a file with the SHA-256 above.

## 3. Results by bit

![Stacked bars per bit: masked, small SDC, large SDC, non-finite, for the full runs](figures/exh2_outcomes_by_bit.png)

**What it shows:** one bar per bit position, for every weight in the network; top panel Fashion-MNIST, bottom panel CIFAR-10. Each bar is all the faults at that bit, split by outcome, so it adds up to 100%. Gray is masked. Light blue is SDC where accuracy fell by at most 10 images or rose. Dark blue is SDC where it fell by more. Orange is non-finite.

**What we see:** gray shrinks steadily through the mantissa (bits 0–9). Damage (dark blue and orange) stays close to zero until the exponent, and nearly all of it is at bit 14.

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

### The counts behind the figure

**Fashion-MNIST** (268,048 faults per bit)

| Bit | Masked | SDC, small | SDC, large | Non-finite |
|---|---|---|---|---|
| 0 | 249,685 (93.1%) | 18,363 (6.85%) | 0 (0%) | 0 (0%) |
| 1 | 243,885 (91.0%) | 24,163 (9.01%) | 0 (0%) | 0 (0%) |
| 2 | 237,510 (88.6%) | 30,538 (11.4%) | 0 (0%) | 0 (0%) |
| 3 | 231,558 (86.4%) | 36,490 (13.6%) | 0 (0%) | 0 (0%) |
| 4 | 225,886 (84.3%) | 42,162 (15.7%) | 0 (0%) | 0 (0%) |
| 5 | 220,592 (82.3%) | 47,456 (17.7%) | 0 (0%) | 0 (0%) |
| 6 | 215,371 (80.3%) | 52,677 (19.7%) | 0 (0%) | 0 (0%) |
| 7 | 208,736 (77.9%) | 59,312 (22.1%) | 0 (0%) | 0 (0%) |
| 8 | 198,202 (73.9%) | 69,846 (26.1%) | 0 (0%) | 0 (0%) |
| 9 | 178,377 (66.5%) | 89,669 (33.5%) | 2 (0.001%) | 0 (0%) |
| 10 | 147,443 (55.0%) | 120,588 (45.0%) | 17 (0.006%) | 0 (0%) |
| 11 | 118,814 (44.3%) | 149,111 (55.6%) | 123 (0.046%) | 0 (0%) |
| 12 | 32,428 (12.1%) | 232,260 (86.6%) | 3,360 (1.25%) | 0 (0%) |
| 13 | 102,709 (38.3%) | 164,637 (61.4%) | 702 (0.262%) | 0 (0%) |
| 14 | 527 (0.197%) | 140,984 (52.6%) | 122,542 (45.7%) | 3,995 (1.49%) |
| 15 | 87,099 (32.5%) | 180,867 (67.5%) | 82 (0.031%) | 0 (0%) |

**CIFAR-10** (268,336 faults per bit)

| Bit | Masked | SDC, small | SDC, large | Non-finite |
|---|---|---|---|---|
| 0 | 232,935 (86.8%) | 35,401 (13.2%) | 0 (0%) | 0 (0%) |
| 1 | 222,567 (82.9%) | 45,769 (17.1%) | 0 (0%) | 0 (0%) |
| 2 | 211,334 (78.8%) | 57,002 (21.2%) | 0 (0%) | 0 (0%) |
| 3 | 199,728 (74.4%) | 68,608 (25.6%) | 0 (0%) | 0 (0%) |
| 4 | 187,338 (69.8%) | 80,998 (30.2%) | 0 (0%) | 0 (0%) |
| 5 | 173,999 (64.8%) | 94,337 (35.2%) | 0 (0%) | 0 (0%) |
| 6 | 158,073 (58.9%) | 110,263 (41.1%) | 0 (0%) | 0 (0%) |
| 7 | 137,981 (51.4%) | 130,355 (48.6%) | 0 (0%) | 0 (0%) |
| 8 | 113,191 (42.2%) | 155,142 (57.8%) | 3 (0.001%) | 0 (0%) |
| 9 | 85,143 (31.7%) | 183,160 (68.3%) | 33 (0.012%) | 0 (0%) |
| 10 | 59,265 (22.1%) | 208,864 (77.8%) | 207 (0.077%) | 0 (0%) |
| 11 | 40,155 (15.0%) | 225,005 (83.9%) | 3,176 (1.18%) | 0 (0%) |
| 12 | 13,609 (5.07%) | 234,681 (87.5%) | 20,046 (7.47%) | 0 (0%) |
| 13 | 34,527 (12.9%) | 231,110 (86.1%) | 2,699 (1.01%) | 0 (0%) |
| 14 | 7 (0.003%) | 95,781 (35.7%) | 154,573 (57.6%) | 17,975 (6.70%) |
| 15 | 28,251 (10.5%) | 238,447 (88.9%) | 1,638 (0.610%) | 0 (0%) |

## 4. Where the faults are

### The layers and their groups

ResNet-20 has 20 weight layers: the first convolution (the stem), three stages of 3 blocks with 2 convolutions each, and the final linear layer (`fc`). Every convolution is 3 × 3, so a layer has 9 × channels in × channels out weights.

| Group | Layers (names in the code) | Channels in → out | Weights per layer | Weights in the group (F / C) |
|---|---|---|---|---|
| stem + stage 1 | stem: `conv1` | 1 or 3 → 16 | 144 / 432 | 13,968 / 14,256 |
| | 6 convolutions: `layer1.0` to `layer1.2`, `conv1` and `conv2` | 16 → 16 | 2,304 | |
| stage 2 | first convolution: `layer2.0.conv1` | 16 → 32 | 4,608 | 50,688 |
| | the other 5 convolutions of `layer2` | 32 → 32 | 9,216 | |
| stage 3 | first convolution: `layer3.0.conv1` | 32 → 64 | 18,432 | 202,752 |
| | the other 5 convolutions of `layer3` | 64 → 64 | 36,864 | |
| final layer | `fc` | 64 → 10 classes | 640 | 640 |

Stage 3 holds 75.6% of the weights, stage 2 18.9%, stem + stage 1 5.2% / 5.3% and `fc` 0.24%.

### Every layer

![SDC, damaging and non-finite share for each of the 20 layers](figures/exh4_by_layer.png)

**What it shows:** one pair of bars per layer, in order from the input (top) to the output (bottom): blue Fashion-MNIST, red CIFAR-10. The three panels are the share of that layer's faults that are SDC, damaging and non-finite. **The three panels have different scales.** "Stage 2 · 1.2" means stage 2, block 1, second convolution.

**What we see:**

- **SDC falls with depth**, from 81% / 93% in the stem to 19% / 30% in the last convolution.
- **Damage is highest in the stem (13.4% / 14.9%), then in `fc` (6.7% / 8.7%).** The other layers are at 2.9–4.1% on Fashion-MNIST and 3.0–8.4% on CIFAR-10.
- **`fc` has the highest non-finite rate** (2.1% / 4.3%).

| Layer | Weights (F / C) | SDC % (F / C) | Damaging % (F / C) | Non-finite % (F / C) |
|---|---|---|---|---|
| stem (`conv1`) | 144 / 432 | 81.3 / 92.9 | 13.4 / 14.9 | 0.955 / 1.37 |
| stage 1, block 1, conv 1 | 2,304 | 62.9 / 85.7 | 3.36 / 8.19 | 0.095 / 0.315 |
| stage 1, block 1, conv 2 | 2,304 | 64.2 / 85.7 | 3.86 / 8.41 | 0.111 / 0.591 |
| stage 1, block 2, conv 1 | 2,304 | 65.0 / 86.9 | 2.96 / 7.20 | 0.231 / 0.602 |
| stage 1, block 2, conv 2 | 2,304 | 61.4 / 85.0 | 3.83 / 6.94 | 0.043 / 0.320 |
| stage 1, block 3, conv 1 | 2,304 | 62.3 / 86.2 | 2.88 / 8.32 | 0.271 / 0.743 |
| stage 1, block 3, conv 2 | 2,304 | 60.4 / 83.6 | 4.10 / 6.90 | 0.043 / 0.326 |
| stage 2, block 1, conv 1 | 4,608 | 61.1 / 85.3 | 2.89 / 8.01 | 0.401 / 0.633 |
| stage 2, block 1, conv 2 | 9,216 | 61.9 / 76.1 | 3.35 / 5.87 | 0.013 / 0.195 |
| stage 2, block 2, conv 1 | 9,216 | 59.1 / 73.2 | 2.91 / 5.80 | 0.294 / 0.482 |
| stage 2, block 2, conv 2 | 9,216 | 58.3 / 71.5 | 3.21 / 5.27 | 0.001 / 0.071 |
| stage 2, block 3, conv 1 | 9,216 | 58.0 / 72.2 | 2.96 / 5.64 | 0.227 / 0.513 |
| stage 2, block 3, conv 2 | 9,216 | 55.0 / 63.7 | 2.97 / 5.01 | 0.001 / 0.060 |
| stage 3, block 1, conv 1 | 18,432 | 50.8 / 60.9 | 3.03 / 5.76 | 0.304 / 0.492 |
| stage 3, block 1, conv 2 | 36,864 | 34.9 / 56.0 | 3.08 / 4.74 | 0.015 / 0.076 |
| stage 3, block 2, conv 1 | 36,864 | 32.1 / 52.7 | 3.10 / 4.18 | 0.125 / 0.582 |
| stage 3, block 2, conv 2 | 36,864 | 26.5 / 49.6 | 2.94 / 3.93 | 0.021 / 0.332 |
| stage 3, block 3, conv 1 | 36,864 | 26.3 / 50.8 | 2.96 / 4.16 | 0.038 / 0.662 |
| stage 3, block 3, conv 2 | 36,864 | 18.5 / 29.6 | 2.90 / 2.98 | 0.052 / 0.467 |
| final layer (`fc`) | 640 | 36.1 / 50.0 | 6.72 / 8.69 | 2.09 / 4.32 |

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

## 5. Limits

- The counts are exact only for these two trained networks. A network trained again would have different weights and therefore different counts.
- Only conv and linear weights were tested, one bit at a time. Biases and batch-norm values were not.
- A fault is SDC if even one prediction changes. "Damaging" depends on the 0.1 pp cut-off. This matters most for the CIFAR-10 "down" faults, because many of them are in the 0.1–1 pp bin.
- **The damage tables include some wording meant for the sampled data.** The sentence "Groups were sampled equally, so the overall X% treats `fc` … like stage 3" is wrong for the full data. The numbers are not affected.

## 6. Reproduction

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
.venv\Scripts\python.exe src\make_figures_exhaustive.py
```

`analyze_damage.py` and `compare_exact.py` print their output. It is saved in `logs/exhaustive_damage_tables.md` (with full paths shortened, and the lines about figure files removed) and `logs/exhaustive_vs_sampled.txt`. `make_figures_exhaustive.py` writes the figures `figures/exh1` to `exh6` and `figures/exhaustive_numbers.json`, which holds the numbers behind this note's tables. The `lo` / `hi` columns in the full runs' `per_*.csv` files and the error bars in `per_bit.png` are Wilson intervals added automatically by `summarize`. Ignore them: every fault was counted, so these shares have no sampling error.
