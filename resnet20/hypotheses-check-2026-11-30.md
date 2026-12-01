# Which of last week's conclusions hold up? ResNet-20 bit-flip study (Nov 30, 2026)

Last week's results came from a sample of 600 weights per network. This week we tested every weight. This note goes through what last week's two write-ups said and marks each statement as confirmed or not, using the full data and a small extra test on the GPU.

**Start here if you want something else:**

- **This week's results on their own:** [`results-exhaustive-2026-11-29.md`](results-exhaustive-2026-11-29.md)
- **Last week's results (the sample):** [`results-2026-11-20.md`](results-2026-11-20.md), called **R** below
- **Last week's damage analysis (the sample):** [`analysis-damage-2026-11-23.md`](analysis-damage-2026-11-23.md), called **A** below
- **What we did, step by step:** [`procedure-week2.md`](procedure-week2.md) (last week's sample) and [`procedure-week3.md`](procedure-week3.md) (this week's full run and the tests in this note)
- **Project overview:** [`README.md`](README.md)
- **Every number behind this note:** [`logs/hypotheses_check.md`](logs/hypotheses_check.md), [`logs/exhaustive_vs_sampled.txt`](logs/exhaustive_vs_sampled.txt), [`logs/exhaustive_damage_tables.md`](logs/exhaustive_damage_tables.md)

**Words used:** **SDC** = all output scores finite, but at least one of the 10,000 predictions changed. **Damaging** = SDC where accuracy fell by more than 10 images (0.1 pp), or a non-finite output. Numbers written `a / b` are Fashion-MNIST / CIFAR-10. For a convolution weight, a bit-14 flip is called **"up"** when the sign of the weight times the sign of the batch-norm scale after it is positive, and **"down"** when it is negative (from A, section 3).

**The four verdicts:**

- **Confirmed:** the full data agrees.
- **Confirmed, with a correction:** the idea holds, but a number or a detail changes.
- **Not confirmed:** the full data contradicts it.
- **Can't be tested yet:** nothing we have can settle it.

## 1. Scorecard

Of the 33 statements below, 16 are confirmed, 7 are confirmed with a correction, 8 are not confirmed and 2 can't be tested yet.

### Totals and bits

| # | Last week's statement | Verdict | What the full data says |
|---|---|---|---|
| T1 | 47% / 64% of faults are SDC, and 4.1% / 6.3% are damaging (R, findings 1–2) | **Not confirmed** as totals for the network | 37.0% / 55.4% and 3.05% / 4.67%. Last week's totals counted the four layer groups equally (section 2) |
| T2 | Weighted by layer size, about 3.1% / 4.3% of all faults are damaging, and two-thirds to three-quarters of them are in stage 3 (A, short answer 2) | **Confirmed** | 3.05% / 4.67%, both inside A's intervals. Stage 3 has 74.3% / 67.3% of the damaging faults |
| T3 | Almost all SDC is tiny: in 93% / 92% of SDC faults, accuracy fell by at most 10 images or rose (R, finding 2) | **Confirmed** | 92.0% / 92.3% |
| T4 | The most common SDC outcome on Fashion-MNIST is accuracy going *up* by one image (R, section 6) | **Confirmed**, and true for CIFAR-10 too | Up by exactly one image: 52.5% / 39.2% of SDC faults. Accuracy rose in 74.8% / 53.9% of them (section 4) |
| T5 | Bit 14 gives 93% / 79% of the damaging faults and all the non-finite outputs (R, finding 3) | **Confirmed, with a correction** | 96.7% / 86.1%. No non-finite fault at any other bit |
| T6 | No mantissa fault is damaging (R, section 3; A) | **Not confirmed** (nearly true) | 2 / 36 are, out of 2.68 million. Each lost 11–32 images |
| T7 | Bit 14 never masks (R, section 3) | **Not confirmed** (nearly true) | 527 / 7 faults are masked. All are "down" flips of very small weights |
| T8 | Bit 12 has the most SDC (R, section 3) | **Confirmed, with a correction** | True on CIFAR-10 (94.9% against 93.3% for bit 14). On Fashion-MNIST bit 14 is higher (98.3% against 87.9%) |
| T9 | The sign bit gives SDC in 77% / 95% of faults, almost all of it small (R, section 3) | **Confirmed, with a correction** | 67.5% / 89.5% of faults. Only 0.03% / 0.61% of sign-bit faults are damaging |
| T10 | Bit-14 damage is all-or-nothing, so it should be reported as two groups, not as a median (A, section 3) | **Confirmed** | Figure H2. The medians themselves don't carry over: 6.44 / 1.00 pp in R, about 9 pp in A, 0.06 / 0.21 pp in the full data |

### Which way the flip goes

| # | Last week's statement | Verdict | What the full data says |
|---|---|---|---|
| D1 | Bit 12 gives so much SDC because it usually multiplies the weight by 16. Bit 13 gives less because it usually divides by 256 (R, section 3) | **Confirmed** | Bit 12 makes the weight bigger in 81% / 76% of weights; bit 13 makes it smaller in 88% / 92%. At every exponent bit, growing the weight gives more SDC and far more damage than shrinking it (section 5) |
| D2 | Bit 14 was 0 in every weight, so it multiplies by 65,536, except that weights between 1 and 2 in size become NaN (R; A, section 3) | **Confirmed** | No weight in either network is 2 or more in size. 15 / 56 are between 1 and 2, and all of them give a non-finite output |

### Where in the network

| # | Last week's statement | Verdict | What the full data says |
|---|---|---|---|
| W1 | SDC is highest near the input and falls with depth (R, section 5) | **Confirmed** | From 81% / 93% in the first layer to 19% / 30% in the last convolution |
| W2 | …because an early weight is used at every pixel position of the image (R, section 5) | **Not confirmed** as the cause | SDC doesn't step down where the image grid shrinks, and it falls steadily inside stage 3, where the grid stays the same (section 6) |
| W3 | Low-bit SDC (bits 0–2) comes almost entirely from the stem, stage 1 and stage 2 (R, finding 4) | **Confirmed, with a correction** | True on Fashion-MNIST (91% of it). On CIFAR-10 those layers give 63%; stage 3 gives 37%, because it is so large |
| W4 | CIFAR-10 masks fewer faults than Fashion-MNIST at every bit and in every group (R, finding 5) | **Confirmed** | At all 16 bits, in all 4 groups and in all 20 layers |
| W5 | The final layer is the most fragile layer (R, section 5; A, section 2) | **Not confirmed** | The first layer is: 13.4% / 14.9% of its faults are damaging, against 6.7% / 8.7% in the final layer. The final layer is the highest of the four *groups* |
| W6 | Non-finite outputs come mostly from the final layer (R, finding 6; A: 93% / 79% of them) | **Not confirmed** | It has the highest *rate* (2.1% / 4.3% of its faults), but only 5.4% / 2.5% of the network's non-finite faults. Stage 3 has 59.5% / 77.6% |
| W7 | A layer's damaging share is mostly its share of "up" weights divided by 16 (A, section 1) | **Not confirmed** | That share is nearly the same in every layer (41–50%), so it can't explain the differences. They come from the "down" flips (section 7) |
| W8 | Layer size doesn't explain fragility (A, section 1) | **Can't be tested yet** | In this network the smaller layers are also the earlier ones. The half-size layers are more fragile on CIFAR-10 and not on Fashion-MNIST, and they differ in other ways too |

### How bit 14 does its damage

| # | Last week's statement | Verdict | What the full data says |
|---|---|---|---|
| M1 | "Up" flips wreck the network (A, section 3) | **Confirmed** | 98.3% / 98.5% of them cost more than 50 pp or give a non-finite output |
| M2 | "Down" flips barely matter: none cost 1 pp on Fashion-MNIST or 5 pp on CIFAR-10 (A, short answer 3) | **Not confirmed** | 3.0% / 33.5% of "down" flips are damaging. 17 cost 1–5 pp on Fashion-MNIST. On CIFAR-10, 135 cost more than 5 pp and 1 is non-finite |
| M3 | "Down" damage is more common in the early layers (A, section 3) | **Confirmed** | On CIFAR-10 it falls from 56–91% of "down" flips in stage 1 to 0.8–22% in the last two blocks |
| M4 | The huge value either passes the next ReLU or is cut off by it (A, section 5: untested) | **Confirmed** on 120 faults per dataset | New GPU test: every "up" flip tested on Fashion-MNIST, and 58 of 60 on CIFAR-10, put a huge positive value into the network. No "down" flip did (section 7) |
| M5 | The first layer is always damaged because its input can be negative (results note: untested) | **Confirmed** on 40 faults per dataset | 60% / 52% of the first layer's inputs are negative. Both directions gave huge positive values in 39 of 40 faults on each dataset |
| M6 | A "down" flip costs what losing one channel costs, and more so early in the network (A, section 5: untested guess) | **Confirmed, with a correction** | Losing a channel does cost more early on. But on CIFAR-10 a "down" flip costs *less* than switching the channel off (small test, 26 / 28 faults) |
| M7 | Every bit-14 flip in the final layer is damaging, and one line of arithmetic predicts its outcome (A, section 4) | **Confirmed** | 640 of 640 on both datasets. The arithmetic gives the right class for all of them, and the accuracy to within one image |
| M8 | In the final layer, a positive weight leaves about 10% accuracy and a negative one costs about 9 pp (A, section 4) | **Confirmed** | Median accuracy 10.1% / 10.1% for positive weights; 83.9% / 82.4% for negative ones (a loss of 9.5 / 9.0 pp) |
| M9 | The final layer's non-finite outputs are mostly overflow, not NaN weights; about a third / two-thirds of its bit-14 flips overflow (A, section 4) | **Confirmed** | Overflow 206 / 405, NaN weights 8 / 37. That is 32.6% / 67.2% of the flips with a finite new weight |
| M10 | A non-finite fault leaves accuracy either near 10% or at 82–87% (R, section 3) | **Confirmed, with a correction** | 93% are at 15% or below. The group above 80% (2.6% / 1.4%) is all in the final layer. Another 4.1% / 5.2% land in between |

### The sample and Week 1

| # | Last week's statement | Verdict | What the full data says |
|---|---|---|---|
| S1 | 600 weights are enough: a share per bit is good to about ±3–4 points (R, "How to read this report") | **Confirmed**, for what the sample measured | All 16 per-bit intervals on both datasets contain the exact value, and 22 of 24 per-group intervals (section 3). The sample could not see small layers or rare events |
| S2 | ResNet-20 has more SDC than Week 1's network at almost every bit, and all three networks peak at bit 12 (R, section 4) | **Confirmed, with a correction** | With every weight counted once, both ResNet-20 networks are above Week 1 at every bit except bit 14 on CIFAR-10. Only CIFAR-10 peaks at bit 12; the other two peak at bit 14 (section 8) |
| S3 | Why CIFAR-10 is more sensitive (colour input, harder task, more borderline images), and whether any of this carries over to VGG (A, section 6) | **Can't be tested yet** | Nothing in these runs separates those reasons, and we have no VGG data |

## 2. The weighting error in last week's totals

**What we did last week.** We drew 150 weights from each of four layer groups, so each group was a quarter of the 9,600 faults. We then reported plain percentages of those 9,600 faults as if they described the whole network. R's section on limits did say that the totals give each group equal weight, but the headline findings and every pooled table didn't account for it.

**Why that was wrong.** The groups are very different sizes:

| Group | Weights (F / C) | Share of the network's weights | Share of the sampled faults | Counted in the sample |
|---|---|---|---|---|
| stem + stage 1 | 13,968 / 14,256 | 5.21% / 5.31% | 25% | 4.8× too much |
| stage 2 | 50,688 / 50,688 | 18.9% / 18.9% | 25% | 1.3× too much |
| stage 3 | 202,752 / 202,752 | 75.6% / 75.6% | 25% | 3.0× too little |
| final layer (`fc`) | 640 / 640 | 0.239% / 0.239% | 25% | 104.7× too much |

So the final layer counted about 100 times more than it should, and stage 3, which holds three-quarters of the weights and is the least sensitive group, counted 3 times less.

**What the totals should have been.** The same faults, counted three ways:

| | | Nov 18 sample, as reported | Full run, groups counted equally | Full run, every weight |
|---|---|---|---|---|
| SDC % | Fashion-MNIST | 47.1 | 46.9 | **37.0** |
| SDC % | CIFAR-10 | 64.3 | 64.3 | **55.4** |
| Damaging % | Fashion-MNIST | 4.06 | 4.09 | **3.05** |
| Damaging % | CIFAR-10 | 6.25 | 6.62 | **4.67** |
| Non-finite % | Fashion-MNIST | 0.604 | 0.610 | **0.093** |
| Non-finite % | CIFAR-10 | 1.33 | 1.39 | **0.419** |

![Totals: the sample as reported, the full run with groups counted equally, the full run over every weight](figures/exh1_totals.png)

**How to read the figure:** each panel is one outcome. The gray and green bars count the four groups equally; the blue bar counts every weight once. Gray against green shows how good the sample was. Green against blue shows what the weighting does. The three panels have different scales.

**What we see:**

- **The sample itself was accurate.** Gray and green nearly match everywhere.
- **The weighting is what moves the totals.** SDC drops by 9 to 10 points, damage by about a quarter, and non-finite outputs by a factor of 3 to 7.

**The fix we could have made last week** was to weight each group's share by its real size. The same sampled data then gives:

| | F-MNIST: sample as reported | F-MNIST: sample weighted by size | F-MNIST: full run | CIFAR-10: sample as reported | CIFAR-10: sample weighted by size | CIFAR-10: full run |
|---|---|---|---|---|---|---|
| SDC % | 47.1 | 36.8 | 37.0 | 64.3 | 54.5 | 55.4 |
| Damaging % | 4.06 | 3.09 | 3.05 | 6.25 | 4.28 | 4.67 |
| Non-finite % | 0.604 | 0.020 | 0.093 | 1.33 | 0.226 | 0.419 |

That gets SDC and damage close. It still underestimates non-finite outputs badly, because the 2,400 sampled faults in stage 3 caught only 0 / 4 of them.

**What the error affects:**

- **Affected:** every total, and every per-bit share, in R and A that pools the four groups. That includes "47% / 64% SDC", "4.1% / 6.3% damaging", "bit 14 gives 93% / 79% of the damage" and "non-finite outputs come mostly from the final layer".
- **Not affected:** anything reported for one group at a time, and A's size-weighted estimate (T2), which already made this correction.

**The same issue is in Week 1.** Week 1 drew 150 weights from each of two weight matrices, one with 100,352 weights and one with 1,280. Its reported 26.3% SDC counts them equally. Weighted by size it is 18.9% (section 8).

**Was drawing equally from each group a mistake?** No. It was a deliberate choice, so that the small early layers and the final layer got enough faults to measure. The mistake was reporting the pooled percentages without weights.

## 3. Was the sample accurate?

Yes, for the question it asked. It was not able to see everything.

**By bit.** The sample's per-bit shares count the groups equally, so they are compared with the full run counted the same way.

![SDC by bit: the sample with its interval, the full run counted the same way, and the full run over every weight](figures/exh3_sdc_by_bit_sample_vs_full.png)

**How to read it:** the open circle with a vertical line is the sample's estimate and its 95% interval. The green diamond is the exact value with the groups counted equally. The blue line is the exact value with every weight counted once.

**What we see:** the diamond is inside the sample's interval at all 16 bits on both datasets. The blue line is lower at every bit except bit 14.

| Bit | F-MNIST sample [95% interval] | F-MNIST full, equal groups | F-MNIST full, every weight | CIFAR-10 sample [95% interval] | CIFAR-10 full, equal groups | CIFAR-10 full, every weight |
|---|---|---|---|---|---|---|
| 0 | 16.0 [13.3, 19.1] | 15.8 | **6.9** | 24.2 [20.9, 27.7] | 24.6 | **13.2** |
| 1 | 21.3 [18.2, 24.8] | 18.9 | **9.0** | 29.7 [26.2, 33.4] | 29.1 | **17.1** |
| 2 | 22.8 [19.7, 26.4] | 22.1 | **11.4** | 36.3 [32.6, 40.3] | 33.5 | **21.2** |
| 3 | 24.2 [20.9, 27.7] | 24.4 | **13.6** | 37.5 [33.7, 41.4] | 38.3 | **25.6** |
| 4 | 26.5 [23.1, 30.2] | 26.8 | **15.7** | 41.0 [37.1, 45.0] | 42.5 | **30.2** |
| 5 | 30.2 [26.6, 34.0] | 28.5 | **17.7** | 46.7 [42.7, 50.7] | 48.3 | **35.2** |
| 6 | 32.8 [29.2, 36.7] | 31.3 | **19.7** | 53.8 [49.8, 57.8] | 55.2 | **41.1** |
| 7 | 32.3 [28.7, 36.2] | 35.4 | **22.1** | 63.3 [59.4, 67.1] | 63.5 | **48.6** |
| 8 | 41.5 [37.6, 45.5] | 40.8 | **26.1** | 72.2 [68.4, 75.6] | 71.8 | **57.8** |
| 9 | 51.5 [47.5, 55.5] | 48.8 | **33.5** | 79.3 [75.9, 82.4] | 79.9 | **68.3** |
| 10 | 58.3 [54.3, 62.2] | 59.8 | **45.0** | 88.7 [85.9, 91.0] | 87.4 | **77.9** |
| 11 | 69.3 [65.5, 72.9] | 69.1 | **55.7** | 91.7 [89.2, 93.6] | 92.2 | **85.0** |
| 12 | 90.7 [88.1, 92.7] | 90.5 | **87.9** | 96.7 [94.9, 97.8] | 96.9 | **94.9** |
| 13 | 69.0 [65.2, 72.6] | 70.1 | **61.7** | 93.8 [91.6, 95.5] | 93.3 | **87.1** |
| 14 | 90.3 [87.7, 92.4] | 90.2 | **98.3** | 78.7 [75.2, 81.8] | 77.8 | **93.3** |
| 15 | 77.3 [73.8, 80.5] | 77.7 | **67.5** | 95.2 [93.1, 96.6] | 94.7 | **89.5** |

**By group.** Inside one group there is no weighting issue, so the sample and the full run compare directly.

![By layer group: the sample's estimate with its interval against the exact share](figures/exh5_groups_sample_vs_full.png)

**Fashion-MNIST**

| | Group | Sample % | 95% interval | Full run % | Inside? |
|---|---|---|---|---|---|
| SDC | stem + stage 1 | 63.2 | 61.2–65.1 | **62.9** | yes |
|  | stage 2 | 59.7 | 57.7–61.6 | **58.7** | yes |
|  | stage 3 | 29.2 | 27.4–31.1 | **29.8** | yes |
|  | final layer (`fc`) | 36.5 | 34.6–38.4 | **36.1** | yes |
| Damaging | stem + stage 1 | 3.25 | 2.61–4.04 | **3.60** | yes |
|  | stage 2 | 2.83 | 2.24–3.58 | **3.06** | yes |
|  | stage 3 | 3.12 | 2.50–3.90 | **3.00** | yes |
|  | final layer (`fc`) | 7.04 | 6.09–8.14 | **6.72** | yes |
| Non-finite | stem + stage 1 | 0.125 | 0.043–0.367 | **0.141** | yes |
|  | stage 2 | 0.042 | 0.007–0.236 | **0.134** | yes |
|  | stage 3 | 0 | 0–0.160 | **0.073** | yes |
|  | final layer (`fc`) | 2.25 | 1.73–2.92 | **2.09** | yes |

**CIFAR-10**

| | Group | Sample % | 95% interval | Full run % | Inside? |
|---|---|---|---|---|---|
| SDC | stem + stage 1 | 85.5 | 84.0–86.9 | **85.8** | yes |
|  | stage 2 | 75.5 | 73.7–77.1 | **72.6** | **no** |
|  | stage 3 | 47.1 | 45.1–49.1 | **48.9** | yes |
|  | final layer (`fc`) | 49.1 | 47.1–51.1 | **50.0** | yes |
| Damaging | stem + stage 1 | 7.83 | 6.82–8.98 | **7.88** | yes |
|  | stage 2 | 5.54 | 4.70–6.53 | **5.74** | yes |
|  | stage 3 | 3.71 | 3.02–4.54 | **4.16** | yes |
|  | final layer (`fc`) | 7.92 | 6.90–9.07 | **8.69** | yes |
| Non-finite | stem + stage 1 | 0.667 | 0.411–1.08 | **0.510** | yes |
|  | stage 2 | 0.292 | 0.141–0.601 | **0.298** | yes |
|  | stage 3 | 0.167 | 0.065–0.428 | **0.430** | **no** |
|  | final layer (`fc`) | 4.21 | 3.48–5.09 | **4.32** | yes |

- **22 of the 24 intervals contain the exact value.** Both misses are on CIFAR-10: stage 2 SDC, and stage 3 non-finite (0.430% against an interval that ends at 0.428%).
- **The intervals are a little too narrow.** They treat a group's 2,400 faults as independent, but those came from only 150 weights.
- **By group and bit together** (64 cells per dataset, 150 faults each), the SDC interval contains the exact value in 60 / 58 cells.

**What the sample could not see:**

- **Small layers.** The first layer has 144 / 432 weights, and the sample drew 1 / 3 of them. That is why last week missed that it is the most fragile layer (W5).
- **Rare events in big groups.** Non-finite outputs in stage 3 are 0.07% / 0.43% of its faults. A sample of 2,400 can't measure that.
- **Rare exceptions.** The 2 / 36 damaging mantissa faults and the 527 / 7 masked bit-14 faults (T6, T7) are too rare to appear in 9,600 faults.

## 4. Totals and bits: the evidence

**Most SDC makes accuracy go up, not down (T3, T4).** Net change in accuracy over all SDC faults:

| SDC faults whose accuracy… | count (share of SDC) |
|---|---|
| accuracy rose | 1,186,563 (74.8%) / 1,282,507 (53.9%) |
| no net change | 101,369 (6.39%) / 551,522 (23.2%) |
| fell by 1–10 images | 171,191 (10.8%) / 360,894 (15.2%) |
| fell by more than 10 images | 126,828 (8.00%) / 182,375 (7.67%) |
| rose by exactly 1 image | 832,115 (52.5%) / 930,731 (39.2%) |
| fell by exactly 1 image | 77,896 (4.91%) / 164,443 (6.92%) |
| three most common net changes (images) | +1, +2, +0 / +1, +0, +2 |

On Fashion-MNIST, three-quarters of SDC faults *raise* accuracy, usually by one image. Last week's explanation was that the images closest to changing their answer are mostly ones the network gets wrong, so a small nudge tends to fix one. The full data fits that, but we haven't tested it directly. Only 8.0% / 7.7% of SDC faults lose more than 10 images.

**The rare exceptions (T6, T7):**

- **Damaging mantissa faults: 2 / 36.** All are at bits 8–9, the two highest mantissa bits. On Fashion-MNIST both are in the first layer. On CIFAR-10, 12 are in the first layer, 19 in stage 1, 3 in stage 2 and 2 in the final layer. Each lost between 11 and 32 images, so they are only just over the line.
- **Masked bit-14 faults: 527 / 7.** Every one is a "down" flip. The weights are very small: a median size of 0.007 / 0.012, against 0.040 / 0.056 for convolution weights in general. On Fashion-MNIST all 527 are in the last block of stage 3.

**The sign bit (T9):**

| where | SDC % | damaging faults | damaging % |
|---|---|---|---|
| stem + stage 1 | 86.3 / 98.3 | 54 / 944 | 0.387 / 6.62 |
| stage 2 | 80.5 / 97.2 | 1 / 487 | 0.002 / 0.961 |
| stage 3 | 62.9 / 86.9 | 0 / 99 | 0 / 0.049 |
| final layer (fc) | 81.1 / 96.6 | 27 / 108 | 4.22 / 16.9 |
| whole network | 67.5 / 89.5 | 82 / 1,638 | 0.031 / 0.610 |

Sign-bit damage is concentrated in the first layers and the final layer, and almost absent in stage 3.

## 5. Which way the flip goes: the evidence (D1, D2)

Flipping an exponent bit makes the weight bigger if the bit was 0, and smaller if it was 1. Last week's explanation for the shape of the SDC curve was that growing a weight does more than shrinking it. The full data lets us split every fault by direction:

![SDC and damaging share when the flip makes the weight bigger against smaller, bits 10 to 13](figures/hyp1_direction.png)

**How to read it:** for each exponent bit, the blue bar is the faults where the flip made the weight bigger, and the orange bar those where it made it smaller. Top row: share that is SDC. Bottom row: share that is damaging. The scales differ between panels.

**What we see:**

- **Growing is worse at every bit, on both datasets.** For bit 12, 96.5% / 99.2% of growing flips are SDC, against 51.8% / 81.4% of shrinking flips.
- **For damage the gap is much larger.** At bit 12, growing flips are damaging 34 / 17 times as often as shrinking ones.
- **This explains the peak at bit 12 and the dip at bit 13.** Bit 12 grows the weight in 81% / 76% of cases. Bit 13 shrinks it in 88% / 92%.

| bit | factor | bigger: faults | bigger: SDC % | bigger: damaging % | smaller: faults | smaller: SDC % | smaller: damaging % | new weight is inf or NaN |
|---|---|---|---|---|---|---|---|---|
| 10 | ×2 | 131,207 / 133,179 | 50.8 / 82.4 | 0.011 / 0.122 | 136,841 / 135,157 | 39.4 / 73.5 | 0.002 / 0.033 | 0 / 0 |
| 11 | ×4 | 107,715 / 107,966 | 62.0 / 89.7 | 0.103 / 2.83 | 160,333 / 160,370 | 51.4 / 81.9 | 0.007 / 0.073 | 0 / 0 |
| 12 | ×16 | 216,654 / 203,699 | 96.5 / 99.2 | 1.54 / 9.66 | 51,394 / 64,637 | 51.8 / 81.4 | 0.045 / 0.568 | 0 / 0 |
| 13 | ×256 | 30,988 / 20,639 | 94.2 / 98.7 | 2.17 / 11.1 | 237,060 / 247,697 | 57.4 / 86.2 | 0.013 / 0.164 | 0 / 0 |
| 14 | ×65,536 | 268,033 / 268,280 | 98.3 / 93.3 | 47.2 / 64.3 | 0 / 0 | – / – | – / – | 15 / 56 |

**One correction to last week:** R said bit 12 multiplies by 16 "a little over half the time" (388 and 320 of the 600 sampled weights). Over the whole network it is 81% / 76%. The sample over-counted the groups with larger weights, where bit 12 is more often already 1.

**Bit 14 and weight size (D2):**

| group | weights | median size of a weight | size 1 or more, below 2 | size 2 or more | bit 14 gives inf or NaN | … of which logged non-finite |
|---|---|---|---|---|---|---|
| stem + stage 1 | 13,968 / 14,256 | 0.062 / 0.090 | 7 / 19 | 0 / 0 | 7 / 19 | 7 / 19 |
| stage 2 | 50,688 / 50,688 | 0.053 / 0.072 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| stage 3 | 202,752 / 202,752 | 0.036 / 0.052 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| final layer (fc) | 640 / 640 | 0.209 / 0.388 | 8 / 37 | 0 / 0 | 8 / 37 | 8 / 37 |

No weight is 2 or more in size, so bit 14 was 0 everywhere and never shrinks a weight. The 15 / 56 weights between 1 and 2 all become inf or NaN, and all of those faults were logged as non-finite.

## 6. Where in the network: the evidence (W1–W6)

**SDC falls with depth, but not because of the image grid (W1, W2).**

| layer | output grid | SDC %, all bits | SDC %, bits 0–2 |
|---|---|---|---|
| stem | 28 × 28 / 32 × 32 | 81.3 / 92.9 | 54.2 / 84.3 |
| stage 1, block 1, conv 1 | 28 × 28 / 32 × 32 | 62.9 / 85.7 | 37.4 / 68.2 |
| stage 1, block 1, conv 2 | 28 × 28 / 32 × 32 | 64.2 / 85.7 | 44.5 / 68.2 |
| stage 1, block 2, conv 1 | 28 × 28 / 32 × 32 | 65.0 / 86.9 | 41.9 / 66.5 |
| stage 1, block 2, conv 2 | 28 × 28 / 32 × 32 | 61.4 / 85.0 | 41.9 / 61.7 |
| stage 1, block 3, conv 1 | 28 × 28 / 32 × 32 | 62.3 / 86.2 | 45.2 / 67.3 |
| stage 1, block 3, conv 2 | 28 × 28 / 32 × 32 | 60.4 / 83.6 | 43.6 / 56.6 |
| stage 2, block 1, conv 1 | 14 × 14 / 16 × 16 | 61.1 / 85.3 | 40.7 / 60.4 |
| stage 2, block 1, conv 2 | 14 × 14 / 16 × 16 | 61.9 / 76.1 | 39.7 / 44.5 |
| stage 2, block 2, conv 1 | 14 × 14 / 16 × 16 | 59.1 / 73.2 | 35.9 / 40.6 |
| stage 2, block 2, conv 2 | 14 × 14 / 16 × 16 | 58.3 / 71.5 | 31.2 / 34.4 |
| stage 2, block 3, conv 1 | 14 × 14 / 16 × 16 | 58.0 / 72.2 | 31.0 / 35.5 |
| stage 2, block 3, conv 2 | 14 × 14 / 16 × 16 | 55.0 / 63.7 | 17.4 / 26.6 |
| stage 3, block 1, conv 1 | 7 × 7 / 8 × 8 | 50.8 / 60.9 | 9.56 / 19.3 |
| stage 3, block 1, conv 2 | 7 × 7 / 8 × 8 | 34.9 / 56.0 | 1.05 / 17.3 |
| stage 3, block 2, conv 1 | 7 × 7 / 8 × 8 | 32.1 / 52.7 | 0.256 / 9.99 |
| stage 3, block 2, conv 2 | 7 × 7 / 8 × 8 | 26.5 / 49.6 | 0.016 / 5.80 |
| stage 3, block 3, conv 1 | 7 × 7 / 8 × 8 | 26.3 / 50.8 | 0.001 / 3.60 |
| stage 3, block 3, conv 2 | 7 × 7 / 8 × 8 | 18.5 / 29.6 | 0 / 0.344 |
| final layer (fc) | 1 score | 36.1 / 50.0 | 0.156 / 3.85 |

Last week's explanation was that an early weight is applied at every pixel position, so a small change touches everything. If that were the cause, SDC should step down where the grid shrinks. It doesn't:

- **Where the grid shrinks 4 times, nothing happens.** The last layer of stage 1 has 60.4% / 83.6% SDC. The first layer of stage 2, on a grid a quarter the size, has 61.1% / 85.3%.
- **Where the grid stays the same, SDC keeps falling.** Inside stage 3, all on the same grid, it goes from 50.8% to 18.5% on Fashion-MNIST and from 60.9% to 29.6% on CIFAR-10.

What SDC follows more closely is how many layers come after the faulted one. We haven't tested why.

**Low bits (W3):**

| group | SDC faults | SDC % | share of the network's low-bit SDC, % | damaging |
|---|---|---|---|---|
| stem + stage 1 | 17,821 of 41,904 / 27,945 of 42,768 | 42.5 / 65.3 | 24.4 / 20.2 | 0 / 0 |
| stage 2 | 48,490 of 152,064 / 58,548 of 152,064 | 31.9 / 38.5 | 66.4 / 42.4 | 0 / 0 |
| stage 3 | 6,750 of 608,256 / 51,605 of 608,256 | 1.11 / 8.48 | 9.24 / 37.3 | 0 / 0 |
| final layer (fc) | 3 of 1,920 / 74 of 1,920 | 0.156 / 3.85 | 0.004 / 0.054 | 0 / 0 |

Per fault, last week's picture holds: low-bit SDC is common early (42% / 65%) and rare in stage 3 (1.1% / 8.5%). But stage 3 has three-quarters of the weights. On CIFAR-10 that makes it the source of 37% of the network's low-bit SDC.

**The first layer and the final layer (W5, W6).** The per-layer table and figure are in the [results note, section 4](results-exhaustive-2026-11-29.md#4-where-the-faults-are). Non-finite faults by location:

| where | non-finite faults | share of all non-finite, % | accuracy ≤ 15%, % | 15–80%, % | > 80%, % |
|---|---|---|---|---|---|
| stem + stage 1 | 315 / 1,163 | 7.88 / 6.47 | 83.5 / 99.7 | 16.5 / 0.344 | 0 / 0 |
| stage 2 | 1,087 / 2,415 | 27.2 / 13.4 | 93.8 / 100.0 | 6.16 / 0 | 0 / 0 |
| stage 3 | 2,379 / 13,955 | 59.5 / 77.6 | 98.2 / 93.3 | 1.85 / 6.71 | 0 / 0 |
| final layer (fc) | 214 / 442 | 5.36 / 2.46 | 50.9 / 43.7 | 0 / 0 | 49.1 / 56.3 |
| stem alone | 22 / 95 | 0.551 / 0.529 | 100.0 / 100.0 | 0 / 0 | 0 / 0 |
| whole network | 3,995 / 17,975 | 100.0 / 100.0 | 93.3 / 93.4 | 4.08 / 5.24 | 2.63 / 1.39 |

- **The final layer is not where most non-finite outputs are.** It has 5.4% / 2.5% of them. Last week's 93% / 79% came from counting the groups equally.
- **Accuracy after a non-finite fault (M10):** nearly always chance level. The exception is the final layer, where about half leave accuracy above 80%: a negative weight removes one class, and the other nine still work.

## 7. How bit 14 does its damage: the evidence (M1–M10, W7)

**The sign rule on every convolution bit-14 fault (M1, M2, M3).** "Collapse" means accuracy fell by more than 50 pp, or the output was non-finite.

'Collapse' = accuracy fell by more than 50 pp, or non-finite.

| where | rule says | faults | collapse | damaging | drop ≤ 0.1 pp or rose | drop 0.1–1 | drop 1–5 | drop 5–20 | drop 20–50 | drop > 50 | non-finite |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stem + stage 1 (stem excluded) | up | 6,010 / 6,493 | 5,968 / 6,458 | 6,005 / 6,492 | 5 / 1 | 4 / 1 | 3 / 5 | 10 / 8 | 20 / 20 | 5,675 / 5,391 | 293 / 1,067 |
| stem + stage 1 (stem excluded) | down | 7,814 / 7,331 | 0 / 1 | 1,441 / 5,540 | 6,373 / 1,791 | 1,424 / 4,193 | 17 / 1,249 | 0 / 93 | 0 / 4 | 0 / 0 | 0 / 1 |
| stage 2 | up | 22,681 / 22,999 | 22,578 / 22,914 | 22,669 / 22,999 | 12 / 0 | 19 / 9 | 15 / 8 | 26 / 25 | 31 / 43 | 21,491 / 20,499 | 1,087 / 2,415 |
| stage 2 | down | 28,007 / 27,689 | 0 / 0 | 1,790 / 15,988 | 26,217 / 11,701 | 1,790 / 15,451 | 0 / 500 | 0 / 37 | 0 / 0 | 0 / 0 | 0 / 0 |
| stage 3 | up | 92,871 / 93,710 | 90,914 / 92,029 | 92,749 / 93,690 | 122 / 20 | 153 / 73 | 166 / 124 | 324 / 266 | 1,192 / 1,198 | 88,535 / 78,074 | 2,379 / 13,955 |
| stage 3 | down | 109,881 / 109,042 | 0 / 0 | 1,099 / 26,767 | 108,782 / 82,275 | 1,099 / 26,767 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| stem | up | 69 / 209 | 69 / 208 | 69 / 209 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 54 / 158 | 15 / 50 |
| stem | down | 75 / 223 | 75 / 223 | 75 / 223 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 68 / 178 | 7 / 45 |

![Accuracy after every bit-14 fault, split into "up", "down", first layer and final layer](figures/hyp2_bit14_accuracy.png)

**How to read the figure:** each panel is a histogram of the accuracy left by one kind of bit-14 fault. The vertical axis is logarithmic, so small bars are visible. The dotted line is the accuracy with no fault.

**What we see:**

- **"Up" flips collapse (M1):** the tall peak near 10% is chance level. 98.3% / 98.5% end there or non-finite.
- **"Down" flips are not always safe (M2).** On Fashion-MNIST nearly all sit at the no-fault line. On CIFAR-10 there is a tail down to about 70% accuracy, and a third of them lose more than 10 images.
- **The first layer collapses in both directions:** 144 of 144, and 431 of 432.
- **The final layer has two groups,** near 10% and near 84% / 82%, as A predicted (M8).

**Why layers differ in damage (W7, M3):**

| layer | 'up' weights % | 'up' share ÷ 16, % | damaging %, all bits | 'up' bit-14 faults that collapse, % | 'down' bit-14 faults that are damaging, % |
|---|---|---|---|---|---|
| stage 1, block 1, conv 1 | 44.5 / 46.3 | 2.78 / 2.89 | 3.36 / 8.19 | 99.5 / 99.3 | 11.5 / 75.9 |
| stage 1, block 1, conv 2 | 44.0 / 46.7 | 2.75 / 2.92 | 3.86 / 8.41 | 99.3 / 99.1 | 28.1 / 85.7 |
| stage 1, block 2, conv 1 | 43.2 / 45.6 | 2.70 / 2.85 | 2.96 / 7.20 | 99.3 / 99.7 | 5.35 / 56.3 |
| stage 1, block 2, conv 2 | 41.5 / 47.9 | 2.59 / 2.99 | 3.83 / 6.94 | 99.4 / 99.4 | 30.1 / 77.8 |
| stage 1, block 3, conv 1 | 40.9 / 45.5 | 2.56 / 2.84 | 2.88 / 8.32 | 98.7 / 99.7 | 3.60 / 68.6 |
| stage 1, block 3, conv 2 | 46.7 / 49.8 | 2.92 / 3.11 | 4.10 / 6.90 | 99.5 / 99.6 | 33.1 / 90.7 |
| stage 2, block 1, conv 1 | 43.0 / 48.2 | 2.69 / 3.01 | 2.89 / 8.01 | 99.8 / 99.9 | 3.73 / 82.7 |
| stage 2, block 1, conv 2 | 45.0 / 43.1 | 2.81 / 2.70 | 3.35 / 5.87 | 99.7 / 99.8 | 13.6 / 66.3 |
| stage 2, block 2, conv 1 | 45.5 / 46.7 | 2.84 / 2.92 | 2.91 / 5.80 | 99.4 / 99.6 | 0.279 / 51.1 |
| stage 2, block 2, conv 2 | 44.8 / 46.6 | 2.80 / 2.91 | 3.21 / 5.27 | 99.7 / 99.6 | 11.0 / 55.0 |
| stage 2, block 3, conv 1 | 46.5 / 46.3 | 2.91 / 2.89 | 2.96 / 5.64 | 99.5 / 99.8 | 0.122 / 49.9 |
| stage 2, block 3, conv 2 | 42.8 / 42.8 | 2.67 / 2.68 | 2.97 / 5.01 | 99.3 / 99.2 | 8.00 / 54.0 |
| stage 3, block 1, conv 1 | 46.4 / 48.4 | 2.90 / 3.03 | 3.03 / 5.76 | 99.7 / 99.6 | 0.780 / 60.2 |
| stage 3, block 1, conv 2 | 46.2 / 46.0 | 2.89 / 2.88 | 3.08 / 4.74 | 99.4 / 99.5 | 3.23 / 43.0 |
| stage 3, block 2, conv 1 | 45.4 / 46.5 | 2.83 / 2.91 | 3.10 / 4.18 | 99.7 / 99.5 | 1.28 / 21.5 |
| stage 3, block 2, conv 2 | 45.6 / 45.1 | 2.85 / 2.82 | 2.94 / 3.93 | 99.2 / 99.2 | 0.543 / 21.7 |
| stage 3, block 3, conv 1 | 44.9 / 45.6 | 2.80 / 2.85 | 2.96 / 4.16 | 99.3 / 99.6 | 0.069 / 18.5 |
| stage 3, block 3, conv 2 | 46.7 / 46.7 | 2.92 / 2.92 | 2.90 / 2.98 | 91.1 / 92.6 | 0 / 0.779 |

Correlation over the 18 layers between 'up' share ÷ 16 and the damaging share: -0.02 / +0.26.

- **The share of "up" weights is nearly the same in every layer** (41% to 50%). Divided by 16, that gives a floor of about 2.8% damaging faults in every layer.
- **What differs is how often a "down" flip is damaging.** It falls with depth, from 56–91% in stage 1 to under 1% in the last layer on CIFAR-10.
- **New this week:** inside a block, the second convolution's "down" flips are damaging more often than the first's. On Fashion-MNIST stage 1 that is 28–33% against 4–12%. A possible reason is that the second convolution's output is added to the skip connection before the ReLU, so a huge negative value wipes out that channel of the skip connection too. We haven't tested this.

**The GPU test (M4, M5, M6).** We reran about 180 bit-14 faults per dataset and recorded the values inside the network. Every rerun gave the same class and accuracy as its row in the full run.

Faults drawn with seed 20261130 from the logged bit-14 faults whose new weight is finite. Every fault rerun here gave the same class and accuracy as its logged row.

**Fashion-MNIST.** Share of the stem's input values (normalized pixels) that are negative: 60.3%. Every other conv reads ReLU outputs, which are never negative.

Checks 1 and 2. Output of the batch norm after the faulted conv, in the faulted channel, over all 10,000 test images. 'Huge' = more than 100 times the largest value that channel has without a fault.

| where | rule says | faults | clean maximum (median) | highest value (median) | lowest value (median) | faults with a huge positive value | images with a huge positive value, % (median) | images with a huge negative value, % (median) | accuracy, % (median) |
|---|---|---|---|---|---|---|---|---|---|
| stem | up | 20 | 2.4 | 21,264 | -8,524 | 19 of 20 | 100.0 | 100.0 | 10.54 |
| stem | down | 20 | 2.3 | 8,564 | -21,368 | 20 of 20 | 100.0 | 100.0 | 10.36 |
| stem + stage 1, stem excluded | up | 20 | 2.3 | 7,936 | -3 | 20 of 20 | 100.0 | 0.0 | 13.36 |
| stem + stage 1, stem excluded | down | 20 | 1.8 | 2 | -5,656 | 0 of 20 | 0.0 | 100.0 | 93.28 |
| stage 2 | up | 20 | 2.2 | 6,890 | -3 | 20 of 20 | 100.0 | 0.0 | 10.83 |
| stage 2 | down | 20 | 2.6 | 3 | -10,748 | 0 of 20 | 0.0 | 100.0 | 93.33 |
| stage 3 | up | 20 | 2.8 | 10,584 | -3 | 20 of 20 | 100.0 | 0.0 | 10.05 |
| stage 3 | down | 20 | 2.6 | 3 | -13,392 | 0 of 20 | 0.0 | 100.0 | 93.32 |

Check 3. 'Down' faults in the first conv of a block: images lost with the fault, against images lost when that output channel is switched off completely (batch-norm scale and shift set to 0).

| where | faults | images lost with the fault (median) | images lost with the channel off (median) | within 10 images of each other | largest difference (images) |
|---|---|---|---|---|---|
| stem + stage 1, stem excluded | 6 | -1 | 0 | 6 of 6 | 9 |
| stage 2 | 12 | -2 | -1 | 11 of 12 | 15 |
| stage 3 | 8 | -2 | 6 | 5 of 8 | 26 |

Check 4. Conv bit-14 faults that end non-finite (3,774 in total; 20 drawn at random): the first layer whose output holds inf or NaN.

| first non-finite value appears at | faults |
|---|---|
| the faulted conv's own output | 17 |
| the final layer | 1 |
| a later conv or batch norm | 1 |
| the batch norm right after it | 1 |

**CIFAR-10.** Share of the stem's input values (normalized pixels) that are negative: 51.9%. Every other conv reads ReLU outputs, which are never negative.

Checks 1 and 2. Output of the batch norm after the faulted conv, in the faulted channel, over all 10,000 test images. 'Huge' = more than 100 times the largest value that channel has without a fault.

| where | rule says | faults | clean maximum (median) | highest value (median) | lowest value (median) | faults with a huge positive value | images with a huge positive value, % (median) | images with a huge negative value, % (median) | accuracy, % (median) |
|---|---|---|---|---|---|---|---|---|---|
| stem | up | 20 | 2.7 | 8,034 | -7,710 | 19 of 20 | 99.4 | 99.9 | 9.71 |
| stem | down | 20 | 3.0 | 10,352 | -12,824 | 20 of 20 | 99.9 | 99.7 | 10.12 |
| stem + stage 1, stem excluded | up | 20 | 4.8 | 9,790 | -5 | 20 of 20 | 100.0 | 0.0 | 10.00 |
| stem + stage 1, stem excluded | down | 20 | 4.5 | 4 | -11,204 | 0 of 20 | 0.0 | 100.0 | 90.77 |
| stage 2 | up | 20 | 3.2 | 10,808 | -4 | 20 of 20 | 100.0 | 0.0 | 10.00 |
| stage 2 | down | 20 | 3.4 | 3 | -5,922 | 0 of 20 | 0.0 | 99.9 | 91.19 |
| stage 3 | up | 20 | 5.3 | 21,968 | -6 | 18 of 20 | 98.2 | 0.0 | 10.20 |
| stage 3 | down | 20 | 5.1 | 4 | -11,712 | 0 of 20 | 0.0 | 99.3 | 91.29 |

Check 3. 'Down' faults in the first conv of a block: images lost with the fault, against images lost when that output channel is switched off completely (batch-norm scale and shift set to 0).

| where | faults | images lost with the fault (median) | images lost with the channel off (median) | within 10 images of each other | largest difference (images) |
|---|---|---|---|---|---|
| stem + stage 1, stem excluded | 9 | 57 | 95 | 2 of 9 | 133 |
| stage 2 | 9 | 13 | 35 | 5 of 9 | 67 |
| stage 3 | 10 | 6 | 20 | 5 of 10 | 55 |

Check 4. Conv bit-14 faults that end non-finite (17,514 in total; 20 drawn at random): the first layer whose output holds inf or NaN.

| first non-finite value appears at | faults |
|---|---|
| the faulted conv's own output | 11 |
| the batch norm right after it | 5 |
| the final layer | 4 |

![Highest value after the batch norm in the faulted channel, for "up" and "down" faults by location](figures/hyp3_activation_check.png)

**How to read the figure:** each point is one fault. The height is the largest value that comes out of the batch norm after the faulted layer, in the faulted channel, over all 10,000 test images. Without a fault that value is between 2 and 5. Points at the very top are infinite.

**What the test shows:**

- **M4, confirmed.** Outside the first layer, "up" flips put values in the thousands into the network, in nearly every image. "Down" flips put in nothing above the normal range; their huge values are negative, and the ReLU removes them.
- **M5, confirmed.** In the first layer, both directions give huge positive values. Its input is the image itself, and 60% / 52% of those values are negative after normalization. A huge weight of either sign therefore produces huge positive values somewhere in almost every image.
- **M6, confirmed with a correction.** Switching a whole channel off costs more early in the network: a median of 95, 35 and 20 images by stage on CIFAR-10. But a "down" flip costs less than that (57, 13 and 6 images), so it is not the same as losing the channel. The flip only silences the channel at positions where the faulted weight's input is not zero. This test has 6 to 12 faults per group, so treat it as a first look.
- **Where non-finite values start.** For 20 convolution faults per dataset that ended non-finite, the first inf or NaN appeared at the faulted layer's own output in 17 / 11, at the batch norm right after it in 1 / 5, in a later layer in 1 / 0, and only at the final layer in 1 / 4. So the overflow usually happens immediately.

**The final layer (M7, M8, M9).** A's arithmetic was rerun on all 640 weights of each network; the tables are in [`logs/exhaustive_damage_tables.md`](logs/exhaustive_damage_tables.md) (Q3e). Flipping bit 14 of the weight that connects feature j to class c changes that class's score by (new weight − old weight) × feature j. That predicts the class (SDC or non-finite) of all 640 flips on both datasets, and the accuracy to within one image for every flip with a finite new weight (632 / 603).

## 8. Comparison with Week 1 (S2)

Week 1's network was a small fully connected one on MNIST, with two weight matrices. Its sample has the same weighting issue as last week's:

|  | weights | share of the network, % | faults | SDC % | non-finite % |
|---|---|---|---|---|---|
| fc1.weight | 100,352 | 98.7 | 2,400 | 18.7 | 0 |
| fc2.weight | 1,280 | 1.26 | 2,400 | 34.0 | 4.12 |
| as reported (matrices counted equally) |  |  |  | 26.3 | 2.06 |
| weighted by matrix size |  |  |  | 18.9 | 0.052 |

With every weight counted once:

![SDC by bit: ResNet-20 full runs against Week 1, every weight counted once](figures/exh6_sdc_by_bit_vs_week1.png)

| Bit | Week 1 MLP, as reported | Week 1 MLP, weighted by size | ResNet-20 F-MNIST, full run | ResNet-20 CIFAR-10, full run |
|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 6.9 | 13.2 |
| 1 | 0.0 | 0.0 | 9.0 | 17.1 |
| 2 | 0.0 | 0.0 | 11.4 | 21.2 |
| 3 | 0.7 | 0.0 | 13.6 | 25.6 |
| 4 | 4.3 | 0.1 | 15.7 | 30.2 |
| 5 | 7.7 | 0.2 | 17.7 | 35.2 |
| 6 | 9.7 | 1.5 | 19.7 | 41.1 |
| 7 | 15.7 | 3.0 | 22.1 | 48.6 |
| 8 | 22.7 | 4.5 | 26.1 | 57.8 |
| 9 | 31.0 | 8.6 | 33.5 | 68.3 |
| 10 | 40.3 | 17.9 | 45.0 | 77.9 |
| 11 | 46.3 | 25.2 | 55.7 | 85.0 |
| 12 | 76.0 | 69.5 | 87.9 | 94.9 |
| 13 | 48.3 | 29.8 | 61.7 | 87.1 |
| 14 | 60.3 | 97.7 | 98.3 | 93.3 |
| 15 | 58.3 | 43.7 | 67.5 | 89.5 |

**What we see:**

- **ResNet-20 is still more sensitive than Week 1's network, and the gap is wider than we said.** Week 1's SDC is 18.9% when weighted by size, against 37.0% / 55.4%.
- **The mantissa gap is larger.** Weighted by size, Week 1 has almost no SDC up to bit 5, and 8.6% at bit 9. ResNet-20 has 6.9% / 13.2% already at bit 0.
- **Bit 14 is the exception.** Week 1's bit-14 SDC is 97.7% when weighted by size, above CIFAR-10's 93.3%. Its as-reported 60.3% was low because the small output matrix, where bit 14 mostly gives non-finite outputs, counted for half.
- **The peak moves.** As reported, all three peaked at bit 12. With every weight counted, only CIFAR-10 does.

**Cautions:** Week 1's numbers are still a sample (150 weights per matrix, so 150 faults per bit in the large matrix), and the networks, datasets and GPUs all differ.

## 9. What we can assume from here on, and what we can't

**We can assume:**

1. **Damage is rare and comes from one bit.** 3.05% / 4.67% of single-bit weight faults are damaging, and bit 14 causes 96.7% / 86.1% of them.
2. **Direction decides.** A flip that makes a weight bigger is far more dangerous than one that makes it smaller, at every exponent bit.
3. **For a convolution followed by batch norm and ReLU,** the sign of the weight times the sign of the batch-norm scale predicts whether a bit-14 flip wrecks the network (98% of "up" flips do). The GPU test shows the reason: the huge value is positive and passes the ReLU.
4. **For a final linear layer,** every bit-14 flip is damaging, and one line of arithmetic predicts the result.
5. **Most SDC is one or two images,** and more often a gain than a loss. Reporting "any prediction changed" alone overstates the harm; the size of the accuracy change has to be reported with it.
6. **A sample of 150 weights per group measures each group, and each bit, well.**

**We can't assume:**

1. **That pooled percentages describe the network.** Totals have to count every weight once, or weight each group by its size.
2. **That the final layer is the weak point.** Per fault the first layer is worse, and by count most damage is in the largest layers.
3. **That a "down" flip is safe.** A third of them are damaging on CIFAR-10.
4. **That "never" in a sample means never.** Damaging mantissa faults and masked bit-14 faults exist; they are just rare.
5. **That a sample shows small layers or rare events.** The first layer and the non-finite rate in stage 3 were both missed.
6. **Why SDC falls with depth.** The pixel-position explanation doesn't fit the per-layer data, and we have nothing to replace it yet.
7. **Why CIFAR-10 is more sensitive, or that any of this holds for VGG or for a diffusion model.** These need new experiments.
8. **That another training run gives the same counts.** The counts are exact for these two trained networks only.

**For the diffusion work,** the practical points are: sample by region but report totals weighted by region size; record how much the output changes, not only whether it changes; and expect the top exponent bit, and flips that enlarge a weight, to matter most.

## 10. How to reproduce this note

Run from `resnet20/`, with its own environment. The full `faults.csv` files must be in `logs/exhaustive_fmnist/` and `logs/exhaustive_cifar10/`.

```
.venv\Scripts\python.exe src\make_figures_exhaustive.py
.venv\Scripts\python.exe src\check_hypotheses.py --gpu > logs\hypotheses_check.md
.venv\Scripts\python.exe src\compare_exact.py
.venv\Scripts\python.exe src\analyze_damage.py logs\exhaustive_fmnist\faults.csv logs\exhaustive_cifar10\faults.csv
```

- [`src/make_figures_exhaustive.py`](src/make_figures_exhaustive.py) writes figures `exh1` to `exh6` and [`figures/exhaustive_numbers.json`](figures/exhaustive_numbers.json).
- [`src/check_hypotheses.py`](src/check_hypotheses.py) prints [`logs/hypotheses_check.md`](logs/hypotheses_check.md) and writes figures `hyp1` to `hyp3`. With `--gpu` it reruns about 180 faults per dataset (seed 20261130) and stops if any of them differs from its logged row. Two runs gave identical output.
- The raw fault files are too large for git. They are on the PC and in a shared Google Drive folder.

**Limits of this note:**

- Everything is for two trained networks, one per dataset.
- The GPU test covers 20 faults per kind and location, chosen at random. It confirms the explanation for those faults; it is not a count over all faults.
- "Damaging" depends on the 10-image line. Many CIFAR-10 "down" flips are just above it.
- The sample intervals quoted here are Wilson intervals, which treat faults on the same weight as independent.
