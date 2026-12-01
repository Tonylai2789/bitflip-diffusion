# Hypothesis checks on the exhaustive runs

Printed by `src/check_hypotheses.py`. Cells written `a / b` are Fashion-MNIST / CIFAR-10.

## 0. Totals (must match the results note)

|  | count |
|---|---|
| faults | 4,288,768 / 4,293,376 |
| masked | 2,698,822 / 1,898,103 |
| SDC | 1,585,951 / 2,377,298 |
| non-finite | 3,995 / 17,975 |
| damaging | 130,823 / 200,350 |

## 1. Net accuracy change of the SDC faults

| SDC faults whose accuracy… | count (share of SDC) |
|---|---|
| accuracy rose | 1,186,563 (74.8%) / 1,282,507 (53.9%) |
| no net change | 101,369 (6.39%) / 551,522 (23.2%) |
| fell by 1–10 images | 171,191 (10.8%) / 360,894 (15.2%) |
| fell by more than 10 images | 126,828 (8.00%) / 182,375 (7.67%) |
| rose by exactly 1 image | 832,115 (52.5%) / 930,731 (39.2%) |
| fell by exactly 1 image | 77,896 (4.91%) / 164,443 (6.92%) |
| three most common net changes (images) | +1, +2, +0 / +1, +0, +2 |

## 2. Rare cases the sample did not contain

**Fashion-MNIST**

- Non-finite faults outside bit 14: 0.
- Damaging mantissa faults: 2. stem bit 9: 2 (lost 12–32 images).
- Masked bit-14 faults: 527, in 2 layers (stage 3, block 3, conv 1 … stage 3, block 3, conv 2). 'Up' 0, 'down' 527. Size of the weight before the flip: median 0.0073, largest 0.046 (all conv weights: median 0.04). Size after: median 480.

**CIFAR-10**

- Non-finite faults outside bit 14: 0.
- Damaging mantissa faults: 36. stem bit 8: 2 (lost 17–19 images); stem bit 9: 10 (lost 11–19 images); final layer (fc) bit 9: 2 (lost 11–13 images); stage 1, block 1, conv 1 bit 9: 3 (lost 11–21 images); stage 1, block 1, conv 2 bit 9: 6 (lost 11–21 images); stage 1, block 2, conv 1 bit 8: 1 (lost 15–15 images); stage 1, block 2, conv 1 bit 9: 4 (lost 11–25 images); stage 1, block 2, conv 2 bit 9: 3 (lost 11–21 images); stage 1, block 3, conv 1 bit 9: 2 (lost 11–13 images); stage 2, block 1, conv 1 bit 9: 2 (lost 11–11 images); stage 2, block 3, conv 1 bit 9: 1 (lost 17–17 images).
- Masked bit-14 faults: 7, in 2 layers (stage 1, block 1, conv 1 … stage 3, block 3, conv 2). 'Up' 0, 'down' 7. Size of the weight before the flip: median 0.012, largest 0.028 (all conv weights: median 0.056). Size after: median 754.

## 3. Exponent bits: the flip made the weight bigger or smaller

| bit | factor | bigger: faults | bigger: SDC % | bigger: damaging % | smaller: faults | smaller: SDC % | smaller: damaging % | new weight is inf or NaN |
|---|---|---|---|---|---|---|---|---|
| 10 | ×2 | 131,207 / 133,179 | 50.8 / 82.4 | 0.011 / 0.122 | 136,841 / 135,157 | 39.4 / 73.5 | 0.002 / 0.033 | 0 / 0 |
| 11 | ×4 | 107,715 / 107,966 | 62.0 / 89.7 | 0.103 / 2.83 | 160,333 / 160,370 | 51.4 / 81.9 | 0.007 / 0.073 | 0 / 0 |
| 12 | ×16 | 216,654 / 203,699 | 96.5 / 99.2 | 1.54 / 9.66 | 51,394 / 64,637 | 51.8 / 81.4 | 0.045 / 0.568 | 0 / 0 |
| 13 | ×256 | 30,988 / 20,639 | 94.2 / 98.7 | 2.17 / 11.1 | 237,060 / 247,697 | 57.4 / 86.2 | 0.013 / 0.164 | 0 / 0 |
| 14 | ×65,536 | 268,033 / 268,280 | 98.3 / 93.3 | 47.2 / 64.3 | 0 / 0 | – / – | – / – | 15 / 56 |

## 4. Weight sizes, and what bit 14 does to weights of 1 or more

| group | weights | median size of a weight | size 1 or more, below 2 | size 2 or more | bit 14 gives inf or NaN | … of which logged non-finite |
|---|---|---|---|---|---|---|
| stem + stage 1 | 13,968 / 14,256 | 0.062 / 0.090 | 7 / 19 | 0 / 0 | 7 / 19 | 7 / 19 |
| stage 2 | 50,688 / 50,688 | 0.053 / 0.072 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| stage 3 | 202,752 / 202,752 | 0.036 / 0.052 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| final layer (fc) | 640 / 640 | 0.209 / 0.388 | 8 / 37 | 0 / 0 | 8 / 37 | 8 / 37 |

## 5. SDC by layer, with the grid each layer works on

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

## 6. Bits 0–2 by group

| group | SDC faults | SDC % | share of the network's low-bit SDC, % | damaging |
|---|---|---|---|---|
| stem + stage 1 | 17,821 of 41,904 / 27,945 of 42,768 | 42.5 / 65.3 | 24.4 / 20.2 | 0 / 0 |
| stage 2 | 48,490 of 152,064 / 58,548 of 152,064 | 31.9 / 38.5 | 66.4 / 42.4 | 0 / 0 |
| stage 3 | 6,750 of 608,256 / 51,605 of 608,256 | 1.11 / 8.48 | 9.24 / 37.3 | 0 / 0 |
| final layer (fc) | 3 of 1,920 / 74 of 1,920 | 0.156 / 3.85 | 0.004 / 0.054 | 0 / 0 |

## 7. Is CIFAR-10 masked less often than Fashion-MNIST everywhere?

- By bit: CIFAR-10 has the lower masked share in 16 of 16.
- By group: CIFAR-10 has the lower masked share in 4 of 4.
- By layer: CIFAR-10 has the lower masked share in 20 of 20.

## 8. Per layer: share of 'up' weights against the damaging share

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

## 9. The sign rule on every conv bit-14 fault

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

## 10. Where the non-finite faults are, and the accuracy they leave

| where | non-finite faults | share of all non-finite, % | accuracy ≤ 15%, % | 15–80%, % | > 80%, % |
|---|---|---|---|---|---|
| stem + stage 1 | 315 / 1,163 | 7.88 / 6.47 | 83.5 / 99.7 | 16.5 / 0.344 | 0 / 0 |
| stage 2 | 1,087 / 2,415 | 27.2 / 13.4 | 93.8 / 100.0 | 6.16 / 0 | 0 / 0 |
| stage 3 | 2,379 / 13,955 | 59.5 / 77.6 | 98.2 / 93.3 | 1.85 / 6.71 | 0 / 0 |
| final layer (fc) | 214 / 442 | 5.36 / 2.46 | 50.9 / 43.7 | 0 / 0 | 49.1 / 56.3 |
| stem alone | 22 / 95 | 0.551 / 0.529 | 100.0 / 100.0 | 0 / 0 | 0 / 0 |
| whole network | 3,995 / 17,975 | 100.0 / 100.0 | 93.3 / 93.4 | 4.08 / 5.24 | 2.63 / 1.39 |

## 11. The sign bit (bit 15)

| where | SDC % | damaging faults | damaging % |
|---|---|---|---|
| stem + stage 1 | 86.3 / 98.3 | 54 / 944 | 0.387 / 6.62 |
| stage 2 | 80.5 / 97.2 | 1 / 487 | 0.002 / 0.961 |
| stage 3 | 62.9 / 86.9 | 0 / 99 | 0 / 0.049 |
| final layer (fc) | 81.1 / 96.6 | 27 / 108 | 4.22 / 16.9 |
| whole network | 67.5 / 89.5 | 82 / 1,638 | 0.031 / 0.610 |

## 12. Week 1's MLP sample (MNIST), by weight matrix

|  | weights | share of the network, % | faults | SDC % | non-finite % |
|---|---|---|---|---|---|
| fc1.weight | 100,352 | 98.7 | 2,400 | 18.7 | 0 |
| fc2.weight | 1,280 | 1.26 | 2,400 | 34.0 | 4.12 |
| as reported (matrices counted equally) |  |  |  | 26.3 | 2.06 |
| weighted by matrix size |  |  |  | 18.9 | 0.052 |

## 13. Activation checks (GPU)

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

