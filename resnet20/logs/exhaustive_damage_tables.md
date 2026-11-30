# Fashion-MNIST: logs\exhaustive_fmnist\faults.csv

4,288,768 faults on 268,048 weights. Fault-free FP16 accuracy 0.9332. Masked 2,698,822, SDC 1,585,951 (large 126,828), non-finite 3,995, damaging 130,823 (3.05%).

## Q1. Layer size against faults

Per group (interval: 95% bootstrap over weights).

| group | weights in group | weights sampled | faults | SDC % | damaging % | non-finite | bit-14 damaging |
|---|---|---|---|---|---|---|---|
| stage1 | 13,968 | 13968 | 223488 | 62.9 (exact) | 3.6 (exact) | 315 | 7590 of 13968 |
| stage2 | 50,688 | 50688 | 811008 | 58.7 (exact) | 3.1 (exact) | 1087 | 24459 of 50688 |
| stage3 | 202,752 | 202752 | 3244032 | 29.8 (exact) | 3.0 (exact) | 2379 | 93848 of 202752 |
| fc | 640 | 640 | 10240 | 36.1 (exact) | 6.7 (exact) | 214 | 640 of 640 |

Per tensor. 'expected' = weights a uniform draw of 150 per group puts in this tensor on average.

| tensor | size | weights sampled (expected) | SDC % | damaging % | damaging faults | bit-14 damaging |
|---|---|---|---|---|---|---|
| conv1.weight | 144 | 144 (144.0) | 81.3 (exact) | 13.4 (exact) | 309 | 144 of 144 |
| layer1.0.conv1.weight | 2,304 | 2304 (2304.0) | 62.9 (exact) | 3.4 (exact) | 1239 | 1173 of 2304 |
| layer1.0.conv2.weight | 2,304 | 2304 (2304.0) | 64.2 (exact) | 3.9 (exact) | 1422 | 1375 of 2304 |
| layer1.1.conv1.weight | 2,304 | 2304 (2304.0) | 65.0 (exact) | 3.0 (exact) | 1090 | 1065 of 2304 |
| layer1.1.conv2.weight | 2,304 | 2304 (2304.0) | 61.4 (exact) | 3.8 (exact) | 1411 | 1361 of 2304 |
| layer1.2.conv1.weight | 2,304 | 2304 (2304.0) | 62.3 (exact) | 2.9 (exact) | 1060 | 991 of 2304 |
| layer1.2.conv2.weight | 2,304 | 2304 (2304.0) | 60.4 (exact) | 4.1 (exact) | 1512 | 1481 of 2304 |
| layer2.0.conv1.weight | 4,608 | 4608 (4608.0) | 61.1 (exact) | 2.9 (exact) | 2132 | 2081 of 4608 |
| layer2.0.conv2.weight | 9,216 | 9216 (9216.0) | 61.9 (exact) | 3.3 (exact) | 4939 | 4839 of 9216 |
| layer2.1.conv1.weight | 9,216 | 9216 (9216.0) | 59.1 (exact) | 2.9 (exact) | 4293 | 4204 of 9216 |
| layer2.1.conv2.weight | 9,216 | 9216 (9216.0) | 58.3 (exact) | 3.2 (exact) | 4739 | 4683 of 9216 |
| layer2.2.conv1.weight | 9,216 | 9216 (9216.0) | 58.0 (exact) | 3.0 (exact) | 4366 | 4292 of 9216 |
| layer2.2.conv2.weight | 9,216 | 9216 (9216.0) | 55.0 (exact) | 3.0 (exact) | 4385 | 4360 of 9216 |
| layer3.0.conv1.weight | 18,432 | 18432 (18432.0) | 50.8 (exact) | 3.0 (exact) | 8935 | 8630 of 18432 |
| layer3.0.conv2.weight | 36,864 | 36864 (36864.0) | 34.9 (exact) | 3.1 (exact) | 18167 | 17676 of 36864 |
| layer3.1.conv1.weight | 36,864 | 36864 (36864.0) | 32.1 (exact) | 3.1 (exact) | 18265 | 16978 of 36864 |
| layer3.1.conv2.weight | 36,864 | 36864 (36864.0) | 26.5 (exact) | 2.9 (exact) | 17319 | 16910 of 36864 |
| layer3.2.conv1.weight | 36,864 | 36864 (36864.0) | 26.3 (exact) | 3.0 (exact) | 17441 | 16556 of 36864 |
| layer3.2.conv2.weight | 36,864 | 36864 (36864.0) | 18.5 (exact) | 2.9 (exact) | 17111 | 17098 of 36864 |
| fc.weight | 640 | 640 (640.0) | 36.1 (exact) | 6.7 (exact) | 688 | 640 of 640 |

Spearman rank correlation over 20 tensors: size vs SDC share -0.80; size vs damaging share -0.49. Convolutions only (19 tensors, without fc): SDC -0.93, damaging -0.40.

Size with depth held fixed: in stages 2 and 3, `layerN.0.conv1` has half the weights of the other convs.

| group | tensors | size | weights sampled | SDC % | damaging % |
|---|---|---|---|---|---|
| stage2 | first conv (half size) | 4,608 each | 4608 | 61.1 (exact) | 2.9 (exact) |
| stage2 | other convs | 9,216 each | 46080 | 58.5 (exact) | 3.1 (exact) |
| stage3 | first conv (half size) | 18,432 each | 18432 | 50.8 (exact) | 3.0 (exact) |
| stage3 | other convs | 36,864 each | 184320 | 27.7 (exact) | 3.0 (exact) |

## Q2. How many faults do damage

| bit | faults | large SDC | non-finite | damaging | % of this bit's faults | % of all damaging |
|---|---|---|---|---|---|---|
| 0 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 1 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 2 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 3 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 4 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 5 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 6 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 7 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 8 | 268048 | 0 | 0 | 0 | 0.0 | 0.0 |
| 9 | 268048 | 2 | 0 | 2 | 0.0 | 0.0 |
| 10 | 268048 | 17 | 0 | 17 | 0.0 | 0.0 |
| 11 | 268048 | 123 | 0 | 123 | 0.0 | 0.1 |
| 12 | 268048 | 3360 | 0 | 3360 | 1.3 | 2.6 |
| 13 | 268048 | 702 | 0 | 702 | 0.3 | 0.5 |
| 14 | 268048 | 122542 | 3995 | 126537 | 47.2 | 96.7 |
| 15 | 268048 | 82 | 0 | 82 | 0.0 | 0.1 |

Damaging faults by group and bit field.

| group | damaging | bit 14 | bit 15 (sign) | bits 10–13 | bits 0–9 | % of all damaging |
|---|---|---|---|---|---|---|
| stage1 | 8043 | 7590 | 54 | 397 | 2 | 6.1 |
| stage2 | 24854 | 24459 | 1 | 394 | 0 | 19.0 |
| stage3 | 97238 | 93848 | 0 | 3390 | 0 | 74.3 |
| fc | 688 | 640 | 27 | 21 | 0 | 0.5 |

Damaging faults outside bit 14, by bit and group:

| group | bit 9 | bit 10 | bit 11 | bit 12 | bit 13 | bit 15 |
|---|---|---|---|---|---|---|
| stage1 | 2 | 16 | 85 | 248 | 48 | 54 |
| stage2 | 0 | 0 | 9 | 352 | 33 | 1 |
| stage3 | 0 | 0 | 24 | 2752 | 614 | 0 |
| fc | 0 | 1 | 5 | 8 | 7 | 27 |

Groups were sampled equally, so the overall 3.05% treats fc (640 weights) like stage 3. Weighting each group by its real size gives the chance that a fault at a uniformly random weight and bit of the whole network does damage, and where those damaging faults sit:

| group | % of network's weights | damaging % of its faults | % of the network's damaging faults |
|---|---|---|---|
| stage1 | 5.21 | 3.60 (exact) | 6.1 |
| stage2 | 18.91 | 3.06 (exact) | 19.0 |
| stage3 | 75.64 | 3.00 (exact) | 74.3 |
| fc | 0.24 | 6.72 (exact) | 0.5 |

Network-wide damaging share (size-weighted): 3.05% (exact), i.e. about 130,823 of the 4,288,768 possible single-bit weight faults.

## Q3. Where fc stands out, and why

Q3a. fc against the other groups on each measure.

| group | SDC % | large SDC % | non-finite % | damaging % | bit-14 damaging | median drop of large SDC (pp) | median bit-14 drop (pp) | worst bit-14 accuracy |
|---|---|---|---|---|---|---|---|---|
| stage1 | 62.9 (exact) | 3.5 (exact) | 0.1 (exact) | 3.6 (exact) | 7590 of 13968 | 79.82 | 0.17 | 0.0219 |
| stage2 | 58.7 (exact) | 2.9 (exact) | 0.1 (exact) | 3.1 (exact) | 24459 of 50688 | 82.30 | 0.08 | 0.0141 |
| stage3 | 29.8 (exact) | 2.9 (exact) | 0.1 (exact) | 3.0 (exact) | 93848 of 202752 | 83.30 | 0.05 | 0.0167 |
| fc | 36.1 (exact) | 4.6 (exact) | 2.1 (exact) | 6.7 (exact) | 640 of 640 | 9.52 | 9.78 | 0.1000 |

All bit-14 faults: median drop 0.06 pp (non-finite faults included at their logged accuracy).

Q3b. Bit-14 outcomes, binned by accuracy drop.

| group | bit-14 faults | drop ≤ 0.1 pp or rose | drop 0.1–1 | drop 1–5 | drop 5–20 | drop 20–50 | drop > 50 | non-finite |
|---|---|---|---|---|---|---|---|---|
| stage1 | 13968 | 6378 | 1428 | 20 | 10 | 20 | 5797 | 315 |
| stage2 | 50688 | 26229 | 1809 | 15 | 26 | 31 | 21491 | 1087 |
| stage3 | 202752 | 108904 | 1252 | 166 | 324 | 1192 | 88535 | 2379 |
| fc | 640 | 0 | 0 | 0 | 314 | 0 | 112 | 214 |

Q3c. Weight magnitudes (all weights in the FP16 model) and the bit-14 regime they fall in. |w| < 1: ×65,536. 1 ≤ |w| < 2: exponent all ones → inf/NaN. |w| ≥ 2: bit 14 already set → shrinks.

| group | weights | median |w| | 99th pct |w| | max |w| | 1 ≤ |w| < 2 | |w| ≥ 2 |
|---|---|---|---|---|---|---|
| stage1 | 13,968 | 0.0617 | 0.348 | 1.521 | 7 | 0 |
| stage2 | 50,688 | 0.0529 | 0.234 | 0.437 | 0 | 0 |
| stage3 | 202,752 | 0.0363 | 0.190 | 0.446 | 0 | 0 |
| fc | 640 | 0.2088 | 1.038 | 1.443 | 8 | 0 |
| (of which stem conv1.weight) | 144 | 0.2418 | 1.362 | 1.521 | 7 | 0 |

Bit-14 faults by |w| band and sign of w (faulted weights only).

| group | band | sign | faults | damaging | non-finite | median accuracy |
|---|---|---|---|---|---|---|
| stage1 | |w| < 1 | w > 0 | 6076 | 6071 | 305 | 0.1196 |
| stage1 | |w| < 1 | w < 0 | 7885 | 1512 | 3 | 0.9331 |
| stage1 | 1 ≤ |w| < 2 | w > 0 | 3 | 3 | 3 | 0.1000 |
| stage1 | 1 ≤ |w| < 2 | w < 0 | 4 | 4 | 4 | 0.1000 |
| stage2 | |w| < 1 | w > 0 | 22681 | 22669 | 1087 | 0.1072 |
| stage2 | |w| < 1 | w < 0 | 28007 | 1790 | 0 | 0.9333 |
| stage3 | |w| < 1 | w > 0 | 92871 | 92749 | 2379 | 0.1001 |
| stage3 | |w| < 1 | w < 0 | 109881 | 1099 | 0 | 0.9333 |
| fc | |w| < 1 | w > 0 | 213 | 213 | 101 | 0.1006 |
| fc | |w| < 1 | w < 0 | 419 | 419 | 105 | 0.8387 |
| fc | 1 ≤ |w| < 2 | w > 0 | 8 | 8 | 8 | 0.1000 |

Q3d. Conv bit-14 faults: does sign(w) × sign(BN γ) predict damage? Every conv except the stem reads ReLU outputs (≥ 0), so ×65,536 pushes its output channel hugely in the direction of sign(w); the next batch norm multiplies by γ/√var. Prediction: 'up' (hugely positive after BN, passes the next ReLU) → damaging; 'down' (hugely negative, zeroed by ReLU) → mostly harmless. The stem reads normalized pixels, which can be negative, so the rule is not expected to hold there.

| group | tensors | bit-14 faults | 'up': damaging | 'down': damaging | 'up': non-finite | 'down': non-finite | 'up': median drop (pp) | 'down': median drop (pp) | rule agrees |
|---|---|---|---|---|---|---|---|---|---|
| stage1 | stem conv1 | 144 | 69 of 69 | 75 of 75 | 15 | 7 | 82.76 | 82.94 | 69 of 144 |
| stage1 | rest | 13824 | 6005 of 6010 | 1441 of 7814 | 293 | 0 | 81.34 | 0.01 | 12378 of 13824 |
| stage2 | rest | 50688 | 22669 of 22681 | 1790 of 28007 | 1087 | 0 | 82.60 | -0.01 | 48886 of 50688 |
| stage3 | rest | 202752 | 92749 of 92871 | 1099 of 109881 | 2379 | 0 | 83.31 | -0.01 | 201531 of 202752 |

The same conv bit-14 faults (stem excluded), binned by accuracy drop.

| group | prediction | faults | drop ≤ 0.1 pp or rose | drop 0.1–1 | drop 1–5 | drop 5–20 | drop 20–50 | drop > 50 | non-finite |
|---|---|---|---|---|---|---|---|---|---|
| stage1 | 'up' | 6010 | 5 | 4 | 3 | 10 | 20 | 5675 | 293 |
| stage1 | 'down' | 7814 | 6373 | 1424 | 17 | 0 | 0 | 0 | 0 |
| stage2 | 'up' | 22681 | 12 | 19 | 15 | 26 | 31 | 21491 | 1087 |
| stage2 | 'down' | 28007 | 26217 | 1790 | 0 | 0 | 0 | 0 | 0 |
| stage3 | 'up' | 92871 | 122 | 153 | 166 | 324 | 1192 | 88535 | 2379 |
| stage3 | 'down' | 109881 | 108782 | 1099 | 0 | 0 | 0 | 0 | 0 |

Q3e. fc bit-14 faults predicted from the clean network alone. fc's inputs are averages of ReLU outputs, so all ≥ 0 (min here 0). A fault on fc.weight[c, j] adds (w_new − w)·a_j to class c's score and to nothing else. Predicted class: non-finite if w_new is inf/NaN or any new score reaches ±65,520 (FP16 overflow); otherwise SDC or masked from the new argmax. Predicted accuracy from the new argmax.

Pooled features: share of images with a_j > 0, median over the 64 features 1.000 (min 0.995); per-feature maximum over images: median 3.13, range 1.89–6.00. A finite bit-14 weight overflows a score when 65,536·|w|·a_j ≳ 65,504, i.e. |w|·a_j ≳ 1.

The same formula applied to every fc fault (all 16 bits), against the logged class and accuracy:

| bits | fc faults | class predicted correctly | accuracy within one image | damaging (logged) | non-finite (predicted) |
|---|---|---|---|---|---|
| mantissa (0–9) | 6400 | 6316 of 6400 | 6400 of 6400 | 0 | 0 |
| exponent 10–13 | 2560 | 2541 of 2560 | 2558 of 2560 | 21 | 0 |
| exponent 14 | 640 | 640 of 640 | 632 of 632 | 640 | 214 |
| sign (15) | 640 | 635 of 640 | 640 of 640 | 27 | 0 |

Bit 14 in detail.

Class predicted correctly: 640 of 640. Accuracy predicted (faults with a finite new weight, 632): within 0.01 pp (one image) for 631, within 0.1 pp for 632; largest miss 0.01 pp.

How fc's bit-14 faults became non-finite (route predicted from w and the features, class as logged):

| predicted route | faults | logged non-finite | logged SDC | logged masked |
|---|---|---|---|---|
| finite | 426 | 0 | 426 | 0 |
| overflow | 206 | 206 | 0 | 0 |
| weight NaN/inf | 8 | 8 | 0 | 0 |

Rule of thumb, sign of w (fc bit-14 faults with finite new weight): w > 0 → class c wins for (almost) every image with a_j > 0 → accuracy near 10%; w < 0 → class c is (almost) never predicted → accuracy falls by class c's share of correct answers.

| sign | faults | median accuracy | range | rule | median |acc − rule| (pp) | max |acc − rule| (pp) |
|---|---|---|---|---|---|---|
| w > 0 | 213 | 0.1006 | 0.1000–0.2773 | share of images labelled c | 0.06 | 17.73 |
| w < 0 | 419 | 0.8387 | 0.8344–0.8697 | ref − (correct images of class c) | 0.36 | 1.62 |

- w > 0 exception: fc.weight[2, 25] w = 0.00184, max a_j = 3.89, so the added score is at most 468.8; accuracy 0.2773.
- w > 0 exception: fc.weight[2, 46] w = 0.0047, max a_j = 2.82, so the added score is at most 867.3; accuracy 0.1888.


# CIFAR-10: logs\exhaustive_cifar10\faults.csv

4,293,376 faults on 268,336 weights. Fault-free FP16 accuracy 0.9135. Masked 1,898,103, SDC 2,377,298 (large 182,375), non-finite 17,975, damaging 200,350 (4.67%).

## Q1. Layer size against faults

Per group (interval: 95% bootstrap over weights).

| group | weights in group | weights sampled | faults | SDC % | damaging % | non-finite | bit-14 damaging |
|---|---|---|---|---|---|---|---|
| stage1 | 14,256 | 14256 | 228096 | 85.8 (exact) | 7.9 (exact) | 1163 | 12464 of 14256 |
| stage2 | 50,688 | 50688 | 811008 | 72.6 (exact) | 5.7 (exact) | 2415 | 38987 of 50688 |
| stage3 | 202,752 | 202752 | 3244032 | 48.9 (exact) | 4.2 (exact) | 13955 | 120457 of 202752 |
| fc | 640 | 640 | 10240 | 50.0 (exact) | 8.7 (exact) | 442 | 640 of 640 |

Per tensor. 'expected' = weights a uniform draw of 150 per group puts in this tensor on average.

| tensor | size | weights sampled (expected) | SDC % | damaging % | damaging faults | bit-14 damaging |
|---|---|---|---|---|---|---|
| conv1.weight | 432 | 432 (432.0) | 92.9 (exact) | 14.9 (exact) | 1031 | 432 of 432 |
| layer1.0.conv1.weight | 2,304 | 2304 (2304.0) | 85.7 (exact) | 8.2 (exact) | 3018 | 2006 of 2304 |
| layer1.0.conv2.weight | 2,304 | 2304 (2304.0) | 85.7 (exact) | 8.4 (exact) | 3101 | 2128 of 2304 |
| layer1.1.conv1.weight | 2,304 | 2304 (2304.0) | 86.9 (exact) | 7.2 (exact) | 2653 | 1756 of 2304 |
| layer1.1.conv2.weight | 2,304 | 2304 (2304.0) | 85.0 (exact) | 6.9 (exact) | 2557 | 2036 of 2304 |
| layer1.2.conv1.weight | 2,304 | 2304 (2304.0) | 86.2 (exact) | 8.3 (exact) | 3067 | 1910 of 2304 |
| layer1.2.conv2.weight | 2,304 | 2304 (2304.0) | 83.6 (exact) | 6.9 (exact) | 2544 | 2196 of 2304 |
| layer2.0.conv1.weight | 4,608 | 4608 (4608.0) | 85.3 (exact) | 8.0 (exact) | 5905 | 4195 of 4608 |
| layer2.0.conv2.weight | 9,216 | 9216 (9216.0) | 76.1 (exact) | 5.9 (exact) | 8649 | 7452 of 9216 |
| layer2.1.conv1.weight | 9,216 | 9216 (9216.0) | 73.2 (exact) | 5.8 (exact) | 8550 | 6814 of 9216 |
| layer2.1.conv2.weight | 9,216 | 9216 (9216.0) | 71.5 (exact) | 5.3 (exact) | 7766 | 6999 of 9216 |
| layer2.2.conv1.weight | 9,216 | 9216 (9216.0) | 72.2 (exact) | 5.6 (exact) | 8323 | 6736 of 9216 |
| layer2.2.conv2.weight | 9,216 | 9216 (9216.0) | 63.7 (exact) | 5.0 (exact) | 7385 | 6791 of 9216 |
| layer3.0.conv1.weight | 18,432 | 18432 (18432.0) | 60.9 (exact) | 5.8 (exact) | 16977 | 14650 of 18432 |
| layer3.0.conv2.weight | 36,864 | 36864 (36864.0) | 56.0 (exact) | 4.7 (exact) | 27980 | 25527 of 36864 |
| layer3.1.conv1.weight | 36,864 | 36864 (36864.0) | 52.7 (exact) | 4.2 (exact) | 24682 | 21382 of 36864 |
| layer3.1.conv2.weight | 36,864 | 36864 (36864.0) | 49.6 (exact) | 3.9 (exact) | 23158 | 21022 of 36864 |
| layer3.2.conv1.weight | 36,864 | 36864 (36864.0) | 50.8 (exact) | 4.2 (exact) | 24523 | 20511 of 36864 |
| layer3.2.conv2.weight | 36,864 | 36864 (36864.0) | 29.6 (exact) | 3.0 (exact) | 17591 | 17365 of 36864 |
| fc.weight | 640 | 640 (640.0) | 50.0 (exact) | 8.7 (exact) | 890 | 640 of 640 |

Spearman rank correlation over 20 tensors: size vs SDC share -0.75; size vs damaging share -0.94. Convolutions only (19 tensors, without fc): SDC -0.95, damaging -0.93.

Size with depth held fixed: in stages 2 and 3, `layerN.0.conv1` has half the weights of the other convs.

| group | tensors | size | weights sampled | SDC % | damaging % |
|---|---|---|---|---|---|
| stage2 | first conv (half size) | 4,608 each | 4608 | 85.3 (exact) | 8.0 (exact) |
| stage2 | other convs | 9,216 each | 46080 | 71.3 (exact) | 5.5 (exact) |
| stage3 | first conv (half size) | 18,432 each | 18432 | 60.9 (exact) | 5.8 (exact) |
| stage3 | other convs | 36,864 each | 184320 | 47.7 (exact) | 4.0 (exact) |

## Q2. How many faults do damage

| bit | faults | large SDC | non-finite | damaging | % of this bit's faults | % of all damaging |
|---|---|---|---|---|---|---|
| 0 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 1 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 2 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 3 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 4 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 5 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 6 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 7 | 268336 | 0 | 0 | 0 | 0.0 | 0.0 |
| 8 | 268336 | 3 | 0 | 3 | 0.0 | 0.0 |
| 9 | 268336 | 33 | 0 | 33 | 0.0 | 0.0 |
| 10 | 268336 | 207 | 0 | 207 | 0.1 | 0.1 |
| 11 | 268336 | 3176 | 0 | 3176 | 1.2 | 1.6 |
| 12 | 268336 | 20046 | 0 | 20046 | 7.5 | 10.0 |
| 13 | 268336 | 2699 | 0 | 2699 | 1.0 | 1.3 |
| 14 | 268336 | 154573 | 17975 | 172548 | 64.3 | 86.1 |
| 15 | 268336 | 1638 | 0 | 1638 | 0.6 | 0.8 |

Damaging faults by group and bit field.

| group | damaging | bit 14 | bit 15 (sign) | bits 10–13 | bits 0–9 | % of all damaging |
|---|---|---|---|---|---|---|
| stage1 | 17971 | 12464 | 944 | 4532 | 31 | 9.0 |
| stage2 | 46578 | 38987 | 487 | 7101 | 3 | 23.2 |
| stage3 | 134911 | 120457 | 99 | 14355 | 0 | 67.3 |
| fc | 890 | 640 | 108 | 140 | 2 | 0.4 |

Damaging faults outside bit 14, by bit and group:

| group | bit 8 | bit 9 | bit 10 | bit 11 | bit 12 | bit 13 | bit 15 |
|---|---|---|---|---|---|---|---|
| stage1 | 3 | 28 | 154 | 1330 | 2561 | 487 | 944 |
| stage2 | 0 | 3 | 30 | 1077 | 5387 | 607 | 487 |
| stage3 | 0 | 0 | 2 | 727 | 12053 | 1573 | 99 |
| fc | 0 | 2 | 21 | 42 | 45 | 32 | 108 |

Groups were sampled equally, so the overall 4.67% treats fc (640 weights) like stage 3. Weighting each group by its real size gives the chance that a fault at a uniformly random weight and bit of the whole network does damage, and where those damaging faults sit:

| group | % of network's weights | damaging % of its faults | % of the network's damaging faults |
|---|---|---|---|
| stage1 | 5.31 | 7.88 (exact) | 9.0 |
| stage2 | 18.89 | 5.74 (exact) | 23.2 |
| stage3 | 75.56 | 4.16 (exact) | 67.3 |
| fc | 0.24 | 8.69 (exact) | 0.4 |

Network-wide damaging share (size-weighted): 4.67% (exact), i.e. about 200,350 of the 4,293,376 possible single-bit weight faults.

## Q3. Where fc stands out, and why

Q3a. fc against the other groups on each measure.

| group | SDC % | large SDC % | non-finite % | damaging % | bit-14 damaging | median drop of large SDC (pp) | median bit-14 drop (pp) | worst bit-14 accuracy |
|---|---|---|---|---|---|---|---|---|
| stage1 | 85.8 (exact) | 7.4 (exact) | 0.5 (exact) | 7.9 (exact) | 12464 of 14256 | 0.62 | 3.81 | 0.0597 |
| stage2 | 72.6 (exact) | 5.4 (exact) | 0.3 (exact) | 5.7 (exact) | 38987 of 50688 | 0.68 | 0.46 | 0.0430 |
| stage3 | 48.9 (exact) | 3.7 (exact) | 0.4 (exact) | 4.2 (exact) | 120457 of 202752 | 78.92 | 0.19 | 0.0166 |
| fc | 50.0 (exact) | 4.4 (exact) | 4.3 (exact) | 8.7 (exact) | 640 of 640 | 0.52 | 9.10 | 0.1000 |

All bit-14 faults: median drop 0.30 pp (non-finite faults included at their logged accuracy).

Q3b. Bit-14 outcomes, binned by accuracy drop.

| group | bit-14 faults | drop ≤ 0.1 pp or rose | drop 0.1–1 | drop 1–5 | drop 5–20 | drop 20–50 | drop > 50 | non-finite |
|---|---|---|---|---|---|---|---|---|
| stage1 | 14256 | 1792 | 4194 | 1254 | 101 | 25 | 5727 | 1163 |
| stage2 | 50688 | 11701 | 15460 | 507 | 63 | 43 | 20499 | 2415 |
| stage3 | 202752 | 82295 | 26840 | 124 | 266 | 1198 | 78074 | 13955 |
| fc | 640 | 0 | 1 | 0 | 130 | 0 | 67 | 442 |

Q3c. Weight magnitudes (all weights in the FP16 model) and the bit-14 regime they fall in. |w| < 1: ×65,536. 1 ≤ |w| < 2: exponent all ones → inf/NaN. |w| ≥ 2: bit 14 already set → shrinks.

| group | weights | median |w| | 99th pct |w| | max |w| | 1 ≤ |w| < 2 | |w| ≥ 2 |
|---|---|---|---|---|---|---|
| stage1 | 14,256 | 0.0898 | 0.556 | 1.994 | 19 | 0 |
| stage2 | 50,688 | 0.0715 | 0.319 | 0.951 | 0 | 0 |
| stage3 | 202,752 | 0.0519 | 0.236 | 0.518 | 0 | 0 |
| fc | 640 | 0.3881 | 1.514 | 1.728 | 37 | 0 |
| (of which stem conv1.weight) | 432 | 0.2280 | 1.362 | 1.994 | 17 | 0 |

Bit-14 faults by |w| band and sign of w (faulted weights only).

| group | band | sign | faults | damaging | non-finite | median accuracy |
|---|---|---|---|---|---|---|
| stage1 | |w| < 1 | w > 0 | 6691 | 6690 | 1106 | 0.1000 |
| stage1 | |w| < 1 | w < 0 | 7546 | 5755 | 38 | 0.9101 |
| stage1 | 1 ≤ |w| < 2 | w > 0 | 11 | 11 | 11 | 0.1000 |
| stage1 | 1 ≤ |w| < 2 | w < 0 | 8 | 8 | 8 | 0.1000 |
| stage2 | |w| < 1 | w > 0 | 22999 | 22999 | 2415 | 0.1000 |
| stage2 | |w| < 1 | w < 0 | 27689 | 15988 | 0 | 0.9122 |
| stage3 | |w| < 1 | w > 0 | 93710 | 93690 | 13955 | 0.1027 |
| stage3 | |w| < 1 | w < 0 | 109042 | 26767 | 0 | 0.9131 |
| fc | |w| < 1 | w > 0 | 224 | 224 | 156 | 0.1012 |
| fc | |w| < 1 | w < 0 | 379 | 379 | 249 | 0.8240 |
| fc | 1 ≤ |w| < 2 | w > 0 | 34 | 34 | 34 | 0.1000 |
| fc | 1 ≤ |w| < 2 | w < 0 | 3 | 3 | 3 | 0.1000 |

Q3d. Conv bit-14 faults: does sign(w) × sign(BN γ) predict damage? Every conv except the stem reads ReLU outputs (≥ 0), so ×65,536 pushes its output channel hugely in the direction of sign(w); the next batch norm multiplies by γ/√var. Prediction: 'up' (hugely positive after BN, passes the next ReLU) → damaging; 'down' (hugely negative, zeroed by ReLU) → mostly harmless. The stem reads normalized pixels, which can be negative, so the rule is not expected to hold there.

| group | tensors | bit-14 faults | 'up': damaging | 'down': damaging | 'up': non-finite | 'down': non-finite | 'up': median drop (pp) | 'down': median drop (pp) | rule agrees |
|---|---|---|---|---|---|---|---|---|---|
| stage1 | stem conv1 | 432 | 209 of 209 | 223 of 223 | 50 | 45 | 81.54 | 81.25 | 209 of 432 |
| stage1 | rest | 13824 | 6492 of 6493 | 5540 of 7331 | 1067 | 1 | 81.35 | 0.32 | 8283 of 13824 |
| stage2 | rest | 50688 | 22999 of 22999 | 15988 of 27689 | 2415 | 0 | 81.35 | 0.13 | 34700 of 50688 |
| stage3 | rest | 202752 | 93690 of 93710 | 26767 of 109042 | 13955 | 0 | 81.08 | 0.04 | 175965 of 202752 |

The same conv bit-14 faults (stem excluded), binned by accuracy drop.

| group | prediction | faults | drop ≤ 0.1 pp or rose | drop 0.1–1 | drop 1–5 | drop 5–20 | drop 20–50 | drop > 50 | non-finite |
|---|---|---|---|---|---|---|---|---|---|
| stage1 | 'up' | 6493 | 1 | 1 | 5 | 8 | 20 | 5391 | 1067 |
| stage1 | 'down' | 7331 | 1791 | 4193 | 1249 | 93 | 4 | 0 | 1 |
| stage2 | 'up' | 22999 | 0 | 9 | 8 | 25 | 43 | 20499 | 2415 |
| stage2 | 'down' | 27689 | 11701 | 15451 | 499 | 38 | 0 | 0 | 0 |
| stage3 | 'up' | 93710 | 20 | 73 | 124 | 266 | 1198 | 78074 | 13955 |
| stage3 | 'down' | 109042 | 82275 | 26767 | 0 | 0 | 0 | 0 | 0 |

Q3e. fc bit-14 faults predicted from the clean network alone. fc's inputs are averages of ReLU outputs, so all ≥ 0 (min here 0). A fault on fc.weight[c, j] adds (w_new − w)·a_j to class c's score and to nothing else. Predicted class: non-finite if w_new is inf/NaN or any new score reaches ±65,520 (FP16 overflow); otherwise SDC or masked from the new argmax. Predicted accuracy from the new argmax.

Pooled features: share of images with a_j > 0, median over the 64 features 0.999 (min 0.991); per-feature maximum over images: median 4.07, range 2.23–7.46. A finite bit-14 weight overflows a score when 65,536·|w|·a_j ≳ 65,504, i.e. |w|·a_j ≳ 1.

The same formula applied to every fc fault (all 16 bits), against the logged class and accuracy:

| bits | fc faults | class predicted correctly | accuracy within one image | damaging (logged) | non-finite (predicted) |
|---|---|---|---|---|---|
| mantissa (0–9) | 6400 | 5847 of 6400 | 6393 of 6400 | 2 | 0 |
| exponent 10–13 | 2560 | 2543 of 2560 | 2550 of 2560 | 140 | 0 |
| exponent 14 | 640 | 640 of 640 | 603 of 603 | 640 | 442 |
| sign (15) | 640 | 636 of 640 | 638 of 640 | 108 | 0 |

Bit 14 in detail.

Class predicted correctly: 640 of 640. Accuracy predicted (faults with a finite new weight, 603): within 0.01 pp (one image) for 601, within 0.1 pp for 603; largest miss 0.01 pp.

How fc's bit-14 faults became non-finite (route predicted from w and the features, class as logged):

| predicted route | faults | logged non-finite | logged SDC | logged masked |
|---|---|---|---|---|
| overflow | 405 | 405 | 0 | 0 |
| finite | 198 | 0 | 198 | 0 |
| weight NaN/inf | 37 | 37 | 0 | 0 |

Rule of thumb, sign of w (fc bit-14 faults with finite new weight): w > 0 → class c wins for (almost) every image with a_j > 0 → accuracy near 10%; w < 0 → class c is (almost) never predicted → accuracy falls by class c's share of correct answers.

| sign | faults | median accuracy | range | rule | median |acc − rule| (pp) | max |acc − rule| (pp) |
|---|---|---|---|---|---|---|
| w > 0 | 224 | 0.1012 | 0.1000–0.9113 | share of images labelled c | 0.12 | 81.13 |
| w < 0 | 379 | 0.8240 | 0.8210–0.8431 | ref − (correct images of class c) | 0.51 | 1.26 |

- w > 0 exception: fc.weight[2, 9] w = 3.67e-05, max a_j = 3.96, so the added score is at most 12.7; accuracy 0.9113.
- w > 0 exception: fc.weight[2, 50] w = 0.00123, max a_j = 5.37, so the added score is at most 433.7; accuracy 0.2750.
- w > 0 exception: fc.weight[7, 13] w = 0.00295, max a_j = 5.41, so the added score is at most 1046.8; accuracy 0.2383.
- w > 0 exception: fc.weight[9, 54] w = 0.00323, max a_j = 6.50, so the added score is at most 1373.9; accuracy 0.2083.


