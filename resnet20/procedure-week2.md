# Procedure: Week 2 (Nov 10 – Nov 23, 2026), ResNet-20 sampled bit-flip study

What we did, step by step, with every setting needed to repeat it. The results and conclusions are in [`results-2026-11-20.md`](results-2026-11-20.md) and [`analysis-damage-2026-11-23.md`](analysis-damage-2026-11-23.md). A short overview is in [`README.md`](README.md). The dated record of each action is in [`work-log.md`](work-log.md). The week after this one is in [`procedure-week3.md`](procedure-week3.md).

**The task (team Google Doc, "Tasks → Week2" tab):** a 2 × 2 grid of {small VGG-style network, ResNet-20} × {Fashion-MNIST, CIFAR-10}, with the Week 1 fault test run on each. Our group did the ResNet-20 row. Another group did the VGG row.

**Why ResNet-20:** it has convolutions, skip connections and batch normalization, like the main network of a diffusion model.

All official results come from commit `27ee894` with a clean working tree. The planning took Nov 15–17, the official runs were on Nov 18, and the two write-ups followed on Nov 20 and Nov 23.

## 1. Machine and software

| Item | Value |
|---|---|
| Machine | Windows 11 Pro PC, RTX 5090 (32 GB), NVIDIA driver 621.01 |
| Python | 3.12.10, in this folder's own environment (`resnet20/.venv`) |
| Libraries | torch 2.15.0+cu134, torchvision 0.29.2+cu134, numpy 2.5.4, cuDNN 9.26. Full list in [`requirements.txt`](requirements.txt). |

All results come from this one machine. Mac runs are never mixed in.

## 2. Network and data

**ResNet-20** (He et al. 2016, the CIFAR version):

- a 3 × 3 convolution with 16 channels (the stem, `conv1`), then batch norm and ReLU;
- 3 stages of 3 blocks each, with 16, 32 and 64 channels. Stages 2 and 3 start with stride 2, which halves the image grid;
- each block is conv – batch norm – ReLU – conv – batch norm, plus the shortcut, then ReLU;
- global average pooling, then a linear layer to 10 classes (`fc`).

Shortcuts are **option A**: identity, or, where the size changes, every second pixel with the new channels filled with zeros. They have no weights. Convolutions have no bias. Starting weights are He (Kaiming normal) for conv and linear layers.

Weights that can be faulted:

| Group | Layers | CIFAR-10 (3 input channels) | Fashion-MNIST (1 input channel) |
|---|---|---|---|
| Stem | 1 conv | 432 | 144 |
| Stage 1 | 6 convs | 13,824 | 13,824 |
| Stage 2 | 6 convs | 50,688 | 50,688 |
| Stage 3 | 6 convs | 202,752 | 202,752 |
| Final layer (`fc.weight`) | 1 linear | 640 | 640 |
| **Total** | 20 | **268,336** | **268,048** |

All parameters, including the 10 `fc` biases and the batch-norm values: 269,722 and 269,434. The code checks these counts every time it builds the network.

**Data** (torchvision download into `data/`, kept out of git):

- Fashion-MNIST: 60,000 training and 10,000 test images, 1 × 28 × 28.
- CIFAR-10: 50,000 training and 10,000 test images, 3 × 32 × 32.

## 3. The fault model

Unchanged from Week 1 ([`../mnist/procedure-week1.md`](../mnist/procedure-week1.md), section 2):

- one bit of one stored FP16 weight is inverted;
- all 16 bits are tested on every chosen weight;
- the flipped value stays for the whole evaluation of all 10,000 test images;
- the original 16 bits are then written back, and the tensor is checked against a SHA-256 fingerprint taken before the flip;
- the reference is the same trained network with no fault, in FP16.

**Classes**, checked in this order: **non-finite** (any output score is inf or NaN), then **SDC** (all finite, at least one prediction differs from the reference), then **masked**.

**Two changes that ResNet-20 forces:**

- **Sampling by group (D2).** Week 1 drew 150 weights from each weight matrix. ResNet-20 has 20 weight tensors, and the Fashion-MNIST stem has only 144 weights, so that rule can't be applied as written.
- **What counts as a weight (D3).** Week 1 left out biases. Here the batch-norm values are left out too.

## 4. Decisions

Settled by Tony on Nov 17. They are also in [`configs/resnet20.json`](configs/resnet20.json).

| # | Decision | Choice |
|---|---|---|
| D1 | Datasets | Both: the whole ResNet-20 row |
| D2 | Sampling groups | 4 groups: stem + stage 1, stage 2, stage 3, `fc`. 150 distinct weights per group, uniform without repeats: 600 weights × 16 bits = **9,600 faults per dataset** |
| D3 | Batch-norm values | Not faulted, like biases. Only conv and linear weights are. |
| D4 | Seed | Master seed `20261104` (the same as Week 1), with new stream roles for this study |
| D5 | Training | SGD, momentum 0.9, weight decay 1e-4, learning rate 0.1 divided by 10 at epochs 80 and 120, 160 epochs, batch 128, cross-entropy. CIFAR-10: random crop after 4-pixel padding, and horizontal flip. Fashion-MNIST: no augmentation. FP32 on the GPU. |
| D6 | Input scaling | Mean and standard deviation per channel, computed from each training set and written to `run.json` |
| D7 | Allowed FP16 accuracy change | Within 0.1 percentage points of FP32 |
| D8 | Evaluation | Whole network in FP16 on the GPU, cuDNN set to deterministic. Each fault run is done twice and the result files must be byte-identical. |
| D9 | What we hand in | The same as Week 1: per-bit and per-field tables with 95% Wilson intervals, a plot, and comparisons between datasets and with Week 1 |

**Random streams** (`numpy.random.SeedSequence(20261104, spawn_key=(role,))`):

| Role | Purpose |
|---|---|
| 10 | Training, Fashion-MNIST |
| 11 | Training, CIFAR-10 |
| 12 | The one-weight test |
| 13 | Sampling stem + stage 1 |
| 14 | Sampling stage 2 |
| 15 | Sampling stage 3 |
| 16 | Sampling `fc` |

Every role's seed is written to `run.json`.

## 5. Steps

Everything below is in [`src/resnet20_fault.py`](src/resnet20_fault.py) and [`src/bitflip.py`](src/bitflip.py). `bitflip.py` is an unchanged copy of the Week 1 tool.

### Step 1: setup and tests

- Created the environment and pinned it in `requirements.txt`.
- Ran the unit tests (`pytest tests/`): the Week 1 hand tests on CPU and on the GPU, the weight counts of the network, and the Wilson interval check.

### Step 2: data

- The whole set is loaded as one tensor on the GPU, and pixels are divided by 255. No DataLoader.
- Input scaling values, computed over the whole training set:
  - Fashion-MNIST: mean 0.2860, std 0.3530.
  - CIFAR-10: mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616).
- The SHA-256 of the raw dataset files is recorded, and every later run checks it.

### Step 3: train once per dataset (FP32)

Settings as in D5, with `cudnn.benchmark` on. Training took 6.2 min (Fashion-MNIST) and 5.9 min (CIFAR-10).

Training on a GPU does not repeat bit for bit. So each network is trained **once** and saved, and every later run loads the saved file and checks its SHA-256. The two saved models are in git (`logs/fmnist_train/` and `logs/cifar10_train/`).

### Step 4: the FP16 reference

1. Convert the saved network and the test images to FP16.
2. Set cuDNN to deterministic.
3. Evaluate all 10,000 test images in one batch.
4. Save the fault-free FP16 predictions as the reference.

| Check | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| FP32 / FP16 accuracy | 93.33% / 93.32% | 91.38% / 91.35% |
| Difference (limit 0.1 pp) | 0.01 pp | 0.03 pp |
| Two fault-free evaluations give identical outputs | yes | yes |
| Test fault: bit 14 of the largest `fc` weight below 1 changes the outputs, and the restore brings back the exact reference | yes | yes |

### Step 5: choose the weights

- From each of the 4 groups, draw 150 weights uniformly without repeats. Within a group the tensors are joined in parameter order and flat indices are drawn.
- Write them to `chosen_elements.csv` before any flip.

### Step 6: one fault

For each chosen weight and each bit 0–15:

1. Take a SHA-256 fingerprint of the weight's tensor.
2. Flip the bit in place, through an int16 view of the live FP16 tensor.
3. Evaluate all 10,000 test images in one batch.
4. Classify: non-finite, then SDC, then masked.
5. Restore by writing back the saved 16 bits.
6. Check the fingerprint. The run stops if it differs.
7. Write one row to `faults.csv`.

### Step 7: run twice, compare, summarize

- The whole set of 9,600 faults is run twice from the same saved model (`campaign_a`, `campaign_b`). `compare` checks that `chosen_elements.csv` and `faults.csv` are byte-identical. They were, on both datasets.
- `summarize` writes `per_bit.csv`, `per_field.csv` and `per_group.csv` with counts, shares and 95% Wilson intervals, plus a per-bit plot.
- Each run of 9,600 faults took 4.2 min (Fashion-MNIST) and 5.3 min (CIFAR-10).

### Step 8: the one-weight test

A hand check that is not part of the counts. One weight is drawn from all groups, redrawn until its size is below 1, then walked through all 16 bits. The new values are checked by hand:

- Fashion-MNIST: `layer3.1.conv1.weight[29070]` = 0.060333251953125. Bit 14 makes it 3954.0.
- CIFAR-10: `layer3.1.conv1.weight[28942]` = −0.1248779296875. Bit 14 makes it −8184.0.

### Practice runs first, then official runs

Every step was first run as practice on Fashion-MNIST on uncommitted code (`logs/dev_fmnist_*`). The code was then committed (`27ee894`), and all steps were run on both datasets from that exact version. Each `run.json` records the commit and whether the tree was clean.

## 6. Analysis steps

### Figures and the first write-up (Nov 20)

[`src/make_figures.py`](src/make_figures.py) reads the official logs and writes the 5 figures of [`results-2026-11-20.md`](results-2026-11-20.md), plus every plotted count in `figures/numbers.json`. For Figure 5 it evaluates both saved models again and first checks that their fault-free outputs are byte-identical to the reference.

**"Small" and "large" SDC.** The doc's rule counts a fault as SDC if even one of 10,000 predictions changes. To show how much harm SDC does, we split it at a drop of 0.1 pp (10 images). A fault is **damaging** if it is a large SDC or non-finite. This split is ours, not the doc's.

### Damage analysis (Nov 23)

[`src/analyze_damage.py`](src/analyze_damage.py) takes one or more `faults.csv` files and prints every number in [`analysis-damage-2026-11-23.md`](analysis-damage-2026-11-23.md):

- each layer's share of the weights against its share of the damaging faults;
- damaging faults by bit and by group;
- for convolution weights, the outcome of a bit-14 flip against sign(weight) × sign(batch-norm scale);
- for `fc`, a prediction of every bit-14 fault from the fault-free network, using one forward pass on the GPU.

Its intervals are 95% bootstrap intervals that resample weights, not single faults, because the 16 flips of one weight are not independent.

## 7. Commands

From `resnet20/`, on a clean committed tree:

```
.venv\Scripts\python.exe -m pytest tests/ -v -rs
.venv\Scripts\python.exe src/resnet20_fault.py train --dataset fashion_mnist --run-name fmnist_train
.venv\Scripts\python.exe src/resnet20_fault.py one-weight --model logs/fmnist_train/model_fp32.pt --run-name fmnist_one_weight
.venv\Scripts\python.exe src/resnet20_fault.py campaign --model logs/fmnist_train/model_fp32.pt --run-name fmnist_campaign_a
.venv\Scripts\python.exe src/resnet20_fault.py campaign --model logs/fmnist_train/model_fp32.pt --run-name fmnist_campaign_b
.venv\Scripts\python.exe src/resnet20_fault.py compare logs/fmnist_campaign_a logs/fmnist_campaign_b
.venv\Scripts\python.exe src/resnet20_fault.py summarize logs/fmnist_campaign_a
```

Then the same with `--dataset cifar10` and `cifar10_` run names. After both:

```
.venv\Scripts\python.exe src/make_figures.py
.venv\Scripts\python.exe src/analyze_damage.py logs/fmnist_campaign_a/faults.csv logs/cifar10_campaign_a/faults.csv --figures figures
```

Each run writes `logs/<run-name>/` and refuses to overwrite an existing folder.

To recreate the environment:

```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu134
```

## 8. Output files

| File | Contents |
|---|---|
| `chosen_elements.csv` | `group, tensor, element_index, original_value`, in draw order |
| `faults.csv` | `group, tensor, element_index, bit, original_value, new_value, class, accuracy`: one row per fault. `accuracy` is that fault's test accuracy. |
| `per_bit.csv`, `per_field.csv`, `per_group.csv` | `n`, then for each class: `count, share, lo, hi` (Wilson 95%) |
| `run.json` | Commit, clean-tree flag, versions, GPU, seeds, dataset hashes, input scaling, model hash, FP32 and FP16 accuracy, reference hash, test fault, timings |

## 9. Things to know when reading the results

- **The totals are not totals for the whole network.** Each group is a quarter of the sample, but the groups hold very different numbers of weights (stage 3 has 76%, `fc` has 0.24%). Shares for one group or one bit are fine. Shares pooled over the four groups are not network-wide shares. See [`hypotheses-check-2026-11-30.md`](hypotheses-check-2026-11-30.md#2-the-weighting-error-in-last-weeks-totals).
- **Report FP32 accuracy from the fault run's `run.json`, not the training one.** Training uses the fastest convolution algorithms and evaluation uses deterministic ones. The small numeric difference moved 2 of 10,000 Fashion-MNIST images in the practice run.
- **A few test images are near ties.** 26 (Fashion-MNIST) and 34 (CIFAR-10) test images have a gap below 0.1 between their top two scores. Any tiny change can flip one of them, and one flipped image counts as SDC. This is why even bit 0 gives SDC here.

## 10. What decides whether another group's results are comparable

| Choice | Ours | Why it matters |
|---|---|---|
| Fault model | One bit, one stored FP16 weight, whole network in FP16 | Faulting FP32 weights, or converting only the faulty layer to FP16, gives different numbers |
| What can be faulted | Conv and linear weights only | Biases and batch-norm scales are few but sensitive |
| Sampling | 4 depth groups × 150 weights | Sampling uniformly over all weights is dominated by the largest layers |
| Class rule | One changed prediction out of 10,000 is SDC. Non-finite is checked first. | With this rule, near-tie images make even tiny faults count |
| Reference | Fault-free FP16 predictions, not the true labels | Comparing with labels counts differently |
| Test set | All 10,000 images in one batch, cuDNN deterministic | Batch size and convolution algorithm change FP16 rounding |
| Training | The recipe in D5, input scaling from each training set | A differently trained network has different near-tie images |

## 11. Running it on another machine

Not done yet. Two ways:

- **Same models:** skip `train` and run the other commands with new run names, loading our saved models. `chosen_elements.csv` must come out byte-identical to ours, because the choice depends only on the seed and the network's shape. `faults.csv` may differ slightly: another GPU runs different compiled code, so the last bit of an output score can differ and flip a near-tie image.
- **From scratch:** run `train` too. The weights will differ, so compare the tables and their intervals, not single faults.

On Windows, clone with `git clone -c core.autocrlf=false`, or git changes the line endings of our CSV files and the comparison reports a false difference. One evaluation of the test set needs at most 4.1 GB of GPU memory.

## 12. Open questions

1. The Proposal tab lists a diffusion fault injector for Nov 9 – 16, while the Week2 tab lists this grid. We followed the Week2 tab.
2. Parnian's confirmation of D2 (sampling groups), D3 (batch norm left out) and D7 (the 0.1 pp limit).
3. The comparison with the VGG group's results has not been done.
4. `faults.csv` records each fault's accuracy but not how many predictions changed. A net accuracy change can hide images that went wrong while others went right.
