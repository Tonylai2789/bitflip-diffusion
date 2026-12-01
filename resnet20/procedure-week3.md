# Procedure: Week 3 (Nov 24 – Nov 30, 2026), every single-bit fault in ResNet-20

What we did, step by step, with every setting needed to repeat it. The results are in [`results-exhaustive-2026-11-29.md`](results-exhaustive-2026-11-29.md). The check of last week's conclusions against these results is in [`hypotheses-check-2026-11-30.md`](hypotheses-check-2026-11-30.md). A short overview is in [`README.md`](README.md). The dated record of each action is in [`work-log.md`](work-log.md).

**The task:** Week 2 tested a sample of 600 weights per network ([`procedure-week2.md`](procedure-week2.md)). This week we tested **every** weight, so the counts are exact, and then checked which of Week 2's conclusions still hold.

Everything not listed here is unchanged from Week 2: the same machine and software, the same two trained networks, the same fault model, classes and reference.

## 1. What was run

| | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| Weights tested (every conv and linear weight) | 268,048 | 268,336 |
| Faults (weights × 16 bits) | 4,288,768 | 4,293,376 |
| Test images per fault | 10,000 | 10,000 |
| Model loaded | `logs/fmnist_train/model_fp32.pt` | `logs/cifar10_train/model_fp32.pt` |
| Run folder | `logs/exhaustive_fmnist/` | `logs/exhaustive_cifar10/` |
| Finished | Nov 25, 09:45 | Nov 26, 23:02 |
| Loop time | 30.3 h after the resume | 37.3 h |

The models are the ones trained on Nov 18. Nothing was retrained.

## 2. Steps

### Step 1: add the full run to the code (Nov 24)

Two subcommands were added to [`src/resnet20_fault.py`](src/resnet20_fault.py):

- **`exhaustive`:** goes through every faultable weight in parameter order and flips each of its 16 bits. It uses the same single-fault routine as the sampled run: fingerprint, flip, evaluate, classify, restore, check the fingerprint. It writes the rows to disk after each weight.
- **`exhaustive --resume`:** continues a stopped run. It cuts `faults.csv` back to the last complete weight and carries on from there. Before resuming it checks that the SHA-256 of the code and the config equal those recorded when the run started.
- **`overlap`:** checks that every row of a sampled run appears, unchanged, in the full run.

New tests are in `tests/test_exhaustive.py`. The whole test set then had 55 tests, all passing.

### Step 2: pilot

A short practice run was started, killed and resumed. The rows continued with no gap, and the 48 sampled rows it covered were identical to the Week 2 rows. The practice folder was then deleted.

Speed: one process ran 31.7 faults per second with the GPU about 96% busy. Two processes at once were slower in total (25.4 faults per second), so the two datasets were run one after the other.

### Step 3: the runs

1. Fashion-MNIST was started on Nov 24 from a clean tree at commit `b532da7`.
2. **It stopped once.** The process was killed at 02:59 after 956 weights (15,296 faults), with no error in its output. It was resumed at 03:27 with `--resume`, from a clean tree at commit `f2a865d`. The restart is recorded in `run_start.json`.
3. CIFAR-10 started by itself when Fashion-MNIST finished.

The PC's sleep and hibernate were turned off for the runs.

### Step 4: checks on the finished runs (Nov 29)

| Check | Fashion-MNIST | CIFAR-10 |
|---|---|---|
| Rows in `faults.csv` equal the planned faults, and each fault appears exactly once | yes | yes |
| Class totals recounted from `faults.csv` equal `run.json` | yes | yes |
| `overlap`: Week 2 sampled rows found unchanged in the full run | 9,600 of 9,600 | 9,600 of 9,600 |
| `faults.csv` rehashed, equal to the SHA-256 in `run.json` | yes | yes |
| Recorded commit | `b532da7`, clean; resumed at `f2a865d`, clean | `f2a865d`, **marked as not clean** |

**Two things that differ from the Week 2 rules:**

- **The CIFAR-10 run is marked `git_dirty: true`.** The likely cause is an uncommitted row in the work log. The SHA-256 hashes of the code and config recorded at its start equal those of the clean Fashion-MNIST run. Details are in the results note, section 2.
- **Each run was done once, not twice.** A second pass would need about three more days of GPU time. The check for repeatability is the overlap with the Week 2 rows, which covers about 0.2% of the faults.

### Step 5: tables and figures

| Script | What it does | Output |
|---|---|---|
| `resnet20_fault.py summarize` | Counts by bit, field and group | `per_bit.csv`, `per_field.csv`, `per_group.csv` in each run folder |
| [`src/analyze_damage.py`](src/analyze_damage.py) | The Week 2 damage analysis, on the full data | [`logs/exhaustive_damage_tables.md`](logs/exhaustive_damage_tables.md) |
| [`src/compare_exact.py`](src/compare_exact.py) | The full run against the Week 2 sample: totals, each bit, each group | [`logs/exhaustive_vs_sampled.txt`](logs/exhaustive_vs_sampled.txt) |
| [`src/make_figures_exhaustive.py`](src/make_figures_exhaustive.py) | Figures `exh1` to `exh6` and the numbers behind the tables | `figures/`, [`figures/exhaustive_numbers.json`](figures/exhaustive_numbers.json) |

The `lo` and `hi` columns that `summarize` adds are Wilson intervals. For the full runs they mean nothing, because every fault was counted.

**Two ways to average.** Week 2 pooled four equally sampled groups. The full run can be averaged the same way ("groups counted equally") or over every weight ("network-wide"). `make_figures_exhaustive.py` computes both, plus the Week 2 sample reweighted by group size. Only the network-wide numbers describe the whole network.

### Step 6: check last week's conclusions (Nov 30)

1. We listed 33 statements from the two Week 2 write-ups: totals, bits, direction of the flip, where in the network, how bit 14 does its damage, and the sample itself.
2. For each statement we chose a test that the full data can answer.
3. [`src/check_hypotheses.py`](src/check_hypotheses.py) runs the tests and prints [`logs/hypotheses_check.md`](logs/hypotheses_check.md). It also writes figures `hyp1` to `hyp3`.
4. Each statement got one of four verdicts: confirmed, confirmed with a correction, not confirmed, or can't be tested yet.

**The GPU tests** (`--gpu`). Four of the Week 2 explanations were about values inside the network, which `faults.csv` does not record. For these, the script reruns about 180 faults per dataset and reads the values with hooks. The faults are drawn from the full fault list with seed `20261130`. Every rerun fault must give the same class and accuracy as its logged row, or the script stops.

| Test | Faults used | What is measured |
|---|---|---|
| 1. Does the huge value pass the ReLU? | 20 "up" and 20 "down" bit-14 faults in each of stages 1, 2 and 3 | The highest and lowest value in the faulted channel, after the batch norm that follows the faulted convolution |
| 2. Why is the first layer always damaged? | 20 "up" and 20 "down" bit-14 faults in the stem | The same, plus the share of fault-free stem inputs that are negative |
| 3. Is a "down" flip like losing one channel? | The "down" faults of test 1 whose convolution is the first in its block | Accuracy with the fault, against accuracy with that channel switched off (batch-norm scale and shift set to 0) |
| 4. Where does a non-finite value first appear? | 20 non-finite convolution faults | The first layer whose output holds inf or NaN |

A bit-14 flip is "up" when sign(weight) × sign(batch-norm scale) is positive, and "down" otherwise.

The script was run three times and gave the same numbers each time.

### Step 7: share the raw data

The two `faults.csv` files are about 360 MB each, too large for git. They stay on the PC. A copy is in a shared Google Drive folder:

1. Each file was split by layer group into 6 parts: stem + stage 1, stage 2, the three blocks of stage 3, and `fc`.
2. Each part is a complete CSV with its own header, compressed with xz. pandas reads it directly.
3. Joined in order, with the headers of parts 2 to 6 dropped, the parts rebuild a file with the original SHA-256. This was checked for both datasets.

The folder link is not in this repo, because the repo is public.

## 3. Commands

From `resnet20/`, with its own environment:

```
.venv\Scripts\python.exe -m pytest tests/ -v -rs
.venv\Scripts\python.exe src\resnet20_fault.py exhaustive --model logs\fmnist_train\model_fp32.pt --run-name exhaustive_fmnist
.venv\Scripts\python.exe src\resnet20_fault.py exhaustive --model logs\cifar10_train\model_fp32.pt --run-name exhaustive_cifar10
.venv\Scripts\python.exe src\resnet20_fault.py summarize logs\exhaustive_fmnist
.venv\Scripts\python.exe src\resnet20_fault.py summarize logs\exhaustive_cifar10
.venv\Scripts\python.exe src\resnet20_fault.py overlap logs\exhaustive_fmnist logs\fmnist_campaign_a
.venv\Scripts\python.exe src\resnet20_fault.py overlap logs\exhaustive_cifar10 logs\cifar10_campaign_a
```

If a run stops:

```
.venv\Scripts\python.exe src\resnet20_fault.py exhaustive --resume logs\exhaustive_fmnist
```

The analysis, once both `faults.csv` files are in their run folders:

```
.venv\Scripts\python.exe src\analyze_damage.py logs\exhaustive_fmnist\faults.csv logs\exhaustive_cifar10\faults.csv
.venv\Scripts\python.exe src\compare_exact.py
.venv\Scripts\python.exe src\make_figures_exhaustive.py
.venv\Scripts\python.exe src\check_hypotheses.py --gpu > logs\hypotheses_check.md
```

`analyze_damage.py` and `compare_exact.py` print their output. The saved copies are the two files in the table in step 5.

## 4. Output files

| File | In git? | Contents |
|---|---|---|
| `logs/exhaustive_*/faults.csv` | no (on the PC and in the Drive folder) | The same 8 columns as Week 2: `group, tensor, element_index, bit, original_value, new_value, class, accuracy`. One row per fault. |
| `logs/exhaustive_*/run.json`, `run_start.json` | yes | Commit, clean-tree flag, versions, hashes, class totals, timings, and any restart |
| `logs/exhaustive_*/per_bit.csv`, `per_field.csv`, `per_group.csv` | yes | Counts and shares by bit, field and group |
| `logs/overlap_exhaustive_*.json` | yes | The result of the overlap check |
| `logs/exhaustive_*_console.txt` | yes | What each run printed |

## 5. Limits of the procedure

- The counts are exact for these two trained networks only. Nothing was retrained.
- Only conv and linear weights were faulted, one bit at a time.
- Each full run was done once.
- The GPU tests cover 20 faults per kind and location. Test 3 rests on 6 to 12 faults per group.
