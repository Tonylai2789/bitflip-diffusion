# Procedure: Week 1 (Nov 4 – Nov 9, 2026), MNIST bit-flip study

What we did this week, step by step, with every setting needed to repeat it. The results and conclusions are in [`results-2026-11-09.md`](results-2026-11-09.md). A short overview is in [`README.md`](README.md). The dated record of each action is in [`work-log.md`](work-log.md).

**The task (team Google Doc, "Proposal" tab, *Tasks (Nov 4 – Nov 9)*):** build a tool that flips one bit of one stored weight, test it on a small network, and run a full set of faults with results for each bit. The tool, [`src/bitflip.py`](src/bitflip.py), is reused in the later weeks.

All official results come from commit `757c67a` with a clean working tree.

## 1. Machine and software

| Item | Value |
|---|---|
| Machine | MacBook, Apple M5 Pro, macOS 26.6.2 |
| GPU backend | PyTorch MPS (the Mac's GPU) |
| Python | 3.12.16 |
| Libraries | torch 2.15.0, torchvision 0.29.2, numpy 2.5.4, matplotlib 3.11.2, pytest 9.2.0. Full list in [`requirements-mac.txt`](requirements-mac.txt). |

These results are a separate set from anything run on the Windows RTX 5090 PC. The two are never mixed.

## 2. The fault model

| Question | Rule |
|---|---|
| What is a fault? | Exactly one bit of one stored number is inverted. One fault per evaluation of the test set. |
| What is hit? | One element of `fc1.weight` (784 → 128) or `fc2.weight` (128 → 10). Biases are excluded (138 of 101,770 parameters). |
| Number format | FP16: bit 15 sign, bits 14–10 exponent, bits 9–0 mantissa. Bit 0 is the rightmost bit. |
| Which bits? | All 16, on every chosen element. |
| Which elements? | 150 distinct elements from each matrix, drawn uniformly without repeats: 300 elements, the same for all 16 bits. |
| How long does it last? | The flipped value stays for the whole evaluation. Then the original bits are written back, and the tensor is checked against a SHA-256 fingerprint taken before the flip. |
| What is evaluated? | All 10,000 MNIST test images, the same for every fault. |
| Reference | The same trained network with no fault, in FP16 on the Mac GPU. |

**Classes**, checked in this order. Each fault gets exactly one:

1. **Non-finite:** any output score is inf or NaN.
2. **SDC (silent data corruption):** all scores finite, and at least one of the 10,000 predictions differs from the reference.
3. **Masked:** every prediction equals the reference.

Out of scope: faults in activations, inputs, biases or arithmetic hardware, and more than one flipped bit at a time.

## 3. Choices we made

The team doc left these open. Tony settled them on Nov 8.

| # | Choice | Value |
|---|---|---|
| 1 | Master seed | `20261104`, the only source of randomness |
| 2 | Random streams | `numpy.random.SeedSequence(20261104, spawn_key=(role,))`, one role per purpose |
| 3 | Input scaling | `(pixel / 255 − 0.1307) / 0.3081` |
| 4 | Training | Adam, learning rate 0.001, batch 64, 10 epochs, cross-entropy, no dropout, no weight decay |
| 5 | Allowed FP16 accuracy change | At most 0.1 percentage points (10 of 10,000 images) |
| 6 | Training device | CPU, FP32, so that training repeats exactly |
| 7 | Plot format | PNG |

**Random streams.** Each purpose has its own stream, so no stream is used twice:

| Role | Purpose | Derived seed |
|---|---|---|
| 0 | Training: starting weights and the order of the data | 3501612813 |
| 1 | Choosing the single weight in step 4 | 1608880895 |
| 2 | Sampling `fc1.weight` | 2531023520 |
| 3 | Sampling `fc2.weight` | 4077134792 |

Every run writes its seeds to `run.json`.

## 4. Steps

### Step 0: check that the Mac GPU can do this

`pytest tests/` checks three things on MPS: an FP16 matrix product runs and matches FP32 closely; an int16 view of an FP16 tensor shares its memory, so writing through the view changes the weight; and the hand tests below pass.

Result: 47 passed, none skipped.

### Step 1: train (CPU, FP32)

- Data: torchvision MNIST, 60,000 training and 10,000 test images. The SHA-256 of the four raw files is recorded.
- Network: 784 → 128 (ReLU) → 10. 101,770 parameters, 138 of them biases.
- Trained twice (`train_a`, `train_b`) with the same seed.

Checks and results: both runs gave identical weights (parameter SHA-256 `4ee3056c93ccf1a2a56df7879c3f79464253091babe1bf913ff287c5531db923`). Test accuracy 97.43%. Training took 3.8 s.

### Step 2: store the network in FP16 on the GPU

- Load the saved network, convert it to FP16 and move it to MPS.
- Evaluate all 10,000 test images in one pass.
- Save the fault-free FP16 predictions as the reference.

Checks and results: accuracy 97.43% in FP32 on CPU, FP32 on MPS and FP16 on MPS, so the change is 0.0 points. Two evaluations of the fault-free FP16 network gave byte-identical outputs.

### Step 3: the bit-flip tool ([`src/bitflip.py`](src/bitflip.py))

- **flip:** inverts one bit of one weight through an int16 view of the live tensor, so the network's own memory changes and not a copy. Returns the original 16 bits.
- **restore:** writes the saved 16 bits back. It never restores by flipping again.
- **fingerprint:** SHA-256 of the tensor's raw bytes.

Hand tests, on CPU and on MPS:

| Start value | Bit | Expected |
|---|---|---|
| 0.5 | 14 | 32768.0 |
| 1.0 | 14 | inf |
| 0.5 | 0 | 0.50048828125 |
| 0.5 | 15 | −0.5 |
| any | any | flip then restore leaves the fingerprint unchanged |

**Check on the trained network:** flip bit 14 of the `fc1.weight` element with the largest FP16 size below 1, and confirm the outputs change. Result: `fc1.weight[89696]` went from −0.9482421875 to −62,144.0 and changed 5,165 predictions (accuracy 46.85%). After the restore, the outputs and the fingerprint matched the reference again. If the outputs had not changed, the tool would have been flipping a copy.

### Step 4: one weight through all 16 bits

- Draw one `fc1.weight` element with the role 1 stream, redrawing until its FP16 size is below 1.
- For each bit 0–15: fingerprint, flip, evaluate, classify, restore, check the fingerprint.

Result: `fc1.weight[33719]` (hidden unit 43, pixel 7), value 0.0166, found on the first draw. Only bit 14 changed any answer. Output: [`logs/one_weight/one_weight.csv`](logs/one_weight/one_weight.csv).

### Step 5: the main run (4,800 faults)

1. Draw the 300 elements first, with roles 2 and 3, and write them to `chosen_elements.csv` before any flip.
2. For each element, for each bit 0–15: fingerprint, flip, evaluate all 10,000 images, classify, restore, check the fingerprint. Any failed check stops the whole run.
3. Write one row per fault to `faults.csv`.
4. Run the whole thing twice (`campaign_a`, `campaign_b`) and compare the files.

Checks and results: both runs wrote byte-identical files ([`logs/campaign_compare.json`](logs/campaign_compare.json)). Each run took 10.8 s.

- `chosen_elements.csv`: SHA-256 `80e9c4669122e5da5a9a056083b20bce5988c57ca7a5282c87907bb095ba50ce`
- `faults.csv`: SHA-256 `dae4fa9f643e6b19930a0fade5436df38005e17d2cbbea61d2d22de5ee52ab2e`

### Step 6: summarize

- Read only `faults.csv`.
- For each bit (300 faults) and each field (sign, exponent, mantissa): the count and share of each class, with a 95% Wilson interval.
- Plot the SDC and non-finite shares against bit position.

Outputs: `per_bit.csv`, `per_field.csv`, `per_bit.png` in [`logs/campaign_a/`](logs/campaign_a/).

The same 300 elements are reused for every bit, so faults within a field are not independent. The field intervals treat them as if they were.

### Step 7: independent check

A separate script that uses neither `mnist_fault.py` nor `bitflip.py` re-drew the 300 elements from the seed, recomputed all 4,800 flipped values, recounted the per-bit table and its intervals, and reran 5 faults from scratch. Everything matched.

### Practice runs first, then official runs

Every step was first run as practice on uncommitted code. The code was then committed (`757c67a`), the practice runs were deleted, and every step was run again on that exact version. Each `run.json` records the commit and whether the tree was clean.

## 5. Where the team doc is silent

These are our readings, not changes to its rules.

1. The reference is the fault-free **FP16** network on MPS, because the faulted network is FP16 on MPS.
2. MPS counts as the doc's "GPU runtime".
3. FP32 accuracy is measured on CPU and on MPS. The FP16 check compares FP16 on MPS with FP32 on MPS, so only the precision differs.
4. "Size below 1" in step 4 uses the FP16 value. An FP32 weight such as 0.9999 rounds to 1.0 in FP16, and bit 14 of 1.0 gives inf.
5. The device can decide whether a large exponent fault ends as non-finite or SDC, so the results are specific to the Mac GPU.
6. CSV files use LF line endings, so they match byte for byte across machines.

## 6. Options we decided against

- **FP16 on the CPU instead of the GPU:** the doc ties CPU use to FP32 storage, and the bit layout is the same on any device.
- **Training on the GPU:** no speed gain for a network this small, and no guarantee that it repeats exactly.
- **A second full run in FP32:** not asked for. A one-off FP32 check was run for short answer 3 and is described in the results file.

## 7. Commands

On a Mac with Apple silicon. From the repo root, once:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r mnist/requirements-mac.txt
cd mnist
```

Then, from `mnist/`:

```bash
pytest tests/ -v -rs
python src/mnist_fault.py train --run-name train_a
python src/mnist_fault.py train --run-name train_b
python src/mnist_fault.py compare logs/train_a logs/train_b
python src/mnist_fault.py one-weight --model logs/train_a/model_fp32.pt --run-name one_weight
python src/mnist_fault.py campaign --model logs/train_a/model_fp32.pt --run-name campaign_a
python src/mnist_fault.py campaign --model logs/train_a/model_fp32.pt --run-name campaign_b
python src/mnist_fault.py compare logs/campaign_a logs/campaign_b
python src/mnist_fault.py summarize logs/campaign_a
```

The whole sequence takes under a minute. Settings are in [`configs/mnist.json`](configs/mnist.json).

## 8. Output files

| File | Contents |
|---|---|
| `chosen_elements.csv` | `tensor, element_index, original_value`, in draw order |
| `faults.csv` | `tensor, element_index, bit, original_value, new_value, class, accuracy`: one row per fault |
| `per_bit.csv`, `per_field.csv` | `n`, then for each class: `count, share, lo, hi` (Wilson 95%) |
| `one_weight.csv` | `bit, field, original_value, new_value, class, accuracy`: 16 rows |
| `run.json` | Command, commit and clean-tree flag, seeds, machine, library versions, data and model hashes, the three accuracies, run time |

The model file (`model_fp32.pt`) and the reference predictions are kept out of git. Their hashes are in `run.json`.
