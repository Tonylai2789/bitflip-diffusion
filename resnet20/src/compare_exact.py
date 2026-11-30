"""Exact shares from the exhaustive runs against the sampled campaigns (results-exhaustive-2026-11-29.md).

Run from resnet20/ with .venv/Scripts/python.exe src/compare_exact.py. Prints text (saved in
logs/exhaustive_vs_sampled.txt). Needs faults.csv in logs/exhaustive_<ds> and logs/<ds>_campaign_a. Sampled per-bit
shares weight the 4 groups equally, so they are checked against the exact equal-group average, not the network share.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_damage import load_faults  # noqa: E402
from resnet20_fault import wilson  # noqa: E402

MEAS = ("masked", "sdc", "non_finite", "damaging", "large_sdc")


def load(run):
    d, gn, tn = load_faults(ROOT / "logs" / run / "faults.csv")
    ref = json.loads((ROOT / "logs" / run / "run.json").read_text())["fp16_cuda_accuracy"]
    drop = np.rint(ref * 10000).astype(int) - np.rint(d["acc"].astype(np.float64) * 10000).astype(int)
    c = d["cls"]
    large = (c == 1) & (drop > 10)
    f = {"masked": c == 0, "sdc": c == 1, "non_finite": c == 2, "large_sdc": large, "damaging": large | (c == 2)}
    return d, gn, tn, f, drop


for ds in ("fmnist", "cifar10"):
    E, gn, tn, ef, drop = load(f"exhaustive_{ds}")
    S, gs, ts, sf, _ = load(f"{ds}_campaign_a")
    assert gn == gs, (gn, gs)
    n = len(E["g"])
    key = (E["t"].astype(np.int64) << 40) | (E["e"].astype(np.int64) << 8) | E["bit"]
    print(f"\n===== {ds}: {n} rows, unique faults {len(np.unique(key))}")
    assert len(np.unique(key)) == n
    print("network-wide exact:")
    for m in MEAS:
        print(f"  {m:10s} {ef[m].sum():>9d} {100*ef[m].mean():.3f}%")
    print("  damaging by bit:", {b: int(ef['damaging'][E['bit'] == b].sum()) for b in range(16)})
    print("  non-finite by bit:", {b: int(ef['non_finite'][E['bit'] == b].sum()) for b in range(16) if ef['non_finite'][E['bit'] == b].any()})
    mant = ef["damaging"] & (E["bit"] < 10)
    if mant.any():
        print("  mantissa damaging by tensor/bit (first 40):")
        from collections import Counter
        for (t, b), k in Counter(zip(E["t"][mant].tolist(), E["bit"][mant].tolist())).most_common(40):
            print("    ", tn[t], "bit", b, k)
        print("  max mantissa drop (images):", drop[mant].max())

    W = np.array([(E["g"] == i).sum() / n for i in range(4)])
    print("size-weighted sampled vs exact (network-wide):")
    for m in MEAS:
        est = sum(W[i] * sf[m][S["g"] == i].mean() for i in range(4))
        print(f"  {m:10s} sampled, size-weighted {100*est:.3f}%  exact {100*ef[m].mean():.3f}%   (equal-group sampled {100*sf[m].mean():.3f}%, exact equal-group {100*np.mean([ef[m][E['g']==i].mean() for i in range(4)]):.3f}%)")

    print("per group: exact | sampled Wilson [lo, hi] (n=2400) | contained")
    for m in ("sdc", "non_finite", "damaging"):
        for i, g in enumerate(gn):
            ex = ef[m][E["g"] == i].mean()
            k = int(sf[m][S["g"] == i].sum())
            lo, hi = wilson(k, 2400)
            print(f"  {m:10s} {g:7s} {100*ex:7.3f} (n={int(ef[m][E['g']==i].sum())}) | {100*k/2400:6.2f} [{100*lo:.2f}, {100*hi:.2f}] | {lo <= ex <= hi}")

    print("per bit, equal-group average: exact vs sampled Wilson (n=600)")
    tot = {}
    for m in ("masked", "sdc", "non_finite", "damaging"):
        hit = []
        for b in range(16):
            cells = [ef[m][(E["g"] == i) & (E["bit"] == b)].mean() for i in range(4)]
            ex = float(np.mean(cells))
            net = ef[m][E["bit"] == b].mean()
            k = int(sf[m][S["bit"] == b].sum())
            lo, hi = wilson(k, 600)
            ok = lo - 1e-12 <= ex <= hi + 1e-12
            hit.append(ok)
            if m in ("sdc", "damaging", "non_finite"):
                print(f"  {m:10s} bit {b:2d}: network-wide {100*net:7.3f} | equal-group exact {100*ex:7.3f} | sampled {100*k/600:6.2f} [{100*lo:.2f}, {100*hi:.2f}] | {ok}")
        tot[m] = sum(hit)
    print("contained of 16 bits:", tot)

    print("group x bit cells (Wilson, n=150 distinct weights):")
    for m in ("masked", "sdc", "non_finite", "damaging"):
        hits, nondeg, hits_nd = 0, 0, 0
        for i in range(4):
            for b in range(16):
                ex = ef[m][(E["g"] == i) & (E["bit"] == b)].mean()
                k = int(sf[m][(S["g"] == i) & (S["bit"] == b)].sum())
                lo, hi = wilson(k, 150)
                ok = lo - 1e-12 <= ex <= hi + 1e-12
                hits += ok
                if 0 < ex < 1:
                    nondeg += 1
                    hits_nd += ok
        print(f"  {m:10s} {hits}/64 contained; excluding exact 0/1 cells {hits_nd}/{nondeg}")
