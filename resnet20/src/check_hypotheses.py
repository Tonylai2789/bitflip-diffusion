"""Checks of last week's hypotheses against the exhaustive runs (hypotheses-check-2026-11-30.md).

Run from resnet20/ (output saved as logs/hypotheses_check.md):

    .venv\\Scripts\\python.exe src/check_hypotheses.py --gpu > logs/hypotheses_check.md

Needs logs/exhaustive_<ds>/faults.csv (kept on the PC, not in git) and the trained models. Prints markdown tables
and writes figures/hyp1..hyp3. Cells written "a / b" are Fashion-MNIST / CIFAR-10. --gpu adds the activation checks
(about 300 faulted forward passes per dataset); every fault rerun there must reproduce its logged class and accuracy.

Words: "damaging" = SDC whose accuracy fell by more than 10 images, or non-finite. For a conv weight, "up" means
sign(w) x sign(gamma of the batch norm after it) > 0, as in analyze_damage.py.
"""
import argparse
import contextlib
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_damage import BIN_HEADER, bin_counts, bn_of, conv_up, load_context, load_faults, table  # noqa: E402
from make_figures import DATASETS, GROUP_LABEL, INK, OUT, WEEK1, style  # noqa: E402
from resnet20_fault import ROOT, classify, evaluate, flip, prepare, require, restore  # noqa: E402

SEED = 20261130
UP_C, DOWN_C = "#2a78d6", "#eb6834"
FACTOR = {10: 2, 11: 4, 12: 16, 13: 256, 14: 65536}


def pc(k, n):
    if not n:
        return "–"
    v = 100 * k / n
    return "0" if v == 0 else f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"


def both(header, rows_f, rows_c, keys=1):
    """One table for both datasets: the first `keys` columns are labels, the other cells become 'F / C'."""
    require([r[:keys] for r in rows_f] == [r[:keys] for r in rows_c], f"rows differ between datasets: {header}")
    table(header, [rf[:keys] + [a if a == b and any(ch.isalpha() for ch in str(a)) else f"{a} / {b}"
                                 for a, b in zip(rf[keys:], rc[keys:])] for rf, rc in zip(rows_f, rows_c)])


def load(ds):
    path = ROOT / "logs" / f"exhaustive_{ds}" / "faults.csv"
    info, model, _, grp = load_context(path)
    d, gnames, tnames = load_faults(path)
    ref = round(info["fp16_cuda_accuracy"] * 10000)
    d["img"] = ref - np.rint(d["acc"].astype(np.float64) * 10000).astype(np.int64)  # images lost; < 0 = gained
    d["drop"] = d["img"] / 100.0
    d["sdc"], d["nf"] = d["cls"] == 1, d["cls"] == 2
    d["dmg"] = (d["sdc"] & (d["img"] > 10)) | d["nf"]
    stem = tnames.index("conv1.weight")
    fc = tnames.index("fc.weight")
    b14 = np.flatnonzero(d["bit"] == 14)
    up = np.zeros(len(d["cls"]), dtype=bool)
    up[b14] = conv_up(d, model, tnames, b14)
    side = 28 if info["dataset"] == "fashion_mnist" else 32
    return SimpleNamespace(ds=ds, d=d, gnames=gnames, tnames=tnames, info=info, model=model, n=len(d["cls"]),
                           stem=stem, fc=fc, b14=b14, up=up, side=side, path=path)


def tensor_label(name):
    if name == "conv1.weight":
        return "stem"
    if name == "fc.weight":
        return "final layer (fc)"
    return f"stage {name[5]}, block {int(name[7]) + 1}, conv {name[13]}"


# ---------------------------------------------------------------- checks on the logged faults

def totals(L):
    d = L.d
    return [["faults", f"{L.n:,}"], ["masked", f"{int((d['cls'] == 0).sum()):,}"], ["SDC", f"{int(d['sdc'].sum()):,}"],
            ["non-finite", f"{int(d['nf'].sum()):,}"], ["damaging", f"{int(d['dmg'].sum()):,}"]]


def net_change(L):
    s = L.d["img"][L.d["sdc"]]
    n = len(s)
    rows = [["accuracy rose", (s < 0).sum()], ["no net change", (s == 0).sum()],
            ["fell by 1–10 images", ((s > 0) & (s <= 10)).sum()], ["fell by more than 10 images", (s > 10).sum()],
            ["rose by exactly 1 image", (s == -1).sum()], ["fell by exactly 1 image", (s == 1).sum()]]
    vals, counts = np.unique(s, return_counts=True)
    top = vals[np.argsort(-counts)[:3]]
    return [[a, f"{int(k):,} ({pc(k, n)}%)"] for a, k in rows] + \
        [["three most common net changes (images)", ", ".join(f"{-int(v):+d}" for v in top)]]


def odd_cases(L):
    d = L.d
    print(f"**{DATASETS[L.ds]}**\n")
    print(f"- Non-finite faults outside bit 14: {int((d['nf'] & (d['bit'] != 14)).sum())}.")
    m = np.flatnonzero(d["dmg"] & (d["bit"] < 10))
    by = {}
    for r in m:
        by.setdefault((L.tnames[d["t"][r]], int(d["bit"][r])), []).append(int(d["img"][r]))
    print(f"- Damaging mantissa faults: {len(m)}. " + "; ".join(
        f"{tensor_label(t)} bit {b}: {len(v)} (lost {min(v)}–{max(v)} images)" for (t, b), v in sorted(by.items())) + ".")
    k = L.b14[d["cls"][L.b14] == 0]
    if len(k):
        w = np.abs(d["w"][k])
        ts = sorted({tensor_label(L.tnames[t]) for t in d["t"][k]})
        allw = np.abs(d["w"][L.b14[(d["t"][L.b14] != L.stem) & (d["t"][L.b14] != L.fc)]])
        print(f"- Masked bit-14 faults: {len(k)}, in {len(ts)} layers ({ts[0]} … {ts[-1]}). 'Up' {int(L.up[k].sum())}, "
              f"'down' {int((~L.up[k]).sum())}. Size of the weight before the flip: median {np.median(w):.2g}, largest {w.max():.2g} "
              f"(all conv weights: median {np.median(allw):.2g}). Size after: median {np.median(np.abs(d['w_new'][k])):.3g}.")
    print()


def direction(L):
    d = L.d
    rows, plot = [], {}
    for b in range(10, 15):
        m = d["bit"] == b
        fin = np.isfinite(d["w_new"])
        grew = m & fin & (np.abs(d["w_new"]) > np.abs(d["w"]))
        shrank = m & fin & (np.abs(d["w_new"]) < np.abs(d["w"]))
        rows.append([str(b), f"×{FACTOR[b]:,}", f"{int(grew.sum()):,}", pc(d["sdc"][grew].sum(), grew.sum()),
                     pc(d["dmg"][grew].sum(), grew.sum()), f"{int(shrank.sum()):,}",
                     pc(d["sdc"][shrank].sum(), shrank.sum()), pc(d["dmg"][shrank].sum(), shrank.sum()),
                     f"{int((m & ~fin).sum()):,}"])
        plot[b] = [100 * d[k][s].mean() if s.any() else np.nan for k in ("sdc", "dmg") for s in (grew, shrank)]
    return rows, plot


def magnitude(L):
    d = L.d
    rows = []
    for g, name in enumerate(L.gnames):
        k = L.b14[d["g"][L.b14] == g]
        w = np.abs(d["w"][k])
        nan = ~np.isfinite(d["w_new"][k])
        rows.append([GROUP_LABEL[name], f"{len(k):,}", f"{np.median(w):.3f}", str(int(((w >= 1) & (w < 2)).sum())),
                     str(int((w >= 2).sum())), str(int(nan.sum())), str(int((nan & d["nf"][k]).sum()))])
    return rows


def depth(L):
    d = L.d
    rows = []
    for t, name in enumerate(L.tnames):
        m = d["t"] == t
        low = m & (d["bit"] <= 2)
        side = 1 if name == "fc.weight" else L.side // {"1": 1, "2": 2, "3": 4}.get(name[5], 1)
        rows.append([tensor_label(name), "1 score" if side == 1 else f"{side} × {side}", pc(d["sdc"][m].sum(), m.sum()),
                     pc(d["sdc"][low].sum(), low.sum())])
    return rows


def low_bits(L):
    d = L.d
    low = d["bit"] <= 2
    tot = d["sdc"][low].sum()
    rows = []
    for g, name in enumerate(L.gnames):
        m = low & (d["g"] == g)
        k = d["sdc"][m].sum()
        rows.append([GROUP_LABEL[name], f"{int(k):,} of {int(m.sum()):,}", pc(k, m.sum()), pc(k, tot),
                     str(int(d["dmg"][m].sum()))])
    return rows


def masked_shares(L):
    d = L.d
    mk = d["cls"] == 0
    return {"bit": [mk[d["bit"] == b].mean() for b in range(16)],
            "group": [mk[d["g"] == g].mean() for g in range(len(L.gnames))],
            "layer": [mk[d["t"] == t].mean() for t in range(len(L.tnames))]}


def up_share_rule(L):
    """Per conv layer (stem excluded): does its damaging share equal its share of 'up' weights divided by 16?"""
    d = L.d
    rows, xs, ys = [], [], []
    for t, name in enumerate(L.tnames):
        if t in (L.stem, L.fc):
            continue
        k = L.b14[d["t"][L.b14] == t]
        m = d["t"] == t
        up, dn = k[L.up[k]], k[~L.up[k]]
        xs.append(len(up) / len(k) / 16)
        ys.append(d["dmg"][m].mean())
        rows.append([tensor_label(name), pc(len(up), len(k)), pc(len(up), 16 * len(k)), pc(d["dmg"][m].sum(), m.sum()),
                     pc(((d["drop"][up] > 50) | d["nf"][up]).sum(), len(up)), pc(d["dmg"][dn].sum(), len(dn))])
    return rows, float(np.corrcoef(xs, ys)[0, 1])


def sign_rule(L):
    d = L.d
    rows = []
    parts = [(GROUP_LABEL[name] + (" (stem excluded)" if name == "stage1" else ""),
              L.b14[(d["g"][L.b14] == g) & (d["t"][L.b14] != L.stem)])
             for g, name in enumerate(L.gnames) if name != "fc"]
    parts.append(("stem", L.b14[d["t"][L.b14] == L.stem]))
    for label, k in parts:
        for dname, r in (("up", k[L.up[k]]), ("down", k[~L.up[k]])):
            rows.append([label, dname, f"{len(r):,}", f"{int(((d['drop'][r] > 50) | d['nf'][r]).sum()):,}",
                         f"{int(d['dmg'][r].sum()):,}"] + [f"{v:,}" for v in bin_counts(d, r)])
    return rows


def non_finite(L):
    d = L.d
    tot = d["nf"].sum()
    rows = []
    for label, m in [(GROUP_LABEL[name], d["nf"] & (d["g"] == g)) for g, name in enumerate(L.gnames)] + \
                    [("stem alone", d["nf"] & (d["t"] == L.stem)), ("whole network", d["nf"])]:
        a = d["acc"][m]
        rows.append([label, f"{int(m.sum()):,}", pc(m.sum(), tot), pc((a <= 0.15).sum(), len(a)),
                     pc(((a > 0.15) & (a <= 0.80)).sum(), len(a)), pc((a > 0.80).sum(), len(a))])
    return rows


def sign_bit(L):
    d = L.d
    rows = []
    for label, m in [(GROUP_LABEL[name], (d["bit"] == 15) & (d["g"] == g)) for g, name in enumerate(L.gnames)] + \
                    [("whole network", d["bit"] == 15)]:
        rows.append([label, pc(d["sdc"][m].sum(), m.sum()), f"{int(d['dmg'][m].sum()):,}",
                     pc(d["dmg"][m].sum(), m.sum())])
    return rows


def week1():
    sizes = {"fc1.weight": 128 * 784, "fc2.weight": 10 * 128}
    c = {t: {"n": 0, "sdc": 0, "non_finite": 0} for t in sizes}
    with open(WEEK1.with_name("faults.csv"), newline="") as f:
        for r in csv.DictReader(f):
            c[r["tensor"]]["n"] += 1
            if r["class"] in c[r["tensor"]]:
                c[r["tensor"]][r["class"]] += 1
    tot = sum(sizes.values())
    rows = [[t, f"{sizes[t]:,}", pc(sizes[t], tot), f"{v['n']:,}", pc(v["sdc"], v["n"]), pc(v["non_finite"], v["n"])]
            for t, v in c.items()]
    n = sum(v["n"] for v in c.values())
    for label, w in (("as reported (matrices counted equally)", {t: c[t]["n"] / n for t in c}),
                     ("weighted by matrix size", {t: sizes[t] / tot for t in c})):
        rows.append([label, "", "", "", pc(sum(w[t] * c[t]["sdc"] / c[t]["n"] for t in c), 1),
                     pc(sum(w[t] * c[t]["non_finite"] / c[t]["n"] for t in c), 1)])
    return rows


# ---------------------------------------------------------------- figures from the logged faults

def fig_direction(plots):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
    x = np.arange(4)
    for col, (ds, plot) in enumerate(plots.items()):
        for row, (title, i) in enumerate((("SDC", 0), ("Damaging", 2))):
            ax = axes[row][col]
            grew = [plot[b][i] for b in range(10, 14)]
            shrank = [plot[b][i + 1] for b in range(10, 14)]
            for off, vals, color, label in ((-0.2, grew, UP_C, "the flip made the weight bigger"),
                                            (0.2, shrank, DOWN_C, "the flip made the weight smaller")):
                ax.bar(x + off, vals, width=0.38, color=color, label=label)
                for xi, v in zip(x + off, vals):
                    ax.text(xi, v, pc(v, 100), ha="center", va="bottom", fontsize=7.5, color=INK)
            ax.set_ylim(0, max(grew + shrank) * 1.18)
            ax.set_title(f"{DATASETS[ds]}: {title} (% of faults)", fontsize=9, loc="left")
            style(ax)
    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"bit {b}\n×{FACTOR[b]} or ÷{FACTOR[b]}" for b in range(10, 14)], fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, fontsize=8, loc="lower center")
    fig.suptitle("Figure H1. Exponent bits 10–13: growing a weight against shrinking it (scales differ)",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "hyp1_direction.png", dpi=150)
    plt.close(fig)


def fig_bit14(Ls):
    fig, axes = plt.subplots(4, 2, figsize=(10, 8.2), sharex=True)
    bins = np.linspace(0, 100, 51)
    for col, L in enumerate(Ls):
        d = L.d
        conv = L.b14[(d["t"][L.b14] != L.stem) & (d["t"][L.b14] != L.fc)]
        cats = (("conv layers, 'up'", conv[L.up[conv]], UP_C), ("conv layers, 'down'", conv[~L.up[conv]], DOWN_C),
                ("stem", L.b14[d["t"][L.b14] == L.stem], "#7a7a7a"),
                ("final layer", L.b14[d["t"][L.b14] == L.fc], "#7a7a7a"))
        for ax, (label, r, color) in zip(axes[:, col], cats):
            fin = r[~d["nf"][r]]
            ax.hist(100 * d["acc"][fin], bins=bins, color=color)
            ax.set_yscale("log")
            ax.set_title(f"{DATASETS[L.ds]}, {label}: {len(r):,} faults, {int(d['nf'][r].sum()):,} non-finite (not drawn)",
                         fontsize=8.5, loc="left")
            ax.axvline(100 * L.info["fp16_cuda_accuracy"], color=INK, lw=0.8, ls=":")
            style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("test accuracy with the fault in place (%); dotted line = no fault")
    for ax in axes[:, 0]:
        ax.set_ylabel("faults (log scale)")
    fig.suptitle("Figure H2. Accuracy after every bit-14 fault", fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "hyp2_bit14_accuracy.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- GPU checks

def pick(L, rng):
    """20 'up' and 20 'down' bit-14 faults with a finite new weight from the stem and from each conv group."""
    d = L.d
    ok = L.b14[np.isfinite(d["w_new"][L.b14])]
    parts = [("stem", ok[d["t"][ok] == L.stem])] + \
            [(GROUP_LABEL[name] + (", stem excluded" if name == "stage1" else ""),
              ok[(d["g"][ok] == g) & (d["t"][ok] != L.stem)]) for g, name in enumerate(L.gnames) if name != "fc"]
    chosen = []
    for label, k in parts:
        for dname, r in (("up", k[L.up[k]]), ("down", k[~L.up[k]])):
            chosen += [(label, dname, int(i)) for i in np.sort(rng.choice(r, size=min(20, len(r)), replace=False))]
    return chosen


@torch.no_grad()
def gpu_checks(L, rng):
    d = L.d
    with contextlib.redirect_stdout(sys.stderr):
        m16, x16, y, ref_preds, info = prepare(ROOT / L.info["model_path"])
    require(info["reference_logits_sha256"] == L.info["reference_logits_sha256"], "reference logits differ from the run")
    n_img = len(y)

    def run_fault(r, hooks=()):
        """Evaluate with the logged fault r in place; the result must equal the logged row."""
        name, e = L.tnames[d["t"][r]], int(d["e"][r])
        handles = [mod.register_forward_hook(fn) for mod, fn in hooks]
        pattern = flip(m16, name, e, int(d["bit"][r]))
        try:
            cls, correct = classify(evaluate(m16, x16), ref_preds, y)
        finally:
            restore(m16, name, e, pattern)
            for h in handles:
                h.remove()
        require(("masked", "sdc", "non_finite").index(cls) == d["cls"][r]
                and correct == round(float(d["acc"][r]) * n_img), f"rerun of row {r} differs from the log")
        return correct

    def channel_of(r):
        name = L.tnames[d["t"][r]]
        s = m16.get_parameter(name).shape
        return name, int(d["e"][r]) // (s[1] * s[2] * s[3])

    # clean per-channel range after every batch norm, and the sign of the stem's input
    clean = {}
    handles = [mod.register_forward_hook(
        lambda mod, inp, out, key=key: clean.__setitem__(key, (out.float().amax(dim=(0, 2, 3)).cpu(),
                                                               out.float().amin(dim=(0, 2, 3)).cpu())))
        for key, mod in m16.named_modules() if isinstance(mod, torch.nn.BatchNorm2d)]
    evaluate(m16, x16)
    for h in handles:
        h.remove()
    print(f"**{DATASETS[L.ds]}.** Share of the stem's input values (normalized pixels) that are negative: "
          f"{100 * float((x16 < 0).float().mean()):.1f}%. Every other conv reads ReLU outputs, which are never negative.\n")

    # checks 1 and 2: what the batch norm after the faulted conv puts out in the faulted channel
    rows, points = [], []
    by = {}
    for label, dname, r in pick(L, rng):
        name, ch = channel_of(r)
        bn_key = bn_of(name).rsplit(".", 1)[0]
        got = {}

        def hook(mod, inp, out, ch=ch, got=got):
            v = out[:, ch].float()
            got["hi"], got["lo"] = float(v.amax()), float(v.amin())
            got["img_hi"] = v.amax(dim=(1, 2)).cpu()
            got["img_lo"] = v.amin(dim=(1, 2)).cpu()

        correct = run_fault(r, [(m16.get_submodule(bn_key), hook)])
        cmax, cmin = float(clean[bn_key][0][ch]), float(clean[bn_key][1][ch])
        big = 100 * max(abs(cmax), abs(cmin), 1.0)
        by.setdefault((label, dname), []).append(
            (got["hi"], got["lo"], float((got["img_hi"] > big).float().mean()),
             float((got["img_lo"] < -big).float().mean()), correct / n_img, cmax, r, name, ch))
        points.append((label, dname, got["hi"]))
    for (label, dname), v in by.items():
        a = np.array([t[:6] for t in v], dtype=np.float64)
        rows.append([label, dname, len(v), f"{np.median(a[:, 5]):.1f}", f"{np.nanmedian(a[:, 0]):,.0f}",
                     f"{np.nanmedian(a[:, 1]):,.0f}", f"{int((a[:, 2] > 0).sum())} of {len(v)}",
                     f"{100 * np.median(a[:, 2]):.1f}", f"{100 * np.median(a[:, 3]):.1f}",
                     f"{100 * np.median(a[:, 4]):.2f}"])
    print("Checks 1 and 2. Output of the batch norm after the faulted conv, in the faulted channel, over all 10,000 "
          "test images. 'Huge' = more than 100 times the largest value that channel has without a fault.\n")
    table(["where", "rule says", "faults", "clean maximum (median)", "highest value (median)", "lowest value (median)",
           "faults with a huge positive value", "images with a huge positive value, % (median)",
           "images with a huge negative value, % (median)", "accuracy, % (median)"], rows)

    # check 3: a 'down' fault against switching the whole channel off (first conv of a block only)
    rows = []
    for (label, dname), v in by.items():
        if dname != "down" or label == "stem":
            continue
        diffs, n = [], 0
        for t in v:
            r, name, ch = t[6], t[7], t[8]
            if ".conv1." not in name:
                continue
            bn = m16.get_submodule(bn_of(name).rsplit(".", 1)[0])
            w0, b0 = bn.weight.data[ch].clone(), bn.bias.data[ch].clone()
            bn.weight.data[ch], bn.bias.data[ch] = 0, 0
            try:
                off = int((evaluate(m16, x16).argmax(dim=1) == y).sum())
            finally:
                bn.weight.data[ch], bn.bias.data[ch] = w0, b0
            n += 1
            diffs.append((round(float(d["acc"][r]) * n_img), off))
        if n:
            a = np.array(diffs)
            ref = round(L.info["fp16_cuda_accuracy"] * n_img)
            rows.append([label, n, f"{np.median(ref - a[:, 0]):.0f}", f"{np.median(ref - a[:, 1]):.0f}",
                         f"{int((np.abs(a[:, 0] - a[:, 1]) <= 10).sum())} of {n}",
                         f"{np.abs(a[:, 0] - a[:, 1]).max()}"])
    print("Check 3. 'Down' faults in the first conv of a block: images lost with the fault, against images lost when "
          "that output channel is switched off completely (batch-norm scale and shift set to 0).\n")
    table(["where", "faults", "images lost with the fault (median)", "images lost with the channel off (median)",
           "within 10 images of each other", "largest difference (images)"], rows)
    require(torch.equal(evaluate(m16, x16).argmax(dim=1), ref_preds), "model not restored after check 3")

    # check 4: where a non-finite value first appears for conv faults that end non-finite
    conv_nf = L.b14[d["nf"][L.b14] & (d["t"][L.b14] != L.fc) & np.isfinite(d["w_new"][L.b14])]
    order = [key for key, mod in m16.named_modules()
             if isinstance(mod, (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.Linear))]
    counts = {}
    for r in np.sort(rng.choice(conv_nf, size=min(20, len(conv_nf)), replace=False)):
        first = []
        hooks = [(m16.get_submodule(key), lambda mod, inp, out, key=key: first.append(key)
                  if not first and not torch.isfinite(out).all() else None) for key in order]
        run_fault(int(r), hooks)
        name = L.tnames[d["t"][r]].rsplit(".", 1)[0]
        steps = order.index(first[0]) - order.index(name)
        where = ("the faulted conv's own output" if steps == 0 else "the batch norm right after it" if steps == 1
                 else "the final layer" if first[0] == "fc" else "a later conv or batch norm")
        counts[where] = counts.get(where, 0) + 1
    print(f"Check 4. Conv bit-14 faults that end non-finite ({len(conv_nf):,} in total; 20 drawn at random): the "
          "first layer whose output holds inf or NaN.\n")
    table(["first non-finite value appears at", "faults"], [[k, v] for k, v in sorted(counts.items(), key=lambda kv: -kv[1])])
    return points


def fig_gpu(all_points):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (ds, points) in zip(axes, all_points.items()):
        labels = list(dict.fromkeys(p[0] for p in points))
        rng = np.random.default_rng(0)
        for dname, color, marker, off in (("up", UP_C, "^", -0.18), ("down", DOWN_C, "v", 0.18)):
            xs = [labels.index(p[0]) + off + rng.uniform(-0.07, 0.07) for p in points if p[1] == dname]
            ys = [min(max(p[2], 1e-2), 1e9) if np.isfinite(p[2]) else 1e9 for p in points if p[1] == dname]
            ax.scatter(xs, ys, s=16, color=color, marker=marker, label=f"rule says '{dname}'")
        ax.set_yscale("log")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([s.replace(", stem excluded", "\n(stem excluded)") for s in labels], fontsize=8)
        ax.set_title(DATASETS[ds], fontsize=9, loc="left")
        style(ax)
    axes[0].set_ylabel("highest value after the batch norm,\nfaulted channel (log scale; inf drawn at the top)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, fontsize=8, loc="lower center")
    fig.suptitle("Figure H3. Does a bit-14 fault put a huge positive value into the network? (20 faults per marker group)",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "hyp3_activation_check.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gpu", action="store_true", help="also run the activation checks (needs CUDA)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    F, C = (load(ds) for ds in DATASETS)
    Ls = (F, C)

    print("# Hypothesis checks on the exhaustive runs\n")
    print("Printed by `src/check_hypotheses.py`. Cells written `a / b` are Fashion-MNIST / CIFAR-10.\n")
    print("## 0. Totals (must match the results note)\n")
    both(["", "count"], totals(F), totals(C))

    print("## 1. Net accuracy change of the SDC faults\n")
    both(["SDC faults whose accuracy…", "count (share of SDC)"], net_change(F), net_change(C))

    print("## 2. Rare cases the sample did not contain\n")
    for L in Ls:
        odd_cases(L)

    print("## 3. Exponent bits: the flip made the weight bigger or smaller\n")
    (rf, pf), (rc, pcc) = direction(F), direction(C)
    both(["bit", "factor", "bigger: faults", "bigger: SDC %", "bigger: damaging %", "smaller: faults",
          "smaller: SDC %", "smaller: damaging %", "new weight is inf or NaN"], rf, rc, keys=2)
    fig_direction({"fmnist": pf, "cifar10": pcc})

    print("## 4. Weight sizes, and what bit 14 does to weights of 1 or more\n")
    both(["group", "weights", "median size of a weight", "size 1 or more, below 2", "size 2 or more",
          "bit 14 gives inf or NaN", "… of which logged non-finite"], magnitude(F), magnitude(C))

    print("## 5. SDC by layer, with the grid each layer works on\n")
    both(["layer", "output grid", "SDC %, all bits", "SDC %, bits 0–2"], depth(F), depth(C))

    print("## 6. Bits 0–2 by group\n")
    both(["group", "SDC faults", "SDC %", "share of the network's low-bit SDC, %", "damaging"], low_bits(F), low_bits(C))

    print("## 7. Is CIFAR-10 masked less often than Fashion-MNIST everywhere?\n")
    mf, mc = masked_shares(F), masked_shares(C)
    for key, names in (("bit", [f"bit {b}" for b in range(16)]), ("group", [GROUP_LABEL[g] for g in F.gnames]),
                       ("layer", [tensor_label(t) for t in F.tnames])):
        exc = [f"{n} ({100 * a:.2f}% against {100 * b:.2f}%)" for n, a, b in zip(names, mf[key], mc[key]) if b >= a]
        print(f"- By {key}: CIFAR-10 has the lower masked share in {len(names) - len(exc)} of {len(names)}."
              + (f" Exceptions (Fashion-MNIST against CIFAR-10): {'; '.join(exc)}." if exc else ""))
    print()

    print("## 8. Per layer: share of 'up' weights against the damaging share\n")
    (rf, cf), (rc, cc) = up_share_rule(F), up_share_rule(C)
    both(["layer", "'up' weights %", "'up' share ÷ 16, %", "damaging %, all bits", "'up' bit-14 faults that collapse, %",
          "'down' bit-14 faults that are damaging, %"], rf, rc)
    print(f"Correlation over the 18 layers between 'up' share ÷ 16 and the damaging share: {cf:+.2f} / {cc:+.2f}.\n")

    print("## 9. The sign rule on every conv bit-14 fault\n")
    print("'Collapse' = accuracy fell by more than 50 pp, or non-finite.\n")
    both(["where", "rule says", "faults", "collapse", "damaging"] + BIN_HEADER, sign_rule(F), sign_rule(C), keys=2)
    fig_bit14(Ls)

    print("## 10. Where the non-finite faults are, and the accuracy they leave\n")
    both(["where", "non-finite faults", "share of all non-finite, %", "accuracy ≤ 15%, %", "15–80%, %", "> 80%, %"],
         non_finite(F), non_finite(C))

    print("## 11. The sign bit (bit 15)\n")
    both(["where", "SDC %", "damaging faults", "damaging %"], sign_bit(F), sign_bit(C))

    print("## 12. Week 1's MLP sample (MNIST), by weight matrix\n")
    table(["", "weights", "share of the network, %", "faults", "SDC %", "non-finite %"], week1())

    if args.gpu:
        require(torch.cuda.is_available(), "--gpu needs CUDA")
        print("## 13. Activation checks (GPU)\n")
        print(f"Faults drawn with seed {SEED} from the logged bit-14 faults whose new weight is finite. Every fault "
              "rerun here gave the same class and accuracy as its logged row.\n")
        rng = np.random.default_rng(SEED)
        fig_gpu({L.ds: gpu_checks(L, rng) for L in Ls})


if __name__ == "__main__":
    main()
