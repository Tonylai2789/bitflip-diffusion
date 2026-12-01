"""Figures and numbers for the exhaustive-run write-up (results-exhaustive-2026-11-29.md).

Run from resnet20/:  .venv\\Scripts\\python.exe src/make_figures_exhaustive.py
Needs faults.csv in logs/exhaustive_<ds> (kept on the PC, not in git) and in logs/<ds>_campaign_a, and Week 1's
../mnist/logs/campaign_a/faults.csv. Writes figures/exh1..exh6 (PNG) and figures/exhaustive_numbers.json (the numbers
behind the figures and the write-up's comparison tables). Loading the two full files takes a few minutes.

"Equal-group" = the four groups count equally, as in the sampled campaign (150 weights per group).
"Network-wide" = every weight counts once.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_damage import load_faults  # noqa: E402
from make_figures import DATASETS, DS_COLOR, GROUP_LABEL, INK, OUT, WEEK1, field_bands, style  # noqa: E402
from resnet20_fault import ROOT, wilson  # noqa: E402

CATS = [("masked", "masked", "#d6d4ce"), ("small", "SDC, accuracy fell ≤ 0.1 pp", "#9cc3ef"),
        ("large", "SDC, accuracy fell > 0.1 pp", "#1f5fb0"), ("nonfin", "non-finite (inf or NaN)", "#eb6834")]
MEASURES = (("sdc", "SDC"), ("damaging", "Damaging"), ("nonfin", "Non-finite"))
SAMPLE_BAR, EQ_C, NET_C = "#b4b2ab", "#1baf7a", "#2a78d6"
WEEK1_SIZES = {"fc1.weight": 128 * 784, "fc2.weight": 10 * 128}


def load(run):
    d, gn, tn = load_faults(ROOT / "logs" / run / "faults.csv")
    ref = json.loads((ROOT / "logs" / run / "run.json").read_text())["fp16_cuda_accuracy"]
    drop = np.rint(ref * 10000).astype(int) - np.rint(d["acc"].astype(np.float64) * 10000).astype(int)
    c = d["cls"]
    large = (c == 1) & (drop > 10)
    f = {"masked": c == 0, "small": (c == 1) & ~large, "large": large, "nonfin": c == 2,
         "sdc": c == 1, "damaging": large | (c == 2)}
    return d, gn, tn, f


def collect(ds):
    E, gn, tn, ef = load(f"exhaustive_{ds}")
    S, gs, ts, sf = load(f"{ds}_campaign_a")
    assert gn == gs, (gn, gs)
    n = len(E["g"])
    eg = [E["g"] == i for i in range(4)]
    sg = [S["g"] == i for i in range(4)]
    weight = [m.sum() / n for m in eg]
    o = {"n": n, "sample_n": len(S["g"]), "groups": list(gn),
         "total_full": {m: int(ef[m].sum()) for m in ef},
         "total_sample": {m: int(sf[m].sum()) for m in sf},
         "total_full_eq": {m: float(np.mean([ef[m][g].mean() for g in eg])) for m in ef},
         "total_sample_weighted": {m: float(sum(w * sf[m][g].mean() for w, g in zip(weight, sg))) for m in sf},
         "bit_n_full": int((E["bit"] == 0).sum()),
         "bit_full": [[int(ef[c][E["bit"] == b].sum()) for c, _, _ in CATS] for b in range(16)],
         "bit_sample": [[int(sf[c][S["bit"] == b].sum()) for c, _, _ in CATS] for b in range(16)],
         "bit_cmp": [], "group": [], "tensors": []}
    for b in range(16):
        row = {}
        for m in ("sdc", "damaging"):
            k = int(sf[m][S["bit"] == b].sum())
            lo, hi = wilson(k, 600)
            row[m] = {"s": k / 600, "lo": lo, "hi": hi, "net": float(ef[m][E["bit"] == b].mean()),
                      "eq": float(np.mean([ef[m][g & (E["bit"] == b)].mean() for g in eg]))}
        o["bit_cmp"].append(row)
    for i, name in enumerate(gn):
        r = {"name": name, "faults": int(eg[i].sum())}
        for m, _ in MEASURES:
            k = int(sf[m][sg[i]].sum())
            lo, hi = wilson(k, 2400)
            r[m] = {"full": int(ef[m][eg[i]].sum()), "s_k": k, "lo": lo, "hi": hi}
        o["group"].append(r)
    for t, name in enumerate(tn):
        em = E["t"] == t
        o["tensors"].append({"name": name, "group": gn[int(E["g"][em][0])], "faults": int(em.sum()),
                             "sampled_weights": int(len(np.unique(S["e"][S["t"] == ts.index(name)]))),
                             **{m: int(ef[m][em].sum()) for m, _ in MEASURES}})
    return o


def week1():
    """Week 1's MLP sample: 150 weights from each of two weight matrices that differ 78-fold in size."""
    path = WEEK1.with_name("faults.csv")
    sdc = {t: np.zeros(16) for t in WEEK1_SIZES}
    n = {t: np.zeros(16) for t in WEEK1_SIZES}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n[r["tensor"]][int(r["bit"])] += 1
            sdc[r["tensor"]][int(r["bit"])] += r["class"] == "sdc"
    total = sum(WEEK1_SIZES.values())
    w = {t: s / total for t, s in WEEK1_SIZES.items()}
    share = {t: sdc[t] / n[t] for t in WEEK1_SIZES}
    return {"sizes": WEEK1_SIZES, "weights_per_matrix": int(n["fc1.weight"][0]),
            "sdc_by_tensor": {t: float(sdc[t].sum() / n[t].sum()) for t in WEEK1_SIZES},
            "sdc_equal": float(sum(sdc[t].sum() for t in sdc) / sum(n[t].sum() for t in n)),
            "sdc_weighted": float(sum(w[t] * sdc[t].sum() / n[t].sum() for t in sdc)),
            "bit_sdc_equal": [float(np.mean([share[t][b] for t in share])) for b in range(16)],
            "bit_sdc_weighted": [float(sum(w[t] * share[t][b] for t in share)) for b in range(16)]}


def fmt(v):
    return f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"


def layer_label(name):
    if name == "conv1.weight":
        return "stem"
    if name == "fc.weight":
        return "final layer (fc)"
    stage, block, conv = name[5], int(name[7]) + 1, name[13]
    return f"stage {stage} · {block}.{conv}"


def fig1_totals(N):
    series = (("Nov 18 sample, as reported", SAMPLE_BAR), ("full run, groups counted equally", EQ_C),
              ("full run, every weight", NET_C))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
    for ax, (m, title) in zip(axes, MEASURES):
        top = 0
        for k, (label, color) in enumerate(series):
            vals = [100 * (o["total_sample"][m] / o["sample_n"], o["total_full_eq"][m], o["total_full"][m] / o["n"])[k]
                    for o in N.values()]
            x = np.arange(len(N)) + (k - 1) * 0.28
            ax.bar(x, vals, width=0.26, color=color, label=label)
            for xi, v in zip(x, vals):
                ax.text(xi, v, fmt(v), ha="center", va="bottom", fontsize=7.5, color=INK)
            top = max(top, *vals)
        ax.set_xticks(range(len(N)))
        ax.set_xticklabels([DATASETS[ds] for ds in N])
        ax.set_ylim(0, top * 1.15)
        ax.set_title(f"{title} (% of faults)", fontsize=9, loc="left")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, fontsize=8, loc="lower center")
    fig.suptitle("Figure E1. Totals: the sample as reported, and the full run counted two ways (scales differ)",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "exh1_totals.png", dpi=150)
    plt.close(fig)


def fig2_outcomes(N):
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for ax, (ds, o) in zip(axes, N.items()):
        share = 100 * np.array(o["bit_full"]) / o["bit_n_full"]
        bottom = np.zeros(16)
        for k, (_, label, color) in enumerate(CATS):
            ax.bar(range(16), share[:, k], bottom=bottom, color=color, width=0.8, label=label)
            bottom += share[:, k]
        ax.set_ylim(0, 100)
        ax.set_ylabel(f"share of faults (%)\n{o['bit_n_full']:,} per bit")
        ax.set_title(DATASETS[ds], fontsize=10, loc="left")
        field_bands(ax, 101)
        style(ax)
    axes[1].set_xticks(range(16))
    axes[1].set_xlabel("flipped bit position (FP16): 0 = lowest mantissa bit, 15 = sign")
    axes[0].legend(frameon=False, ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.02))
    fig.suptitle("Figure E2. What each flipped bit did, every weight in the network (each bar adds up to 100%)",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(OUT / "exh2_outcomes_by_bit.png", dpi=150)
    plt.close(fig)


def fig3_sdc_by_bit(N):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    x = np.arange(16)
    for ax, (ds, o) in zip(axes, N.items()):
        v = {k: 100 * np.array([r["sdc"][k] for r in o["bit_cmp"]]) for k in ("s", "lo", "hi", "eq", "net")}
        ax.plot(x, v["net"], color=NET_C, lw=2, marker="o", ms=4, label="full run, every weight")
        ax.errorbar(x - 0.16, v["s"], yerr=[v["s"] - v["lo"], v["hi"] - v["s"]], color=INK, ls="none", marker="o",
                    ms=5, mfc="white", capsize=2, lw=1.2, label="Nov 18 sample, 95% interval (groups counted equally)")
        ax.plot(x + 0.16, v["eq"], color=EQ_C, ls="none", marker="D", ms=5, label="full run, groups counted equally")
        ax.set_xticks(x)
        ax.set_xlim(-0.5, 15.5)
        ax.set_ylim(0, 100)
        ax.set_xlabel("flipped bit position (FP16)")
        ax.set_title(DATASETS[ds], fontsize=9, loc="left")
        field_bands(ax, 101)
        style(ax)
    axes[0].set_ylabel("SDC share of faults (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Figure E3. SDC by bit: was the sample right?", fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "exh3_sdc_by_bit_sample_vs_full.png", dpi=150)
    plt.close(fig)


def fig4_layers(N):
    first = next(iter(N.values()))
    names = [t["name"] for t in first["tensors"]]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(11, 7), sharey=True)
    for ax, (m, title) in zip(axes, MEASURES):
        for k, (ds, o) in enumerate(N.items()):
            vals = [100 * t[m] / t["faults"] for t in o["tensors"]]
            ax.barh(y + (k - 0.5) * 0.38, vals, height=0.36, color=DS_COLOR[ds], label=DATASETS[ds])
        for i, t in enumerate(first["tensors"][1:], start=1):
            if t["group"] != first["tensors"][i - 1]["group"]:
                ax.axhline(i - 0.5, color=INK, lw=0.6, ls=":")
        ax.axhline(0.5, color=INK, lw=0.6, ls=":")
        ax.set_title(f"{title} (% of the layer's faults)", fontsize=9, loc="left")
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([layer_label(n) for n in names], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Figure E4. Every weight layer, input (top) to output (bottom). Scales differ between panels.",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "exh4_by_layer.png", dpi=150)
    plt.close(fig)


def fig5_groups(N):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    x = np.arange(4)
    for row, (ds, o) in zip(axes, N.items()):
        for ax, (m, title) in zip(row, MEASURES):
            s = 100 * np.array([g[m]["s_k"] / 2400 for g in o["group"]])
            lo = 100 * np.array([g[m]["lo"] for g in o["group"]])
            hi = 100 * np.array([g[m]["hi"] for g in o["group"]])
            ex = 100 * np.array([g[m]["full"] / g["faults"] for g in o["group"]])
            ax.errorbar(x - 0.12, s, yerr=[s - lo, hi - s], color=INK, ls="none", marker="o", ms=5, mfc="white",
                        capsize=3, lw=1.2, label="Nov 18 sample, 95% interval")
            ax.plot(x + 0.12, ex, color=NET_C, ls="none", marker="D", ms=6, label="full run (exact)")
            ax.set_xlim(-0.5, 3.5)
            ax.set_ylim(0, max(hi.max(), ex.max()) * 1.2)
            ax.set_title(f"{DATASETS[ds]}: {title} (%)", fontsize=9, loc="left")
            style(ax)
    for ax in axes[1]:
        ax.set_xticks(x)
        ax.set_xticklabels([GROUP_LABEL[g] for g in next(iter(N.values()))["groups"]], fontsize=8)
    axes[0][0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Figure E5. By layer group: the sample's estimate against the exact share (scales differ)",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "exh5_groups_sample_vs_full.png", dpi=150)
    plt.close(fig)


def fig6_week1(N, w1):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(16)
    for ds, o in N.items():
        ax.plot(x, [100 * r["sdc"]["net"] for r in o["bit_cmp"]], color=DS_COLOR[ds], lw=1.8, marker="o", ms=4,
                label=f"ResNet-20, {DATASETS[ds]}: full run, every weight")
    ax.plot(x, 100 * np.array(w1["bit_sdc_weighted"]), color="#7a7a7a", lw=1.8, marker="s", ms=4,
            label="Week 1 MLP, MNIST: sample, weighted by layer size")
    ax.plot(x, 100 * np.array(w1["bit_sdc_equal"]), color="#7a7a7a", lw=1.2, ls=":", marker="s", ms=3, mfc="white",
            label="Week 1 MLP, MNIST: sample, as reported (two matrices counted equally)")
    field_bands(ax, 101)
    ax.set_xticks(x)
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("flipped bit position (FP16)")
    ax.set_ylabel("SDC share of faults (%)")
    ax.set_title("Figure E6. SDC by bit against Week 1, every weight counted once", fontsize=10, loc="left", pad=16)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "exh6_sdc_by_bit_vs_week1.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    N = {ds: collect(ds) for ds in DATASETS}
    w1 = week1()
    fig1_totals(N)
    fig2_outcomes(N)
    fig3_sdc_by_bit(N)
    fig4_layers(N)
    fig5_groups(N)
    fig6_week1(N, w1)
    (OUT / "exhaustive_numbers.json").write_text(json.dumps({**N, "week1": w1}, indent=1))
    print(f"wrote 6 figures and exhaustive_numbers.json in {OUT}")


if __name__ == "__main__":
    main()
