"""
Compare the main runs (full official validation set) with the small-validation runs
(validation set reduced by the same fraction as the training set). CPU only.

    python compare_val.py

Outputs
    tables/smallval_runs.csv         one row per matched run
    tables/smallval_comparison.csv   mean ± std per dataset / condition / fraction
    figures/smallval_comparison.(png|pdf)
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibration import bin_stats, fit_temperature, softmax


def load(dirname):
    rows = {}
    for jf in glob.glob(os.path.join(dirname, "*.json")):
        r = json.load(open(jf))
        npz = jf[:-5] + ".npz"
        if not os.path.exists(npz):
            continue
        d = np.load(npz)
        t = fit_temperature(d["val_logits"], d["val_labels"])  # T fitted on that run's own val set
        r["T"] = t
        r["ece_ts"] = bin_stats(softmax(d["test_logits"] / t), d["test_labels"])[2]
        r["n_val_used"] = int(len(d["val_labels"]))
        rows[r["name"]] = r
    return rows


def fmt(g, col):
    return [f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}" for m, s in zip(g[(col, "mean")], g[(col, "std")])]


def main():
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    full, small = load("results"), load("results_smallval")
    pairs = []
    for name, s in small.items():
        if name not in full:
            continue
        f = full[name]
        pairs.append(dict(
            dataset=s["dataset"],
            dim="3D" if s["dataset"].endswith("3d") else "2D",
            condition=f"{s['model']} | {s['init']}" + (" + aug" if s["aug"] else ""),
            fraction=s["fraction"], seed=s["seed"],
            n_train=s["n_train"], n_val_full=f["n_val_used"], n_val_small=s["n_val_used"],
            auc_full=f["test_auc"], auc_small=s["test_auc"], d_auc=s["test_auc"] - f["test_auc"],
            acc_full=f["test_acc"], acc_small=s["test_acc"], d_acc=s["test_acc"] - f["test_acc"],
            ece_raw_full=f["test_ece"], ece_raw_small=s["test_ece"],
            ece_ts_full=f["ece_ts"], ece_ts_small=s["ece_ts"],
            T_full=f["T"], T_small=s["T"],
        ))
    if not pairs:
        raise SystemExit("No matching runs found. Run sweep_smallval.py first.")
    df = pd.DataFrame(pairs).sort_values(["dataset", "condition", "fraction", "seed"])
    df.to_csv("tables/smallval_runs.csv", index=False)

    cols = ["n_val_small", "auc_full", "auc_small", "d_auc", "ece_raw_small", "ece_ts_full", "ece_ts_small", "T_small"]
    g = df.groupby(["dataset", "condition", "fraction"])[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for c in cols:
        out[c] = fmt(g, c)
    out.to_csv("tables/smallval_comparison.csv")

    # ---- short summary for the paper text
    print(f"{len(df)} matched runs\n")
    print("Change in test AUC (small val - full val), by dimension and fraction:")
    print(df.groupby(["dim", "fraction"])["d_auc"].agg(["mean", "std", "min"]).round(3), "\n")
    helped_full = (df.ece_ts_full < df.ece_raw_full).mean()
    helped_small = (df.ece_ts_small < df.ece_raw_small).mean()
    print(f"Temperature scaling lowered test ECE in {helped_full:.0%} of runs with the full val set")
    print(f"Temperature scaling lowered test ECE in {helped_small:.0%} of runs with the small val set")
    print("\nMean test ECE (raw -> TS with full val / TS with small val), by dimension and fraction:")
    print(df.groupby(["dim", "fraction"])[["ece_raw_small", "ece_ts_full", "ece_ts_small"]].mean().round(3))

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    fracs = sorted(df["fraction"].unique())
    colors = dict(zip(fracs, ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]))
    for (dim, frac), gg in df.groupby(["dim", "fraction"]):
        kw = dict(color=colors[frac], marker="o" if dim == "2D" else "^", s=18, alpha=0.7,
                  label=f"{dim}, {frac * 100:g}% data")
        axes[0].scatter(gg["auc_full"], gg["auc_small"], **kw)
        axes[1].scatter(gg["ece_raw_small"], gg["ece_ts_small"], **kw)
    lo = min(df["auc_full"].min(), df["auc_small"].min()) - 0.02
    axes[0].plot([lo, 1], [lo, 1], "k--", lw=1)
    axes[0].set_xlabel("test AUC, full validation set")
    axes[0].set_ylabel("test AUC, small validation set")
    axes[0].set_title("Checkpoint selection with a small validation set")
    hi = max(df["ece_raw_small"].max(), df["ece_ts_small"].max()) + 0.02
    axes[1].plot([0, hi], [0, hi], "k--", lw=1)
    axes[1].set_xlabel("test ECE before temperature scaling")
    axes[1].set_ylabel("test ECE after temperature scaling")
    axes[1].set_title("Temperature scaling fitted on a small val set\n(below the line = improved)", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"figures/smallval_comparison.{ext}", dpi=200)
    print("\ntables and figure written: tables/smallval_*.csv, figures/smallval_comparison.png")


if __name__ == "__main__":
    main()
