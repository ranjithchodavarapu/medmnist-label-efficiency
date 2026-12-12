"""
Calibration analysis from the saved logits (results/*.npz). CPU only, no retraining.

    python calibration.py
    python calibration.py --reliability_fractions 0.05 1.0

1. Temperature scaling for every run: T is fitted on the validation logits and applied to test.
2. tables/calibration_runs.csv      per run: T, ECE/NLL before and after
   tables/calibration_summary.csv   mean ± std per dataset / condition / fraction
3. figures/ece_vs_data.(png|pdf)    ECE vs % data (solid = raw, dashed = temperature-scaled)
4. figures/reliability_<dataset>_f<fraction>.(png|pdf)
   reliability diagrams per condition (test predictions pooled over seeds)
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ORDER = ["pathmnist", "octmnist", "tissuemnist", "bloodmnist",
         "vesselmnist3d", "synapsemnist3d", "organmnist3d"]
N_BINS = 15
COLORS = {
    "resnet18_2d | scratch": "#7f7f7f",
    "resnet18_2d | pretrained": "#1f77b4",
    "resnet18_2d | pretrained + aug": "#17becf",
    "inflated_resnet18 | scratch": "#8c564b",
    "inflated_resnet18 | pretrained": "#ff7f0e",
    "inflated_resnet18 | pretrained + aug": "#d62728",
    "r3d18 | scratch": "#bcbd22",
    "r3d18 | pretrained": "#9467bd",
    "medicalnet_resnet18 | scratch": "#c5b0d5",
    "medicalnet_resnet18 | pretrained": "#2ca02c",
    "medicalnet_resnet18 | pretrained + aug": "#98df8a",
    "deit_small | scratch": "#e377c2",
    "deit_small | pretrained": "#393b79",
}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(logits, y, t=1.0):
    z = logits / t
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(logits, y):
    # T is limited to [0.5, 20]. When a small validation set is classified perfectly, the NLL keeps
    # falling as T -> 0, which gives a meaningless near-zero T that makes test predictions overconfident.
    res = minimize_scalar(lambda lt: nll(logits, y, np.exp(lt)), bounds=(np.log(0.5), np.log(20)),
                          method="bounded")
    return float(np.exp(res.x))


def bin_stats(probs, y):
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges = np.linspace(0, 1, N_BINS + 1)
    acc, avg_conf, frac = np.full(N_BINS, np.nan), np.full(N_BINS, np.nan), np.zeros(N_BINS)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf > lo) & (conf <= hi)
        frac[i] = m.mean()
        if m.any():
            acc[i], avg_conf[i] = correct[m].mean(), conf[m].mean()
    ece = float(np.nansum(frac * np.abs(acc - avg_conf)))
    return edges, acc, ece


def condition_label(r):
    return f"{r['model']} | {r['init']}" + (" + aug" if r["aug"] else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reliability_fractions", type=float, nargs="+", default=[0.05, 1.0])
    p.add_argument("--out_dir", default="./results")
    a = p.parse_args()
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # ---- per-run temperature scaling
    rows, preds = [], {}
    for jf in sorted(glob.glob(os.path.join(a.out_dir, "*.json"))):
        r = json.load(open(jf))
        npz = jf[:-5] + ".npz"
        if not os.path.exists(npz):
            continue
        d = np.load(npz)
        t = fit_temperature(d["val_logits"], d["val_labels"])
        yt = d["test_labels"]
        p_raw, p_ts = softmax(d["test_logits"]), softmax(d["test_logits"] / t)
        cond = condition_label(r)
        rows.append(dict(dataset=r["dataset"], condition=cond, fraction=r["fraction"], seed=r["seed"],
                         temperature=t,
                         ece_raw=bin_stats(p_raw, yt)[2], ece_ts=bin_stats(p_ts, yt)[2],
                         nll_raw=nll(d["test_logits"], yt), nll_ts=nll(d["test_logits"], yt, t)))
        key = (r["dataset"], r["fraction"], cond)
        preds.setdefault(key, []).append((p_raw, p_ts, yt))
    if not rows:
        raise SystemExit("No results with saved logits found.")
    df = pd.DataFrame(rows)
    df.to_csv("tables/calibration_runs.csv", index=False)

    cols = ["temperature", "ece_raw", "ece_ts", "nll_raw", "nll_ts"]
    g = df.groupby(["dataset", "condition", "fraction"])[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for c in cols:
        out[c] = [f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}" for m, s in zip(g[(c, "mean")], g[(c, "std")])]
    out.to_csv("tables/calibration_summary.csv")
    print("tables written: tables/calibration_runs.csv, tables/calibration_summary.csv")

    # ---- ECE vs % data, raw (solid) vs temperature-scaled (dashed)
    datasets = [d for d in ORDER if d in set(df["dataset"])]
    n_cols = 4
    n_rows = math.ceil(len(datasets) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows), squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    legend = {}
    for ax, ds in zip(axes.flat, datasets):
        for i, (cond, gc) in enumerate(df[df["dataset"] == ds].groupby("condition")):
            s = gc.groupby("fraction")[["ece_raw", "ece_ts"]].mean().reset_index()
            col = COLORS.get(cond, colors[i % len(colors)])
            h = ax.plot(s["fraction"] * 100, s["ece_raw"], "o-", color=col, ms=4)[0]
            ax.plot(s["fraction"] * 100, s["ece_ts"], "o--", color=col, ms=3, alpha=0.7)
            legend.setdefault(cond, h)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50, 100])
        ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(ds)
        ax.set_xlabel("% of training data")
        ax.set_ylabel("ECE (solid raw, dashed TS)")
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(datasets):]:
        ax.axis("off")
    empty = list(axes.flat[len(datasets):])
    if empty:  # legend in the unused panel
        empty[0].legend(list(legend.values()), list(legend.keys()), loc="center", fontsize=7, frameon=False)
        fig.tight_layout()
    else:
        fig.legend(list(legend.values()), list(legend.keys()), loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=[0, 0.04 * (1 + len(legend) // 4), 1, 1])
    for ext in ["png", "pdf"]:
        fig.savefig(f"figures/ece_vs_data.{ext}", dpi=200)
    plt.close(fig)

    # ---- reliability diagrams
    for ds in datasets:
        for frac in a.reliability_fractions:
            conds = sorted(c for (d, f, c) in preds if d == ds and f == frac)
            if not conds:
                continue
            fig, axes = plt.subplots(1, len(conds), figsize=(3 * len(conds), 3.3), squeeze=False)
            for ax, cond in zip(axes[0], conds):
                runs = preds[(ds, frac, cond)]
                p_raw = np.concatenate([r[0] for r in runs])
                p_ts = np.concatenate([r[1] for r in runs])
                y = np.concatenate([r[2] for r in runs])
                edges, acc_raw, ece_raw = bin_stats(p_raw, y)
                _, acc_ts, ece_ts = bin_stats(p_ts, y)
                w = edges[1] - edges[0]
                ax.bar(edges[:-1], np.nan_to_num(acc_raw), width=w, align="edge",
                       alpha=0.6, edgecolor="k", linewidth=0.5, label=f"raw (ECE {ece_raw:.3f})")
                ax.bar(edges[:-1], np.nan_to_num(acc_ts), width=w, align="edge", fill=False,
                       edgecolor="red", linewidth=1.2, label=f"temp. scaled (ECE {ece_ts:.3f})")
                ax.plot([0, 1], [0, 1], "k--", linewidth=1)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_title(cond.replace(" | ", "\n"), fontsize=8)
                ax.set_xlabel("confidence")
                ax.set_ylabel("accuracy")
                ax.legend(fontsize=6, loc="upper left")
            fig.suptitle(f"{ds}, {frac * 100:g}% training data (seeds pooled)", fontsize=9)
            fig.tight_layout()
            for ext in ["png", "pdf"]:
                fig.savefig(f"figures/reliability_{ds}_f{frac}.{ext}", dpi=200)
            plt.close(fig)
    print("figures written to figures/")


if __name__ == "__main__":
    main()
