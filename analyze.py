"""
Aggregate results/*.json into mean ± std tables and paper figures.

    python analyze.py
Outputs: tables/*.csv and figures/*.png + *.pdf (PDF for LaTeX)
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

ORDER = ["pathmnist", "octmnist", "tissuemnist", "bloodmnist",
         "vesselmnist3d", "synapsemnist3d", "organmnist3d"]
METRICS = ["test_acc", "test_auc", "test_f1", "test_ece"]
# one fixed color per condition, so the same color never means two different models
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

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results", help="folder with the run results")
ap.add_argument("--tag", default="", help="suffix for output folders, e.g. _res128")
args = ap.parse_args()
TABLES, FIGURES = "tables" + args.tag, "figures" + args.tag

os.makedirs(TABLES, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

df = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.results, "*.json")))])
if df.empty:
    raise SystemExit("No results yet.")
df["condition"] = df["model"] + " | " + df["init"] + np.where(df["aug"], " + aug", "")
datasets = [d for d in ORDER if d in set(df["dataset"])]

# ---- tables: one per metric, rows = dataset/condition, columns = % data, cells = mean ± std (n seeds)
for m in METRICS:
    g = df.groupby(["dataset", "condition", "fraction"])[m].agg(["mean", "std", "count"]).reset_index()
    g["cell"] = g.apply(lambda r: f"{r['mean']:.3f} ± {0 if pd.isna(r['std']) else r['std']:.3f}"
                        + ("" if r["count"] >= 3 else f" (n={int(r['count'])})"), axis=1)
    t = g.pivot_table(index=["dataset", "condition"], columns="fraction", values="cell", aggfunc="first")
    t.columns = [f"{c * 100:g}%" for c in t.columns]
    t = t.reindex(sorted(t.index, key=lambda k: (ORDER.index(k[0]), k[1])))
    t.to_csv(f"{TABLES}/{m}.csv")
print(f"tables written to {TABLES}/")

# ---- figures: metric vs % training data, one panel per dataset
for m in METRICS:
    cols = 4
    rows = math.ceil(len(datasets) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    for ax, ds in zip(axes.flat, datasets):
        for cond, g in df[df["dataset"] == ds].groupby("condition"):
            s = g.groupby("fraction")[m].agg(["mean", "std"]).reset_index()
            ax.errorbar(s["fraction"] * 100, s["mean"], yerr=s["std"].fillna(0),
                        marker="o", ms=4, capsize=3, label=cond, color=COLORS.get(cond))
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50, 100])
        ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(ds)
        ax.set_xlabel("% of training data")
        ax.set_ylabel(m.replace("test_", "").upper())
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(datasets):]:
        ax.axis("off")
    handles, labels = {}, []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    empty = list(axes.flat[len(datasets):])
    if empty:  # put the legend in the unused panel so it never covers the axes
        empty[0].legend([handles[l] for l in labels], labels, loc="center", fontsize=7, frameon=False)
        fig.tight_layout()
    else:
        fig.legend([handles[l] for l in labels], labels, loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=[0, 0.04 * (1 + len(labels) // 4), 1, 1])
    for ext in ["png", "pdf"]:
        fig.savefig(f"{FIGURES}/{m}.{ext}", dpi=200)
    plt.close(fig)
print(f"figures written to {FIGURES}/")
