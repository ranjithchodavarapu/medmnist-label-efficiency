"""
Step 1: external (cross-center) validation on PathMNIST. CPU only, no training.

PathMNIST training and validation images come from NCT-CRC-HE-100K, while its test set comes from
CRC-VAL-HE-7K, collected at a different clinical center (MedMNIST v2 paper). So
    internal = official validation set (same center as training)
    external = official test set (new center)
This script compares the two from the saved logits and checks whether a temperature fitted on
the internal set still calibrates the model at the new center.

    python external_val.py
    python external_val.py --results results_res128 --tag _res128

Caveat: the checkpoint was chosen on the validation set, so internal scores are slightly
optimistic. Report this when describing the internal-external gap.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from calibration import COLORS, bin_stats, fit_temperature, nll, softmax


def metrics(logits, y, t=1.0):
    p = softmax(logits / t)
    pred = p.argmax(1)
    return dict(auc=roc_auc_score(y, p, multi_class="ovr", average="macro"),
                acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"),
                ece=bin_stats(p, y)[2], nll=nll(logits, y, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--dataset", default="pathmnist")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs("tables", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    rows = []
    for jf in glob.glob(os.path.join(a.results, f"{a.dataset}_*.json")):
        r = json.load(open(jf))
        npz = jf[:-5] + ".npz"
        if r.get("val_fraction") is not None or not os.path.exists(npz):
            continue  # only runs that used the full internal validation set
        d = np.load(npz)
        t = fit_temperature(d["val_logits"], d["val_labels"])
        mi = metrics(d["val_logits"], d["val_labels"])
        me = metrics(d["test_logits"], d["test_labels"])
        me_ts = metrics(d["test_logits"], d["test_labels"], t)
        mi_ts = metrics(d["val_logits"], d["val_labels"], t)
        rows.append(dict(condition=f"{r['model']} | {r['init']}" + (" + aug" if r["aug"] else ""),
                         fraction=r["fraction"], seed=r["seed"], T=t,
                         **{f"{k}_int": v for k, v in mi.items()},
                         **{f"{k}_ext": v for k, v in me.items()},
                         ece_int_ts=mi_ts["ece"], ece_ext_ts=me_ts["ece"], nll_ext_ts=me_ts["nll"]))
    if not rows:
        raise SystemExit(f"No {a.dataset} runs with saved logits in {a.results}/")
    df = pd.DataFrame(rows)
    df["acc_drop"] = df["acc_int"] - df["acc_ext"]
    df["auc_drop"] = df["auc_int"] - df["auc_ext"]
    df.to_csv(f"tables/external_{a.dataset}_runs{a.tag}.csv", index=False)

    cols = ["auc_int", "auc_ext", "auc_drop", "acc_int", "acc_ext", "acc_drop",
            "ece_int", "ece_ext", "ece_int_ts", "ece_ext_ts"]
    g = df.groupby(["condition", "fraction"])[cols].agg(["mean", "std"])
    out = pd.DataFrame(index=g.index)
    for c in cols:
        out[c] = [f"{m:.3f} ± {0 if pd.isna(s) else s:.3f}" for m, s in zip(g[(c, "mean")], g[(c, "std")])]
    out.to_csv(f"tables/external_{a.dataset}{a.tag}.csv")

    pd.set_option("display.width", 220)
    print(f"{a.dataset}: internal (same center) vs external (new center), mean over seeds\n")
    print(df.groupby(["condition", "fraction"])[["acc_int", "acc_ext", "acc_drop", "auc_drop",
                                                 "ece_int_ts", "ece_ext_ts"]].mean().round(3).to_string())
    print("\nMean accuracy drop at the new center, by condition:")
    print(df.groupby("condition")["acc_drop"].agg(["mean", "std"]).round(3).to_string())
    print("\nECE at the new center: raw -> temperature fitted on internal data")
    print(df.groupby("condition")[["ece_ext", "ece_ext_ts"]].mean().round(3).to_string())

    # ---- figure: accuracy internal vs external, and external calibration
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cond, gc in df.groupby("condition"):
        s = gc.groupby("fraction").mean(numeric_only=True).reset_index()
        col = COLORS.get(cond)
        axes[0].plot(s["fraction"] * 100, s["acc_int"], "o-", color=col, ms=4, label=f"{cond} (internal)")
        axes[0].plot(s["fraction"] * 100, s["acc_ext"], "o--", color=col, ms=4, alpha=0.8)
        axes[1].plot(s["fraction"] * 100, s["ece_ext"], "o-", color=col, ms=4, label=cond)
        axes[1].plot(s["fraction"] * 100, s["ece_ext_ts"], "o--", color=col, ms=4, alpha=0.8)
    for ax in axes:
        ax.set_xscale("log")
        ticks = sorted(df["fraction"].unique() * 100)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("% of training data")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[0].set_title("Same center (solid) vs new center (dashed)")
    axes[1].set_ylabel("ECE at new center")
    axes[1].set_title("Calibration at new center:\nraw (solid) vs temperature from same center (dashed)", fontsize=10)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"figures/external_{a.dataset}{a.tag}.{ext}", dpi=200)
    print(f"\nwritten: tables/external_{a.dataset}{a.tag}.csv, figures/external_{a.dataset}{a.tag}.png")


if __name__ == "__main__":
    main()
