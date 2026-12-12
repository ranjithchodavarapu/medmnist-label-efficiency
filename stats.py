"""
Paired statistical tests between conditions. Runs with the same seed use the same training
images, so differences are paired by seed.

    python stats.py                          # test AUC, main results
    python stats.py --metric test_ece
    python stats.py --results results_res128 --tag _res128

Outputs
    tables/stats_<metric><tag>.csv          per dataset and fraction: mean difference, 95% CI,
                                            paired t-test p, Holm-corrected p
    tables/stats_overall_<metric><tag>.csv  per comparison, pooled over datasets and fractions:
                                            Wilcoxon signed-rank test on all paired differences

With only 3-5 seeds, per-cell tests have little power and the Holm correction is strict, so
"not significant" in one cell is weak evidence of no effect. The pooled test is more powerful.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

COMPARISONS = [  # (A, B): positive difference means A is better on AUC / ACC / F1
    ("resnet18_2d | pretrained", "resnet18_2d | scratch"),
    ("resnet18_2d | pretrained + aug", "resnet18_2d | pretrained"),
    ("deit_small | pretrained", "deit_small | scratch"),
    ("deit_small | pretrained", "resnet18_2d | pretrained"),
    ("r3d18 | pretrained", "r3d18 | scratch"),
    ("inflated_resnet18 | pretrained", "inflated_resnet18 | scratch"),
    ("inflated_resnet18 | pretrained + aug", "inflated_resnet18 | pretrained"),
    ("medicalnet_resnet18 | pretrained", "medicalnet_resnet18 | scratch"),
    ("medicalnet_resnet18 | pretrained + aug", "medicalnet_resnet18 | pretrained"),
    ("medicalnet_resnet18 | pretrained", "r3d18 | pretrained"),
    ("medicalnet_resnet18 | pretrained", "inflated_resnet18 | pretrained"),
]
ORDER = ["pathmnist", "octmnist", "tissuemnist", "bloodmnist",
         "vesselmnist3d", "synapsemnist3d", "organmnist3d"]


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--metric", default="test_auc")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs("tables", exist_ok=True)

    df = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(a.results, "*.json"))])
    df["condition"] = df["model"] + " | " + df["init"] + np.where(df["aug"], " + aug", "")
    piv = df.pivot_table(index=["dataset", "fraction", "seed"], columns="condition", values=a.metric)

    rows, pooled = [], {}
    for A, B in COMPARISONS:
        if A not in piv.columns or B not in piv.columns:
            continue
        for (ds, frac), g in piv[[A, B]].dropna().groupby(level=[0, 1]):
            d = (g[A] - g[B]).to_numpy()
            n = len(d)
            if n < 2:
                continue
            mean, sd = d.mean(), d.std(ddof=1)
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0
            p = stats.ttest_rel(g[A], g[B]).pvalue if sd > 0 else np.nan
            rows.append(dict(comparison=f"{A}  vs  {B}", dataset=ds, fraction=frac, n_seeds=n,
                             mean_diff=mean, ci_low=mean - half, ci_high=mean + half, p=p))
            pooled.setdefault(f"{A}  vs  {B}", []).extend(d.tolist())
    if not rows:
        raise SystemExit("No comparable conditions found.")

    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    out["significant"] = np.where(out["p_holm"] < 0.05, "yes", "")
    out["order"] = out["dataset"].map(ORDER.index)
    out = out.sort_values(["comparison", "order", "fraction"]).drop(columns="order")
    out.round(4).to_csv(f"tables/stats_{a.metric}{a.tag}.csv", index=False)

    overall = []
    for comp, d in pooled.items():
        d = np.asarray(d)
        p = stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan
        overall.append(dict(comparison=comp, n_pairs=len(d), mean_diff=d.mean(),
                            share_A_better=(d > 0).mean(), wilcoxon_p=p))
    overall = pd.DataFrame(overall)
    overall.round(4).to_csv(f"tables/stats_overall_{a.metric}{a.tag}.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Metric: {a.metric}   (positive mean_diff = first condition higher)\n")
    print(overall.round(4).to_string(index=False))
    print(f"\n{(out['significant'] == 'yes').sum()} of {len(out)} per-cell tests significant after Holm correction")
    print(f"written: tables/stats_{a.metric}{a.tag}.csv, tables/stats_overall_{a.metric}{a.tag}.csv")


if __name__ == "__main__":
    main()
