"""
Paper figures and LaTeX tables for the MELBA manuscript, built directly from the results.
Run from the project folder on the server (after analyze.py / stats.py have been run):

    python make_paper_figures.py                       # everything
    python make_paper_figures.py --only fig2 fig3 tables

Outputs
    paper_figures/fig1_overview.pdf ... fig8_gradcam.pdf   (+ .png previews)
    paper_tables/tab_stats.tex, tab_label_efficiency.tex, tab_external.tex,
                 tab_auc_full.tex, tab_ece_full.tex, tab_f1_full.tex, tab_percell.tex
Copy paper_figures/*.pdf into the Overleaf folder figures/ and paper_tables/*.tex into tables/.

Visual rule in all curve figures: color = model family, solid = pretrained, dashed = scratch,
shaded band = mean +- std over seeds.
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
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from calibration import bin_stats, fit_temperature, softmax

FULL, COL = 7.48, 3.67  # MELBA text width and column width in inches
FRACS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
D2 = ["pathmnist", "octmnist", "tissuemnist", "bloodmnist"]
D3 = ["vesselmnist3d", "synapsemnist3d", "organmnist3d"]
DNAME = {"pathmnist": "PathMNIST", "octmnist": "OCTMNIST", "tissuemnist": "TissueMNIST",
         "bloodmnist": "BloodMNIST", "vesselmnist3d": "VesselMNIST3D",
         "synapsemnist3d": "SynapseMNIST3D", "organmnist3d": "OrganMNIST3D"}
FAM_NAME = {"resnet18_2d": "ResNet-18", "deit_small": "DeiT-S", "r3d18": "R3D-18",
            "inflated_resnet18": "Inflated ResNet-18", "medicalnet_resnet18": "MedicalNet R-18"}
PRE_NAME = {"resnet18_2d": "ImageNet", "deit_small": "ImageNet", "r3d18": "Kinetics",
            "inflated_resnet18": "ImageNet", "medicalnet_resnet18": "Med3D"}
FAM_COLOR = {"resnet18_2d": "#1f77b4", "deit_small": "#d62728", "r3d18": "#9467bd",
             "inflated_resnet18": "#ff7f0e", "medicalnet_resnet18": "#2ca02c"}
DCOLOR = {"pathmnist": "#8c564b", "octmnist": "#17becf", "bloodmnist": "#d62728"}
SCRATCH_GRAY = "#7f7f7f"
OUT_FIG, OUT_TAB = "paper_figures", "paper_tables"


# ----------------------------------------------------------------------------- helpers
def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed real fonts (journal requirement)
    })


def load(folder):
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(folder, "*.json"))]
    df = pd.DataFrame(rows)
    if not df.empty:
        df["aug"] = df["aug"].astype(bool)
    return df


def cond_label(model, init, aug=False):
    src = "scratch" if init == "scratch" else PRE_NAME[model]
    return f"{FAM_NAME[model]}, {src}" + (" + aug" if aug else "")


def parse_condition(s):
    """'resnet18_2d | pretrained + aug' -> pretty label."""
    aug = s.endswith(" + aug")
    model, init = [p.strip() for p in s.replace(" + aug", "").split("|")]
    return cond_label(model, init, aug)


def frac_axis(ax, label=False):
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 50, 100])
    ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.grid(alpha=0.3, lw=0.4)
    if label:
        ax.set_xlabel("% of training labels")


def curve(ax, df, ds, model, init, aug=False, metric="test_auc", label=None, color=None, ls=None):
    g = df[(df.dataset == ds) & (df.model == model) & (df.init == init) & (df.aug == aug)]
    if g.empty:
        return
    s = g.groupby("fraction")[metric].agg(["mean", "std"]).reset_index()
    x = s["fraction"] * 100
    c = color or FAM_COLOR[model]
    ls = ls or ("-" if init == "pretrained" else "--")
    ax.plot(x, s["mean"], ls, color=c, marker="o", ms=2.3, label=label)
    sd = s["std"].fillna(0)
    ax.fill_between(x, s["mean"] - sd, s["mean"] + sd, color=c, alpha=0.15, lw=0)


def save(fig, name):
    os.makedirs(OUT_FIG, exist_ok=True)
    fig.savefig(os.path.join(OUT_FIG, name + ".pdf"))
    fig.savefig(os.path.join(OUT_FIG, name + ".png"), dpi=200)
    plt.close(fig)
    print("  wrote", os.path.join(OUT_FIG, name + ".pdf"))


def ts_metrics(npz_path):
    """Raw and temperature-scaled test ECE for one run (T fitted on that run's val set)."""
    d = np.load(npz_path)
    t = fit_temperature(d["val_logits"], d["val_labels"])
    y = d["test_labels"]
    return bin_stats(softmax(d["test_logits"]), y)[2], bin_stats(softmax(d["test_logits"] / t), y)[2], t


def pval(p):
    if p is None or pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write_tex(name, body):
    os.makedirs(OUT_TAB, exist_ok=True)
    with open(os.path.join(OUT_TAB, name + ".tex"), "w") as f:
        f.write("% generated by make_paper_figures.py -- do not edit by hand\n" + body)
    print("  wrote", os.path.join(OUT_TAB, name + ".tex"))


# ----------------------------------------------------------------------------- figures
def fig1_overview():
    fig = plt.figure(figsize=(FULL, 1.45))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.axis("off")
    boxes = [
        (1, "Datasets (MedMNIST v2)",
         "2D: PathMNIST, OCTMNIST,\nTissueMNIST, BloodMNIST\n3D: VesselMNIST3D,\nSynapseMNIST3D, OrganMNIST3D"),
        (26, "Initialisation",
         "Scratch\nImageNet (2D; inflated to 3D)\nKinetics-400 video (3D)\nMedicalNet / Med3D (3D)"),
        (51, "Training",
         "1 - 100% of labels\n3 - 5 seed-paired subsets\nCNNs and ViT; 64 / 128 / 224 px\n1,512 runs"),
        (76, "Evaluation",
         "Label efficiency (AUC)\nGeneralization: new center,\nresolution, small validation\nCalibration; Grad-CAM"),
    ]
    for x, title, text in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.5), 23, 21, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="#f4f6fb", ec="#4a5a7a", lw=0.8))
        ax.text(x + 11.5, 20.2, title, ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax.text(x + 11.5, 9.8, text, ha="center", va="center", fontsize=6.6, linespacing=1.45)
    for x in [24.4, 49.4, 74.4]:
        ax.add_patch(FancyArrowPatch((x, 12), (x + 1.8, 12), arrowstyle="-|>", mutation_scale=8,
                                     color="#4a5a7a", lw=0.8))
    save(fig, "fig1_overview")


def fig2_2d(df):
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.05), layout="constrained")
    combos = [("resnet18_2d", "scratch"), ("resnet18_2d", "pretrained"),
              ("deit_small", "scratch"), ("deit_small", "pretrained")]
    for ax, ds in zip(axes, D2):
        for m, i in combos:
            curve(ax, df, ds, m, i, label=cond_label(m, i))
        ax.set_title(DNAME[ds])
        frac_axis(ax, label=True)
    axes[0].set_ylabel("Test AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False)
    save(fig, "fig2_2d")


def fig3_3d(df):
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.15), layout="constrained")
    fams = ["r3d18", "inflated_resnet18", "medicalnet_resnet18"]
    for ax, ds in zip(axes, D3):
        for m in fams:
            for i in ["scratch", "pretrained"]:
                curve(ax, df, ds, m, i, label=cond_label(m, i))
        ax.set_title(DNAME[ds])
        frac_axis(ax, label=True)
    axes[0].set_ylabel("Test AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "fig3_3d")


def fig4_resolution(dfs):
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.7), layout="constrained", sharey=True)
    for ax, f in zip(axes, [0.01, 0.1, 1.0]):
        for ds in ["pathmnist", "octmnist", "bloodmnist"]:
            gaps = []
            for px in [64, 128, 224]:
                d = dfs[px]
                g = d[(d.dataset == ds) & (d.model == "resnet18_2d") & (~d.aug) & (d.fraction == f)]
                gaps.append(g[g.init == "pretrained"].test_auc.mean() - g[g.init == "scratch"].test_auc.mean())
            ax.plot([64, 128, 224], gaps, "o-", color=DCOLOR[ds], ms=2.5, label=DNAME[ds])
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 128, 224])
        ax.set_xticklabels(["64", "128", "224"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_title(f"{f * 100:g}% labels")
        ax.set_xlabel("Input size (px)")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("AUC gain from pretraining")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "fig4_resolution")


def external_rows(folder, px):
    rows = []
    for jf in glob.glob(os.path.join(folder, "pathmnist_*.json")):
        r = json.load(open(jf))
        npz = jf[:-5] + ".npz"
        if r.get("val_fraction") is not None or not os.path.exists(npz):
            continue
        d = np.load(npz)
        rows.append(dict(model=r["model"], init=r["init"], aug=bool(r["aug"]), fraction=r["fraction"],
                         seed=r["seed"], px=px,
                         acc_int=float((d["val_logits"].argmax(1) == d["val_labels"]).mean()),
                         acc_ext=float((d["test_logits"].argmax(1) == d["test_labels"]).mean())))
    df = pd.DataFrame(rows)
    if not df.empty:
        df["drop"] = df["acc_int"] - df["acc_ext"]
    return df


def fig5_external(ext):
    e = ext[(ext.px == 64) & (~ext.aug)]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.85), layout="constrained")
    combos = [("resnet18_2d", "scratch"), ("resnet18_2d", "pretrained"),
              ("deit_small", "scratch"), ("deit_small", "pretrained")]
    for m, i in combos:
        g = e[(e.model == m) & (e.init == i)].assign(dataset="pathmnist")
        curve(axes[0], g, "pathmnist", m, i, metric="drop", label=cond_label(m, i))
        curve(axes[1], g, "pathmnist", m, i, metric="acc_ext")
    ref = e[(e.model == "resnet18_2d") & (e.init == "scratch") & (e.fraction == 1.0)].acc_ext.mean()
    axes[1].axhline(ref, color=FAM_COLOR["resnet18_2d"], lw=0.6, ls=":")
    axes[0].set_title("Drop at new center")
    axes[0].set_ylabel("Accuracy drop")
    axes[1].set_title("Accuracy at new center")
    axes[1].set_ylabel("External accuracy")
    for ax in axes:
        frac_axis(ax, label=True)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "fig5_external")


def fig6_calibration(df, folder):
    sel = {ds: [("resnet18_2d", "scratch"), ("resnet18_2d", "pretrained")] for ds in D2}
    sel.update({ds: [("r3d18", "scratch"), ("r3d18", "pretrained")] for ds in D3})
    rows = []
    for ds, combos in sel.items():
        for m, i in combos:
            g = df[(df.dataset == ds) & (df.model == m) & (df.init == i) & (~df.aug)]
            for _, r in g.iterrows():
                npz = os.path.join(folder, r["name"] + ".npz")
                if os.path.exists(npz):
                    raw, ts, _ = ts_metrics(npz)
                    rows.append(dict(dataset=ds, model=m, init=i, fraction=r["fraction"], raw=raw, ts=ts))
    c = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 4, figsize=(FULL, 3.4), layout="constrained")
    for ax, ds in zip(axes.flat, D2 + D3):
        for m, i in sel[ds]:
            g = c[(c.dataset == ds) & (c.model == m) & (c.init == i)]
            col = SCRATCH_GRAY if i == "scratch" else FAM_COLOR[m]
            s = g.groupby("fraction")[["raw", "ts"]].mean().reset_index()
            ax.plot(s.fraction * 100, s.raw, "-", color=col, marker="o", ms=2.3)
            ax.plot(s.fraction * 100, s.ts, ":", color=col, marker="o", ms=2.0, alpha=0.9)
        ax.set_title(DNAME[ds])
        frac_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("ECE")
    for ax in axes[1, :3]:
        ax.set_xlabel("% of training labels")
    leg = axes.flat[7]
    leg.axis("off")
    handles = [Line2D([], [], color=SCRATCH_GRAY, lw=1.5, label="scratch"),
               Line2D([], [], color=FAM_COLOR["resnet18_2d"], lw=1.5, label="ResNet-18, ImageNet (2D)"),
               Line2D([], [], color=FAM_COLOR["r3d18"], lw=1.5, label="R3D-18, Kinetics (3D)"),
               Line2D([], [], color="k", ls="-", lw=1, label="before temperature scaling"),
               Line2D([], [], color="k", ls=":", lw=1, label="after temperature scaling")]
    leg.legend(handles=handles, loc="center", frameon=False)
    save(fig, "fig6_calibration")


def fig7_smallval(full_folder, small_folder):
    rows = []
    for jf in glob.glob(os.path.join(small_folder, "*.json")):
        r = json.load(open(jf))
        fj = os.path.join(full_folder, r["name"] + ".json")
        sn, fn = jf[:-5] + ".npz", os.path.join(full_folder, r["name"] + ".npz")
        if not (os.path.exists(fj) and os.path.exists(sn) and os.path.exists(fn)):
            continue
        f = json.load(open(fj))
        rows.append(dict(dim="3D" if r["dataset"].endswith("3d") else "2D",
                         auc_full=f["test_auc"], auc_small=r["test_auc"],
                         ts_full=ts_metrics(fn)[1], ts_small=ts_metrics(sn)[1]))
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.95), layout="constrained")
    for dim, mk, col in [("2D", "o", FAM_COLOR["resnet18_2d"]), ("3D", "^", FAM_COLOR["r3d18"])]:
        g = d[d.dim == dim]
        axes[0].scatter(g.auc_full, g.auc_small, s=5, marker=mk, color=col, alpha=0.6, lw=0, label=dim)
        axes[1].scatter(g.ts_full, g.ts_small, s=5, marker=mk, color=col, alpha=0.6, lw=0)
    lo = min(d.auc_full.min(), d.auc_small.min()) - 0.02
    axes[0].plot([lo, 1], [lo, 1], "k--", lw=0.6)
    hi = max(d.ts_full.max(), d.ts_small.max()) * 1.05
    axes[1].plot([0, hi], [0, hi], "k--", lw=0.6)
    axes[0].set_xlabel("AUC, full val. set")
    axes[0].set_ylabel("AUC, small val. set")
    axes[0].set_title("Checkpoint selection")
    axes[1].set_xlabel("ECE after TS, full val.")
    axes[1].set_ylabel("ECE after TS, small val.")
    axes[1].set_title("Temperature scaling")
    for ax in axes:
        ax.grid(alpha=0.3, lw=0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False, markerscale=2)
    save(fig, "fig7_smallval")


def fig8_gradcam(n_images=4):
    import torch
    from medmnist import INFO
    from PIL import Image
    from gradcam import GradCAM
    from train import NORM, build_model, load_split, prep

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = "bloodmnist"
    names = INFO[ds]["label"]
    x64, y64, s64, ncls = load_split(ds, "test", 64, "./data")
    x224, y224, s224, _ = load_split(ds, "test", 224, "./data")
    rng = np.random.default_rng(3)
    classes = np.unique(y64.numpy())
    idx = [int(rng.choice(np.where(y64.numpy() == classes[k % len(classes)])[0]))
           for k in range(0, len(classes), max(1, len(classes) // n_images))][:n_images]
    # check that the test images are in the same order at both sizes
    for i in idx:
        small = np.asarray(Image.fromarray(x224[i].permute(1, 2, 0).numpy()).resize((64, 64))).astype(float)
        corr = np.corrcoef(small.ravel(), x64[i].permute(1, 2, 0).numpy().astype(float).ravel())[0, 1]
        if corr < 0.8:
            print(f"  WARNING: test image {i} differs between 64 and 224 px (corr {corr:.2f})")

    def run(folder, init, x_all, scale):
        name = f"{ds}_resnet18_2d_{init}_aug0_f1.0_s0"
        model, norm = build_model("resnet18_2d", "scratch", ncls)
        model.load_state_dict(torch.load(os.path.join(folder, "models", name + ".pt"), map_location="cpu"))
        model.to(dev).eval()
        mean = torch.tensor(NORM[norm][0], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(NORM[norm][1], device=dev).view(1, 3, 1, 1)
        cams, probs = GradCAM(model, model.layer3)(prep(x_all[idx].to(dev), scale, mean, std),
                                                   torch.tensor([int(y64[i]) for i in idx], device=dev))
        return cams, probs

    cols = [("64 px input", None, None), ("64 px, scratch", "results", "scratch"),
            ("64 px, ImageNet", "results", "pretrained"), ("224 px input", None, None),
            ("224 px, scratch", "results_res224", "scratch"), ("224 px, ImageNet", "results_res224", "pretrained")]
    out = {}
    for title, folder, init in cols:
        if folder:
            xs, sc = (x64, s64) if folder == "results" else (x224, s224)
            out[title] = run(folder, init, xs, sc)
    fig, axes = plt.subplots(n_images, 6, figsize=(FULL, 1.3 * n_images + 0.2), layout="constrained")
    for r, i in enumerate(idx):
        true_c = int(y64[i])
        for c, (title, folder, init) in enumerate(cols):
            ax = axes[r, c]
            big = title.startswith("224")
            img = (x224 if big else x64)[i].permute(1, 2, 0).numpy() / 255.0
            ax.imshow(img)
            if folder:
                cams, probs = out[title]
                ax.imshow(cams[r], cmap="jet", alpha=0.4, vmin=0, vmax=1)
                ok = probs[r].argmax() == true_c
                ax.set_xlabel(f"p(true) = {probs[r, true_c]:.2f}", fontsize=6, color="green" if ok else "red")
            if r == 0:
                ax.set_title(title, fontsize=6.8)
            if c == 0:
                ax.set_ylabel(names[str(true_c)].split("(")[0].strip()[:16], fontsize=6.5)
            ax.set_xticks([])
            ax.set_yticks([])
    save(fig, "fig8_gradcam")


# ----------------------------------------------------------------------------- tables
def tab_stats():
    auc_p, ece_p = "tables/stats_overall_test_auc.csv", "tables/stats_overall_test_ece.csv"
    if not (os.path.exists(auc_p) and os.path.exists(ece_p)):
        print("  skipped tab_stats: run `python stats.py` and `python stats.py --metric test_ece` first")
        return
    a, e = pd.read_csv(auc_p), pd.read_csv(ece_p).set_index("comparison")
    lines = [r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Condition A & Condition B & Pairs & $\Delta$AUC & A better & $p$ & $\Delta$ECE & $p$ \\",
             r"\midrule"]
    for _, r in a.iterrows():
        A, B = [s.strip() for s in r["comparison"].split("  vs  ")]
        er = e.loc[r["comparison"]] if r["comparison"] in e.index else None
        dece = f"{er['mean_diff']:+.3f}" if er is not None else "--"
        pece = pval(er["wilcoxon_p"]) if er is not None else "--"
        lines.append(f"{parse_condition(A)} & {parse_condition(B)} & {int(r['n_pairs'])} & "
                     f"{r['mean_diff']:+.3f} & {100 * r['share_A_better']:.0f}\\% & {pval(r['wilcoxon_p'])} & "
                     f"{dece} & {pece} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_stats", "\n".join(lines) + "\n")


def tab_label_efficiency(df):
    def m(ds, model, init, aug, f):
        g = df[(df.dataset == ds) & (df.model == model) & (df.init == init) & (df.aug == aug) & (df.fraction == f)]
        return g.test_auc.mean()
    cols = [("ImageNet", False, 0.01), ("ImageNet", False, 0.05), ("ImageNet", False, 0.1),
            ("ImageNet + aug", True, 0.01), ("ImageNet + aug", True, 0.05)]
    lines = [r"\small", r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & Scratch & \multicolumn{3}{c}{ImageNet} & \multicolumn{2}{c}{ImageNet + aug} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
             r"Dataset & 100\% & 1\% & 5\% & 10\% & 1\% & 5\% \\", r"\midrule"]
    for ds in D2:
        ref = m(ds, "resnet18_2d", "scratch", False, 1.0)
        cells = [f"{ref:.3f}"]
        for _, aug, f in cols:
            v = m(ds, "resnet18_2d", "pretrained", aug, f)
            cells.append(f"\\textbf{{{v:.3f}}}" if v >= ref else f"{v:.3f}")
        lines.append(f"{DNAME[ds]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_label_efficiency", "\n".join(lines) + "\n")


def tab_external(ext):
    rows = [(64, "resnet18_2d", "scratch", False), (64, "resnet18_2d", "pretrained", False),
            (64, "resnet18_2d", "pretrained", True), (64, "deit_small", "scratch", False),
            (64, "deit_small", "pretrained", False), (224, "resnet18_2d", "scratch", False),
            (224, "resnet18_2d", "pretrained", False), (224, "resnet18_2d", "pretrained", True)]
    lines = [r"\small", r"\begin{tabular}{llcccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{10\% of labels} & \multicolumn{3}{c}{100\% of labels} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Size & Model & Internal & External & Drop & Internal & External & Drop \\", r"\midrule"]
    for px, model, init, aug in rows:
        cells = []
        for f in [0.1, 1.0]:
            g = ext[(ext.px == px) & (ext.model == model) & (ext.init == init) & (ext.aug == aug) & (ext.fraction == f)]
            if g.empty:
                cells += ["--"] * 3
            else:
                cells += [f"{g.acc_int.mean():.3f}", f"{g.acc_ext.mean():.3f}", f"{g['drop'].mean():.3f}"]
        lines.append(f"{px} px & {cond_label(model, init, aug)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_external", "\n".join(lines) + "\n")


def tab_full(df, metric, name):
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Dataset & Condition & 1\% & 5\% & 10\% & 25\% & 50\% & 100\% \\", r"\midrule"]
    order = ["resnet18_2d", "deit_small", "r3d18", "inflated_resnet18", "medicalnet_resnet18"]
    for ds in D2 + D3:
        g = df[df.dataset == ds]
        conds = sorted({(r.model, r.init, r.aug) for r in g.itertuples()},
                       key=lambda t: (order.index(t[0]), t[1] != "scratch", t[2]))
        for k, (mdl, init, aug) in enumerate(conds):
            h = g[(g.model == mdl) & (g.init == init) & (g.aug == aug)]
            s = h.groupby("fraction")[metric].agg(["mean", "std"])
            cells = [f"{s.loc[f, 'mean']:.3f}$\\pm${0 if pd.isna(s.loc[f, 'std']) else s.loc[f, 'std']:.3f}"
                     if f in s.index else "--" for f in FRACS]
            lines.append(f"{DNAME[ds] if k == 0 else ''} & {cond_label(mdl, init, aug)} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if ds != (D2 + D3)[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    write_tex(name, "\n".join(lines) + "\n")


def tab_percell():
    """Per-cell paired tests (comparison x dataset x label fraction): mean AUC difference A - B,
    with Holm-significant cells marked. Reads tables/stats_test_auc.csv from stats.py."""
    path = "tables/stats_test_auc.csv"
    if not os.path.exists(path):
        print("  skipped tab_percell: run `python stats.py` first")
        return
    d = pd.read_csv(path)
    order = D2 + D3
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Dataset & 1\% & 5\% & 10\% & 25\% & 50\% & 100\% \\"]
    for comp in dict.fromkeys(d["comparison"]):
        A, B = [x.strip() for x in comp.split("  vs  ")]
        g = d[d["comparison"] == comp]
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{l}{\textit{" + parse_condition(A) + r" vs.\ " + parse_condition(B) + r"}} \\")
        for ds in [x for x in order if x in set(g["dataset"])]:
            cells = []
            for f in FRACS:
                r = g[(g["dataset"] == ds) & (np.isclose(g["fraction"], f))]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                star = "$^{*}$" if (not pd.isna(r["p_holm"]) and r["p_holm"] < 0.05) else ""
                cells.append(f"{r['mean_diff']:+.3f}{star}")
            lines.append(f"\\quad {DNAME[ds]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_tex("tab_percell", "\n".join(lines) + "\n")

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None,
                    help="subset of: fig1 fig2 fig3 fig4 fig5 fig6 fig7 fig8 tables")
    a = ap.parse_args()
    want = set(a.only) if a.only else {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8", "tables"}
    if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) < (3, 7):
        raise SystemExit(f"matplotlib {matplotlib.__version__} is too old; run: pip install -U 'matplotlib>=3.7'")
    style()

    main_df = load("results")
    dfs = {64: main_df, 128: load("results_res128"), 224: load("results_res224")}
    ext = None
    if want & {"fig5", "tables"}:
        ext = pd.concat([external_rows("results", 64), external_rows("results_res224", 224)], ignore_index=True)

    steps = [("fig1", fig1_overview, ()), ("fig2", fig2_2d, (main_df,)), ("fig3", fig3_3d, (main_df,)),
             ("fig4", fig4_resolution, (dfs,)), ("fig5", fig5_external, (ext,)),
             ("fig6", fig6_calibration, (main_df, "results")),
             ("fig7", fig7_smallval, ("results", "results_smallval")), ("fig8", fig8_gradcam, ())]
    for key, fn, args in steps:
        if key in want:
            print(key)
            try:
                fn(*args)
            except Exception as e:  # keep going so one problem does not block the rest
                print(f"  FAILED {key}: {type(e).__name__}: {e}")
    if "tables" in want:
        print("tables")
        for fn, args in [(tab_stats, ()), (tab_label_efficiency, (main_df,)), (tab_external, (ext,)),
                         (tab_full, (main_df, "test_auc", "tab_auc_full")),
                         (tab_full, (main_df, "test_ece", "tab_ece_full")),
                         (tab_full, (main_df, "test_f1", "tab_f1_full")),
                         (tab_percell, ())]:
            try:
                fn(*args)
            except Exception as e:
                print(f"  FAILED {fn.__name__}: {type(e).__name__}: {e}")
    print("done. Copy paper_figures/*.pdf -> Overleaf figures/, paper_tables/*.tex -> Overleaf tables/")


if __name__ == "__main__":
    main()
