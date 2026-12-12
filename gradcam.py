"""
Grad-CAM figures: where does each model look, and does it change with less data / pretraining?

    python gradcam.py --dataset bloodmnist
    python gradcam.py --dataset organmnist3d --fractions 0.05 1.0 --n_images 4

Rows = test images (different classes), columns = original + one heatmap per condition/fraction.
For 3D, one axial slice is shown (middle slice by default, or --slice).
Uses the seed-0 models saved by the sweep (results/models/*.pt).
Heatmaps are computed for the TRUE class, so all columns answer the same question.

Note: at 64 px input, ResNet-18's layer4 is only 2x2, so the default target is layer3 (4x4).
Heatmaps are therefore coarse; treat them as qualitative evidence only.
"""
import argparse
import os
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from medmnist import INFO

from sweep import COND_2D, COND_3D
from train import DATASETS_3D, NORM, build_model, load_split, prep, run_name


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:  # skip during torch.no_grad() passes (e.g. the app's prediction step)
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, target):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():  # Grad-CAM needs gradients even if the caller disabled them
            logits = self.model(x)
            logits.gather(1, target[:, None]).sum().backward()
        a, g = self.acts, self.grads
        w = g.mean(dim=tuple(range(2, a.ndim)), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        mode = "trilinear" if a.ndim == 5 else "bilinear"
        cam = F.interpolate(cam, size=x.shape[2:], mode=mode, align_corners=False)[:, 0]
        flat = cam.flatten(1)
        shape = (-1,) + (1,) * (cam.ndim - 1)
        cam = (cam - flat.min(1)[0].view(shape)) / (flat.max(1)[0] - flat.min(1)[0] + 1e-8).view(shape)
        return cam.detach().cpu().numpy(), logits.detach().softmax(1).cpu().numpy()


def pick_images(y, n, seed=0):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    return [int(rng.choice(np.where(y == classes[i % len(classes)])[0])) for i in range(n)]


def to_display(x_raw, scale, is3d, sl):
    x = x_raw.float().numpy() / scale
    if is3d:
        return x[0, sl], "gray"
    if x.shape[0] == 3:
        return x.transpose(1, 2, 0), None
    return x[0], "gray"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.05, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_images", type=int, default=6)
    p.add_argument("--layer", default="layer3", help="layer3 (default) or layer4")
    p.add_argument("--slice", type=int, default=None, help="3D: axial slice index (default: middle)")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./results")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    is3d = a.dataset in DATASETS_3D
    xte, yte, scale, n_cls = load_split(a.dataset, "test", a.size, a.data_root)
    idx = pick_images(yte.numpy(), a.n_images)
    xb_raw = xte[idx]
    target = yte[idx].to(dev)
    sl = a.slice if a.slice is not None else xb_raw.shape[2] // 2
    class_names = INFO[a.dataset]["label"]

    columns = []  # (title, cams, probs)
    for model_name, init, aug in (COND_3D if is3d else COND_2D):
        for frac in a.fractions:
            job = SimpleNamespace(dataset=a.dataset, model=model_name, init=init, aug=aug,
                                  fraction=frac, seed=a.seed)
            path = os.path.join(a.out_dir, "models", run_name(job) + ".pt")
            if not os.path.exists(path):
                print("missing (skipped):", path)
                continue
            model, norm = build_model(model_name, "scratch", n_cls)  # weights come from the checkpoint
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.to(dev).eval()
            shape = (1, 3) + (1,) * (3 if is3d else 2)
            mean = torch.tensor(NORM[norm][0], device=dev).view(shape)
            std = torch.tensor(NORM[norm][1], device=dev).view(shape)
            cam_fn = GradCAM(model, getattr(model, a.layer))
            cams, probs = cam_fn(prep(xb_raw.to(dev), scale, mean, std), target)
            short = model_name.replace("_resnet18", "").replace("resnet18_", "") + f"\n{init}" + (" +aug" if aug else "")
            columns.append((f"{short}\n{frac * 100:g}% data", cams, probs))
            del model, cam_fn
            torch.cuda.empty_cache()

    if not columns:
        raise SystemExit("No saved models found. Run the sweep first (seed 0 saves models).")

    n_rows, n_cols = len(idx), len(columns) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.7 * n_cols, 1.8 * n_rows + 0.8), squeeze=False)
    for r in range(n_rows):
        img, cmap = to_display(xb_raw[r], scale, is3d, sl)
        true_c = int(target[r])
        axes[r, 0].imshow(img, cmap=cmap)
        axes[r, 0].set_ylabel(class_names[str(true_c)][:18], fontsize=7)
        for c, (title, cams, probs) in enumerate(columns, start=1):
            cam = cams[r][sl] if is3d else cams[r]
            axes[r, c].imshow(img, cmap=cmap)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            ok = probs[r].argmax() == true_c
            axes[r, c].set_xlabel(f"p(true)={probs[r, true_c]:.2f}", fontsize=6,
                                  color="green" if ok else "red")
            if r == 0:
                axes[r, c].set_title(title, fontsize=6)
        if r == 0:
            axes[r, 0].set_title("input" + (f"\n(slice {sl})" if is3d else ""), fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Grad-CAM ({a.layer}) on {a.dataset}, seed {a.seed}", fontsize=9)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    out = f"figures/gradcam_{a.dataset}_s{a.seed}"
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out}.{ext}", dpi=200)
    print("saved", out + ".png")


if __name__ == "__main__":
    main()
