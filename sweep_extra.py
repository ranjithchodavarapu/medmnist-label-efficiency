"""
Extra experiments. Resumable: finished runs are skipped.

  seeds3d     seeds 3 and 4 for all existing 3D conditions          -> results/          (180 runs)
  medicalnet  MedicalNet ResNet-18 (scratch, pretrained, +aug), 3D,
              all fractions, seeds 0-4                              -> results/          (270 runs)
  vit         DeiT-Small ViT (scratch, pretrained), 2D,
              all fractions, seeds 0-2                              -> results/          (144 runs)
  res128      ResNet-18 2D conditions at 128 px, 1/10/100% data,
              seeds 0-2                                             -> results_res128/   (108 runs)
  res224      ResNet-18 2D conditions at 224 px (full resolution), 1/10/100% data,
              seeds 0-2, models saved for seed 0 (for the web demo)
              datasets chosen with --res224_datasets                -> results_res224/   (27 per dataset)

    python sweep_extra.py --dry_run
    python sweep_extra.py --groups seeds3d medicalnet vit --workers 4
    python sweep_extra.py --groups res128 --workers 2     # bigger images: fewer workers
    python sweep_extra.py --groups res224 --res224_datasets bloodmnist octmnist --workers 2
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

from sweep import COND_2D, COND_3D, D2, D3, FRACTIONS
from train import run_name

VIT_ARGS = ["--lr", "1e-4", "--wd", "0.05", "--warmup", "250"]  # standard ViT fine-tuning settings


def group_jobs(group, res224_datasets=("bloodmnist", "octmnist")):
    """Yields (job, out_dir, size, extra_args)."""
    if group == "seeds3d":
        for ds, (m, init, aug), f, s in itertools.product(D3, COND_3D, FRACTIONS, [3, 4]):
            yield SimpleNamespace(dataset=ds, model=m, init=init, aug=aug, fraction=f, seed=s), "results", 64, []
    elif group == "medicalnet":
        conds = [("medicalnet_resnet18", "scratch", 0), ("medicalnet_resnet18", "pretrained", 0),
                 ("medicalnet_resnet18", "pretrained", 1)]
        for ds, (m, init, aug), f, s in itertools.product(D3, conds, FRACTIONS, range(5)):
            yield SimpleNamespace(dataset=ds, model=m, init=init, aug=aug, fraction=f, seed=s), "results", 64, []
    elif group == "vit":
        conds = [("deit_small", "scratch", 0), ("deit_small", "pretrained", 0)]
        for ds, (m, init, aug), f, s in itertools.product(D2, conds, FRACTIONS, range(3)):
            yield (SimpleNamespace(dataset=ds, model=m, init=init, aug=aug, fraction=f, seed=s),
                   "results", 64, VIT_ARGS)
    elif group == "res128":
        for ds, (m, init, aug), f, s in itertools.product(D2, COND_2D, [0.01, 0.1, 1.0], range(3)):
            yield (SimpleNamespace(dataset=ds, model=m, init=init, aug=aug, fraction=f, seed=s),
                   "results_res128", 128, [])
    elif group == "res224":
        for ds, (m, init, aug), f, s in itertools.product(res224_datasets, COND_2D, [0.01, 0.1, 1.0], range(3)):
            save = ["--save_model", "1"] if s == 0 else []
            yield (SimpleNamespace(dataset=ds, model=m, init=init, aug=aug, fraction=f, seed=s),
                   "results_res224", 224, save)
    else:
        raise ValueError(group)


def prefetch(groups, data_root, res224_datasets=()):
    """Download weights and data once, before parallel jobs start."""
    import medmnist
    from medmnist import INFO
    if "medicalnet" in groups:
        from train import get_medicalnet_weights
        print("MedicalNet weights:", get_medicalnet_weights())
    if "vit" in groups:
        import timm
        timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True)
    if "res224" in groups:
        for ds in res224_datasets:
            cls = getattr(medmnist, INFO[ds]["python_class"])
            for split in ["train", "val", "test"]:
                cls(split=split, download=True, size=224, root=data_root)
    if "res128" in groups:
        for ds in D2:
            cls = getattr(medmnist, INFO[ds]["python_class"])
            for split in ["train", "val", "test"]:
                cls(split=split, download=True, size=128, root=data_root)


def run(job, out_dir, size, extra, args):
    name = run_name(job)
    if os.path.exists(os.path.join(out_dir, name + ".json")):
        return name, "skipped (done)"
    cmd = [sys.executable, "train.py", "--dataset", job.dataset, "--model", job.model,
           "--init", job.init, "--aug", str(job.aug), "--fraction", str(job.fraction),
           "--seed", str(job.seed), "--size", str(size),
           "--data_root", args.data_root, "--out_dir", out_dir] + extra
    log_name = f"{name}_{size}px.log"
    with open(os.path.join("logs_extra", log_name), "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return f"{name} ({size}px)", "ok" if r.returncode == 0 else f"FAILED (see logs_extra/{log_name})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["seeds3d", "medicalnet", "vit", "res128"],
                   choices=["seeds3d", "medicalnet", "vit", "res128", "res224"])
    p.add_argument("--res224_datasets", nargs="+", default=["bloodmnist", "octmnist"], choices=D2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    todo = [t for g in args.groups for t in group_jobs(g, args.res224_datasets)]
    for g in args.groups:
        print(f"{g:11s} {sum(1 for _ in group_jobs(g, args.res224_datasets))} runs")
    print(f"total       {len(todo)} runs")
    if args.dry_run:
        return
    os.makedirs("logs_extra", exist_ok=True)
    for d in {t[1] for t in todo}:
        os.makedirs(d, exist_ok=True)
    prefetch(args.groups, args.data_root, args.res224_datasets)

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, *t, args) for t in todo]
        for i, f in enumerate(as_completed(futures), 1):
            name, status = f.result()
            print(f"[{i}/{len(todo)}] {name}: {status}", flush=True)


if __name__ == "__main__":
    main()
