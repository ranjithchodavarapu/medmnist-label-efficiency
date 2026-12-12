"""
Run the full grid. Resumable: finished runs (results/*.json) are skipped.

    python sweep.py --dry_run            # show how many runs
    python sweep.py --workers 4          # run everything, 4 jobs at once on the GPU
    python sweep.py --only bloodmnist    # run only names containing this text
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

from train import run_name

D2 = ["pathmnist", "octmnist", "tissuemnist", "bloodmnist"]
D3 = ["vesselmnist3d", "synapsemnist3d", "organmnist3d"]
FRACTIONS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
SEEDS = [0, 1, 2]

# (model, init, aug)
COND_2D = [
    ("resnet18_2d", "scratch", 0),
    ("resnet18_2d", "pretrained", 0),
    ("resnet18_2d", "pretrained", 1),
]
COND_3D = [
    ("r3d18", "scratch", 0),
    ("r3d18", "pretrained", 0),             # Kinetics-400 video pretraining
    ("inflated_resnet18", "scratch", 0),
    ("inflated_resnet18", "pretrained", 0),  # ImageNet 2D weights inflated to 3D
    ("inflated_resnet18", "pretrained", 1),
]


def jobs():
    for ds in D2 + D3:
        conds = COND_3D if ds in D3 else COND_2D
        for (model, init, aug), frac, seed in itertools.product(conds, FRACTIONS, SEEDS):
            yield SimpleNamespace(dataset=ds, model=model, init=init, aug=aug, fraction=frac, seed=seed)


def prefetch(root, size):
    """Download data and weights once, so parallel jobs don't download the same file at the same time."""
    import medmnist
    import torchvision
    from medmnist import INFO
    os.makedirs(root, exist_ok=True)
    for ds in D2 + D3:
        cls = getattr(medmnist, INFO[ds]["python_class"])
        for split in ["train", "val", "test"]:
            cls(split=split, download=True, size=size, root=root)
    torchvision.models.resnet18(weights="IMAGENET1K_V1")
    torchvision.models.video.r3d_18(weights="KINETICS400_V1")


def run(job, args):
    name = run_name(job)
    if os.path.exists(os.path.join(args.out_dir, name + ".json")):
        return name, "skipped (done)"
    cmd = [sys.executable, "train.py", "--dataset", job.dataset, "--model", job.model,
           "--init", job.init, "--aug", str(job.aug), "--fraction", str(job.fraction),
           "--seed", str(job.seed), "--size", str(args.size),
           # Grad-CAM only needs seed 0 at 5% and 100% -> saves disk space
           "--save_model", "1" if (job.seed == 0 and job.fraction in (0.05, 1.0)) else "0",
           "--data_root", args.data_root, "--out_dir", args.out_dir]
    with open(os.path.join("logs", name + ".log"), "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return name, "ok" if r.returncode == 0 else f"FAILED (see logs/{name}.log)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--only", default="")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./results")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    todo = [j for j in jobs() if args.only in run_name(j)]
    print(f"{len(todo)} runs")
    if args.dry_run:
        return
    os.makedirs("logs", exist_ok=True)
    prefetch(args.data_root, args.size)

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, j, args) for j in todo]
        for i, f in enumerate(as_completed(futures), 1):
            name, status = f.result()
            print(f"[{i}/{len(todo)}] {name}: {status}", flush=True)


if __name__ == "__main__":
    main()
