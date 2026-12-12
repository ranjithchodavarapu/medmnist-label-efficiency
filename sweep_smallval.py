"""
Extra experiment: realistic small validation set.
The validation set is reduced by the same fraction as the training set
(e.g. 1% of the training data -> 1% of the validation data, at least 2 images per class).
Results go to results_smallval/ so the main results are not touched.

    python sweep_smallval.py --dry_run
    python sweep_smallval.py --workers 4
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from sweep import jobs
from train import run_name


def run(job, args):
    name = run_name(job)
    if os.path.exists(os.path.join(args.out_dir, name + ".json")):
        return name, "skipped (done)"
    cmd = [sys.executable, "train.py", "--dataset", job.dataset, "--model", job.model,
           "--init", job.init, "--aug", str(job.aug), "--fraction", str(job.fraction),
           "--seed", str(job.seed), "--size", str(args.size),
           "--val_fraction", str(job.fraction),
           "--data_root", args.data_root, "--out_dir", args.out_dir]
    with open(os.path.join("logs_smallval", name + ".log"), "w") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return name, "ok" if r.returncode == 0 else f"FAILED (see logs_smallval/{name}.log)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="./results_smallval")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    todo = [j for j in jobs() if j.fraction in args.fractions]
    print(f"{len(todo)} runs")
    if args.dry_run:
        return
    os.makedirs("logs_smallval", exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, j, args) for j in todo]
        for i, f in enumerate(as_completed(futures), 1):
            name, status = f.result()
            print(f"[{i}/{len(todo)}] {name}: {status}", flush=True)


if __name__ == "__main__":
    main()
