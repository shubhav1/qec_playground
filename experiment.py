"""Architecture comparison: same data, same training budget, ~40-60k parameters each, d=5 SI1000.

    python experiment.py --dry-run          # print the commands, run nothing
    python experiment.py --quick            # tiny d=3 version of every run (~5 min), to check everything works
    python experiment.py                    # the real thing (~5.5 h on an M3 Pro, much faster on a rented GPU)
    python experiment.py --only Local       # just the runs whose label contains "Local"
    python summarize.py arch_v1             # table + plots once runs have finished
    modal run modal_app.py                  # same runs, all in parallel on Modal GPUs (see modal_app.py)

Resumable: runs already in results.csv under this tag are skipped, so you can stop it and restart it.
Every run trains on the same samples (same seed) and is tested on the same syndromes (metrics.TEST_SEED).
"""
import argparse
import csv
import os
import subprocess
import sys

TAG = "arch_v1"

COMMON = ["--distance", "5", "--noise", "0.004", "--train-samples", "1000000", "--epochs", "10",
          "--batch", "512", "--lr", "1e-3", "--test-samples", "200000"]
QUICK = ["--distance", "3", "--noise", "0.004", "--train-samples", "20000", "--epochs", "1",
         "--test-samples", "20000", "--eval-noises", "0.002", "0.004"]

# label: (model, hyperparameters).  Params are for d=5.
RUNS = {
    # no attention
    "MLP":               ("MLP", "hidden=128 layers=3"),                          # 52k  no space/time structure
    "CNN3D":             ("CNN3D", "dim=32 layers=3"),                            # 58k  local + translation invariant
    # attention: who attends to whom
    "Recurrent":         ("RecurrentTransformer", "dim=48 layers=2"),             # 42k  space attention, time via recurrence
    "Full":              ("FullTransformer", "dim=48 layers=2"),                  # 42k  everything attends to everything
    "Local_r1_t1":       ("LocalTransformer", "dim=48 layers=2 radius=1 time_window=1"),    # 42k  4 nearest checks
    "Local_r1.5_t1":     ("LocalTransformer", "dim=48 layers=2 radius=1.5 time_window=1"),  # 42k  + diagonals
    "Local_r3_t2":       ("LocalTransformer", "dim=48 layers=2 radius=3 time_window=2"),    # 42k  wider window
    "Biased":            ("BiasedTransformer", "dim=48 layers=2"),                # 50k  full + learned (dx,dy,dt) bias
    "Factorized":        ("FactorizedTransformer", "dim=48 layers=1"),            # 42k  space then time
}

def todo(quick=False, only=""):
    """(tag, [(label, train.py arguments), ...]) for runs not yet in results.csv. Shared with modal_app.py."""
    tag = TAG + ("_quick" if quick else "")
    done = set()
    if os.path.exists("results.csv"):
        done = {r["name"] for r in csv.DictReader(open("results.csv")) if r.get("tag") == tag}
    runs = []
    for label, (model, hparams) in RUNS.items():
        if only not in label:
            continue
        if label in done:
            print(f"skip {label} (already in results.csv under tag {tag})")
            continue
        runs.append((label, ["--model", model, "--args", *hparams.split(), *(QUICK if quick else COMMON),
                             "--tag", tag, "--name", label]))
    return tag, runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only", default="", help="only runs whose label contains this text")
    args = parser.parse_args()

    tag, runs = todo(args.quick, args.only)
    for label, train_args in runs:
        print(f"\n######## {label}: train.py {' '.join(train_args)}", flush=True)
        if not args.dry_run:
            subprocess.run([sys.executable, "train.py", *train_args], check=True)
    print(f"\nDone. Summarize with: python summarize.py {tag}")
