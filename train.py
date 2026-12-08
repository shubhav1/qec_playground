"""Train any model from models.py, save it, and report metrics against PyMatching.

examples:
    python train.py                                                        # RecurrentTransformer, defaults
    python train.py --model RecurrentTransformer --args dim=64 layers=2    # 2 transformer layers per round
    python train.py --model FullTransformer --args dim=64 layers=3 heads=4
    python train.py --distance 5 --rounds 5 --noise 0.004 --epochs 30

Each run saves checkpoints/<name>.pt and appends a row to results.csv.
"""
import argparse
import ast
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from generate_data import check_coords, make_circuit, sample, to_grid
from metrics import report
from models import MODELS, build, save

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="RecurrentTransformer", choices=list(MODELS))
parser.add_argument("--args", nargs="*", default=[], metavar="KEY=VALUE", help="model hyperparameters, e.g. dim=128 layers=2")
parser.add_argument("--distance", type=int, default=3)
parser.add_argument("--rounds", type=int, default=None, help="defaults to distance")
parser.add_argument("--noise-model", default="si1000", choices=["si1000", "uniform"])
parser.add_argument("--noise", type=float, default=0.004, help="training p (SI1000 threshold ~0.0045)")
parser.add_argument("--train-samples", type=int, default=1_000_000)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch", type=int, default=512)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--eval-noises", type=float, nargs="+", default=[0.001, 0.002, 0.003, 0.004, 0.005])
parser.add_argument("--test-samples", type=int, default=200_000, help="per value of p")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
parser.add_argument("--results", default="results.csv", help="CSV to append results to")
parser.add_argument("--checkpoint-dir", default="checkpoints")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", default=None, help="checkpoint name (default: built from model + settings)")
parser.add_argument("--tag", default="", help="experiment this run belongs to (results.csv column + checkpoints/<tag>/)")
args = parser.parse_args()
rounds = args.rounds or args.distance
hparams = {k: ast.literal_eval(v) for k, v in (a.split("=", 1) for a in args.args)}  # "dim=128" -> {"dim": 128}


# data
circuit = make_circuit(args.distance, rounds, args.noise, args.noise_model)
torch.manual_seed(args.seed)
flat, labels = sample(circuit, args.train_samples, seed=args.seed)  # same seed -> every model sees the same data
train_x = torch.from_numpy(to_grid(circuit, flat)).to(args.device)
train_y = torch.from_numpy(labels.astype(np.float32)).to(args.device)
_, num_steps, num_checks = train_x.shape
coords = check_coords(circuit)


# model
model = build(args.model, coords, num_steps, **hparams).to(args.device)
num_params = sum(p.numel() for p in model.parameters())
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
loss_fn = nn.BCEWithLogitsLoss()

print(f"{args.model} {hparams}  params={num_params:,}")
print(f"device={args.device}, d={args.distance}, rounds={rounds}, noise={args.noise_model} p={args.noise}, "
      f"input shape per sample = {(num_steps, num_checks)}")


# train
start = time.time()
for epoch in range(args.epochs):
    model.train()
    order = torch.randperm(args.train_samples, device=args.device)
    total = 0.0
    for i in range(0, args.train_samples, args.batch):
        idx = order[i : i + args.batch]
        loss = loss_fn(model(train_x[idx]), train_y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    print(f"epoch {epoch + 1}: loss = {total / args.train_samples:.4f}   ({(time.time() - start) / 60:.1f} min)")
train_minutes = (time.time() - start) / 60


# save weights first so a crash during evaluation doesn't lose the training run
hp_str = "_".join(f"{k}{v}" for k, v in hparams.items())
name = args.name or "_".join(filter(None, [args.model, hp_str, f"d{args.distance}r{rounds}", f"{args.noise_model}p{args.noise}"]))
folder = os.path.join(args.checkpoint_dir, args.tag)
os.makedirs(folder, exist_ok=True)
path = os.path.join(folder, f"{name}.pt")
save(path, model, hparams, distance=args.distance, rounds=rounds, noise=args.noise, noise_model=args.noise_model,
     coords=coords, num_checks=num_checks, num_steps=num_steps, epochs=args.epochs, train_samples=args.train_samples,
     batch=args.batch, lr=args.lr, seed=args.seed)
print(f"Saved model to {path}  (re-test any time with: python evaluate.py {path})")


# compare with PyMatching: LER (total + per round) vs p, throughput, latency
results = report(model, args.distance, rounds, args.eval_noises, args.test_samples, args.device, args.noise_model)


# one row per (run, p) in results.csv, so runs are easy to compare later
new_file = not os.path.exists(args.results)
with open(args.results, "a", newline="") as f:
    writer = None
    for row in results["ler"]:
        row = dict(tag=args.tag, name=name, model=args.model, hparams=str(hparams), params=num_params, distance=args.distance,
                   rounds=rounds, noise_model=args.noise_model, train_p=args.noise, epochs=args.epochs,
                   train_samples=args.train_samples, final_loss=round(total / args.train_samples, 5),
                   train_minutes=round(train_minutes, 1), device=args.device, **row, **results["speed"])
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
        writer.writerow(row)
print(f"Appended results to {args.results}")
