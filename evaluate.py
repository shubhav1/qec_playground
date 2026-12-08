"""Test a saved model without retraining.

usage: python evaluate.py model_d5_r5_si1000_p0.004.pt
       python evaluate.py model_d5_r5_si1000_p0.004.pt --noises 0.001 0.003 0.005 --shots 1000000 --device cpu
"""
import argparse

import torch

from metrics import report
from models import load

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("--noises", type=float, nargs="+", default=[0.001, 0.002, 0.003, 0.004, 0.005])
parser.add_argument("--shots", type=int, default=200_000, help="test samples per value of p")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
args = parser.parse_args()

model, cfg = load(args.checkpoint, args.device)
print(f"Loaded {args.checkpoint}: {cfg}")
noise_model = cfg.get("noise_model", "uniform")  # checkpoints saved before SI1000 was added used uniform noise
report(model, cfg["distance"], cfg["rounds"], args.noises, args.shots, args.device, noise_model)
