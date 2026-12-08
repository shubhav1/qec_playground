"""Metrics for comparing a neural decoder against PyMatching: LER, LER vs p, throughput, latency."""
import time

import numpy as np
import pymatching
import torch

from generate_data import make_circuit, sample, to_grid


def sync(device):
    """Wait for queued GPU work to finish, otherwise timings only measure how fast work is *queued*."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


TEST_SEED = 123_456  # never used for training data (train.py uses --seed, default 0)


def make_matcher(circuit):
    return pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))


# ---------- LER ----------

def ler(wrong):
    """Logical error rate and its standard error, from a boolean array of mistakes."""
    rate = wrong.mean()
    return rate, np.sqrt(rate * (1 - rate) / len(wrong))


def ler_per_round(total, rounds):
    """Convert LER over the whole experiment into LER per round: total = (1 - (1 - 2*per_round)^rounds) / 2."""
    return (1 - np.clip(1 - 2 * total, 0, 1) ** (1 / rounds)) / 2


@torch.no_grad()
def nn_predict(model, grid, device, batch=8192):
    """Run the model over a (n, rounds, checks) numpy grid in batches. Returns bool predictions."""
    model.eval()
    out = []
    for i in range(0, len(grid), batch):
        x = torch.from_numpy(grid[i : i + batch]).to(device)
        out.append((model(x) > 0).cpu().numpy())
    return np.concatenate(out)


def ler_vs_p(model, distance, rounds, noises, shots, device, noise_model="si1000"):
    """LER of the model and PyMatching at each physical error rate p. Returns a list of dicts (one per p)."""
    rows = []
    for p in noises:
        circuit = make_circuit(distance, rounds, p, noise_model)
        flat, truth = sample(circuit, shots, seed=TEST_SEED)  # fixed seed: every model is tested on identical syndromes
        nn_wrong = nn_predict(model, to_grid(circuit, flat), device) != truth
        pm_wrong = make_matcher(circuit).decode_batch(flat)[:, 0].astype(bool) != truth

        nn_ler, nn_err = ler(nn_wrong)
        pm_ler, pm_err = ler(pm_wrong)
        rows.append(dict(
            p=p, shots=shots, raw_flip=truth.mean(),
            nn_ler=nn_ler, nn_err=nn_err, nn_ler_round=ler_per_round(nn_ler, rounds),
            pm_ler=pm_ler, pm_err=pm_err, pm_ler_round=ler_per_round(pm_ler, rounds),
            nn_only_wrong=int((nn_wrong & ~pm_wrong).sum()),  # disagreements, for later analysis
            pm_only_wrong=int((pm_wrong & ~nn_wrong).sum()),
        ))
    return rows


# ---------- throughput (samples per second, big batches) ----------

@torch.no_grad()
def nn_throughput(model, grid, device, batch=8192, repeats=10):
    model.eval()
    x = torch.from_numpy(grid[:batch]).to(device)
    model(x)  # warmup
    sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        model(x)
    sync(device)
    return len(x) * repeats / (time.perf_counter() - start)


def pm_throughput(matcher, flat):
    start = time.perf_counter()
    matcher.decode_batch(flat)
    return len(flat) / (time.perf_counter() - start)


# ---------- latency (one sample at a time) ----------

@torch.no_grad()
def nn_latency(model, grid, device, n=500, warmup=20):
    """Median and 99th-percentile time (microseconds) to decode one sample, including moving it to the device and back."""
    model.eval()
    times = []
    for i in range(n + warmup):
        sample_np = grid[i : i + 1]
        start = time.perf_counter()
        model(torch.from_numpy(sample_np).to(device)).cpu()  # .cpu() waits for the result
        times.append(time.perf_counter() - start)
    times = np.array(times[warmup:]) * 1e6
    return np.median(times), np.percentile(times, 99)


def pm_latency(matcher, flat, n=500):
    times = []
    for i in range(n):
        start = time.perf_counter()
        matcher.decode(flat[i])
        times.append(time.perf_counter() - start)
    times = np.array(times) * 1e6
    return np.median(times), np.percentile(times, 99)


# ---------- everything ----------

def report(model, distance, rounds, noises, shots, device, noise_model="si1000"):
    """Print all metrics. Speed is measured at the highest p (busiest syndromes)."""
    print(f"\n=== LER vs p  ({noise_model}, d={distance}, rounds={rounds}, {shots} shots each, ± = 1 std error) ===")
    print(f"{'p':>7} {'raw flip':>9} {'NN LER':>18} {'PM LER':>18} {'NN /round':>10} {'PM /round':>10} {'NN-only wrong':>14} {'PM-only wrong':>14}")
    rows = ler_vs_p(model, distance, rounds, noises, shots, device, noise_model)
    for r in rows:
        print(f"{r['p']:>7.4f} {r['raw_flip']:>9.4f} "
              f"{r['nn_ler']:>9.5f} ± {r['nn_err']:.5f} {r['pm_ler']:>9.5f} ± {r['pm_err']:.5f} "
              f"{r['nn_ler_round']:>10.5f} {r['pm_ler_round']:>10.5f} {r['nn_only_wrong']:>14} {r['pm_only_wrong']:>14}")

    circuit = make_circuit(distance, rounds, max(noises), noise_model)
    flat, _ = sample(circuit, 50_000, seed=TEST_SEED)
    grid = to_grid(circuit, flat)
    matcher = make_matcher(circuit)

    nn_tp, pm_tp = nn_throughput(model, grid, device), pm_throughput(matcher, flat)
    nn_med, nn_p99 = nn_latency(model, grid, device)
    pm_med, pm_p99 = pm_latency(matcher, flat)

    print(f"\n=== Speed (p={max(noises)}, NN on {device}, PyMatching on 1 CPU core) ===")
    print(f"{'':>12} {'samples/s':>12} {'latency median':>16} {'latency p99':>13} {'median / round':>16}")
    print(f"{'NN':>12} {nn_tp:>12,.0f} {nn_med:>13.0f} us {nn_p99:>10.0f} us {nn_med / rounds:>13.1f} us")
    print(f"{'PyMatching':>12} {pm_tp:>12,.0f} {pm_med:>13.0f} us {pm_p99:>10.0f} us {pm_med / rounds:>13.1f} us")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    speed = dict(nn_samples_per_s=round(nn_tp), pm_samples_per_s=round(pm_tp),
                 nn_latency_us=round(nn_med, 1), nn_latency_p99_us=round(nn_p99, 1),
                 pm_latency_us=round(pm_med, 1), pm_latency_p99_us=round(pm_p99, 1))
    return {"ler": rows, "speed": speed}
