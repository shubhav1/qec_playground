"""Compare all runs of one experiment: a table in the terminal plus plots in figures/<tag>_*.png.

    python summarize.py arch_v1
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else "arch_v1"
rows = [r for r in csv.DictReader(open("results.csv")) if r.get("tag") == tag]
if not rows:
    sys.exit(f"No rows with tag {tag!r} in results.csv")

runs = defaultdict(list)  # name -> rows sorted by p (last run wins if a name was repeated)
for r in rows:
    runs[r["name"]] = [x for x in runs[r["name"]] if x["p"] != r["p"]] + [r]
for name in runs:
    runs[name].sort(key=lambda r: float(r["p"]))
f = float
train_p = f(rows[0]["train_p"])
ps = [f(r["p"]) for r in next(iter(runs.values()))]


def at(name, p):
    return next(r for r in runs[name] if f(r["p"]) == p)


# ---------- table ----------
order = sorted(runs, key=lambda n: f(at(n, train_p)["nn_ler"]) if train_p in ps else 0)
print(f"\n{tag}: d={rows[0]['distance']}, rounds={rows[0]['rounds']}, {rows[0]['noise_model']}, trained at p={train_p}, "
      f"{rows[0]['train_samples']} samples x {rows[0]['epochs']} epochs")
print("Cells = NN LER / PyMatching LER  (< 1 means the network beats PyMatching)\n")
head = f"{'run':<16}{'params':>8}{'train min':>10}{'loss':>8}" + "".join(f"{'p=' + str(p):>9}" for p in ps) + \
       f"{'latency us':>12}{'samples/s':>11}"
print(head + "\n" + "-" * len(head))
for n in order:
    r0 = runs[n][0]
    ratios = "".join(f"{f(r['nn_ler']) / max(f(r['pm_ler']), 1e-12):>9.2f}" for r in runs[n])
    print(f"{n:<16}{int(r0['params']):>8,}{f(r0['train_minutes']):>10.1f}{f(r0['final_loss']):>8.4f}{ratios}"
          f"{f(r0['nn_latency_us']):>12.0f}{int(r0['nn_samples_per_s']):>11,}")
pm = runs[order[0]]
print(f"{'PyMatching LER':<42}" + "".join(f"{f(r['pm_ler']):>9.5f}" for r in pm) +
      f"{f(pm[0]['pm_latency_us']):>12.0f}{int(pm[0]['pm_samples_per_s']):>11,}")


# ---------- plots ----------
BLUE, GRAY, INK, MUTED, GRID = "#2a78d6", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
os.makedirs("figures", exist_ok=True)

# 1. LER vs p, one small panel per run, PyMatching as the gray reference in every panel
cols = 3
nrows = -(-len(order) // cols)
fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 2.6 * nrows), sharex=True, sharey=True, squeeze=False)
for ax, n in zip(axes.flat, order):
    x = [f(r["p"]) for r in runs[n]]
    ax.errorbar(x, [f(r["pm_ler"]) for r in runs[n]], yerr=[f(r["pm_err"]) for r in runs[n]],
                color=GRAY, lw=2, ls="--", marker="o", ms=4, label="PyMatching")
    ax.errorbar(x, [f(r["nn_ler"]) for r in runs[n]], yerr=[f(r["nn_err"]) for r in runs[n]],
                color=BLUE, lw=2, marker="o", ms=4, label="Network")
    ax.set_yscale("log")
    ax.set_title(f"{n}  ({int(runs[n][0]['params']) / 1000:.0f}k params)", fontsize=9, color=INK, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.axvline(train_p, color=GRID, lw=1)
for ax in axes.flat[len(order):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("physical error rate p")
for ax in axes[:, 0]:
    ax.set_ylabel("logical error rate")
axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=MUTED)
fig.suptitle(f"{tag}: logical error rate vs p (gray line = training p)", x=0.01, ha="left", color=INK)
fig.tight_layout()
fig.savefig(f"figures/{tag}_ler_vs_p.png", dpi=150)

# 2. accuracy vs latency at the training p: one dot per run, labelled
if train_p in ps:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    pts = sorted(((f(at(n, train_p)["nn_latency_us"]), f(at(n, train_p)["nn_ler"]) / f(at(n, train_p)["pm_ler"]), n)
                  for n in order))
    for i, (x, y, n) in enumerate(pts):  # labels alternate above/below so neighbouring points don't collide
        ax.scatter(x, y, s=40, color=BLUE, edgecolor="#fcfcfb", linewidth=2, zorder=3)
        ax.annotate(n, (x, y), xytext=(0, 8 if i % 2 == 0 else -14), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    ax.axhline(1, color=GRAY, ls="--", lw=1.5)
    ax.text(0.99, 1, "PyMatching", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.margins(y=0.15)
    ax.set_xlabel("latency per sample, batch size 1 (µs, log scale)")
    ax.set_ylabel("network LER / PyMatching LER  (lower is better)")
    ax.set_title(f"{tag}: accuracy vs latency at p={train_p}", loc="left", fontsize=10, color=INK)
    ax.grid(True, color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(f"figures/{tag}_accuracy_vs_latency.png", dpi=150)

print(f"\nPlots: figures/{tag}_ler_vs_p.png, figures/{tag}_accuracy_vs_latency.png")
