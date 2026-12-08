"""Run the experiment.py runs on Modal: one GPU per run, all in parallel.

    modal run modal_app.py --quick              # tiny d=3 version, checks the setup (~cents)
    modal run modal_app.py                      # the full arch_v1 experiment
    modal run modal_app.py --only Local         # just some runs
    python summarize.py arch_v1                 # afterwards, locally

Results come back to your laptop as they finish: rows are appended to ./results.csv and checkpoints are saved to
./checkpoints/<tag>/, exactly as if you had run experiment.py locally. Already-finished runs are skipped.

Every run is also saved on the Modal volume "qec-decoders", so nothing is lost if your laptop disconnects:
    modal volume ls qec-decoders arch_v1
    modal volume get qec-decoders arch_v1 ./from_modal
"""
import os
import subprocess

import modal

GPU = "A10G"  # cheap and plenty for ~50k-param models; try "L4" (cheaper) or "A100" (faster)

app = modal.App("qec-decoders")
volume = modal.Volume.from_name("qec-decoders", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.14.1", "stim==1.16.0", "pymatching==2.4.0", "numpy")  # same versions as .venv
    .add_local_dir(
        ".", remote_path="/root/qec",
        ignore=[".venv", ".git", "__pycache__", "checkpoints", "figures", "from_modal", "*.pt", "*.csv", "*.png", "*.md"],
    )
)


@app.function(image=image, gpu=GPU, volumes={"/data": volume}, timeout=4 * 60 * 60)
def run_one(label, tag, train_args):
    """Train + evaluate one run on a GPU. Returns (label, its results.csv text, its checkpoint bytes)."""
    results = f"/data/{tag}/results_{label}.csv"
    if os.path.exists(results):
        os.remove(results)  # a re-run replaces the old result instead of appending to it
    os.makedirs(f"/data/{tag}", exist_ok=True)
    subprocess.run(
        ["python", "train.py", *train_args, "--device", "cuda", "--results", results, "--checkpoint-dir", "/data"],
        check=True, cwd="/root/qec",
    )
    volume.commit()
    with open(results) as f, open(f"/data/{tag}/{label}.pt", "rb") as ckpt:
        return label, f.read(), ckpt.read()


@app.local_entrypoint()
def main(quick: bool = False, only: str = ""):
    from experiment import todo  # imported here: experiment.py only exists on your laptop, not in the container

    tag, runs = todo(quick, only)
    if not runs:
        print(f"Nothing to do: every run of {tag} is already in results.csv")
        return
    print(f"Launching {len(runs)} runs of {tag} on {GPU}: {', '.join(label for label, _ in runs)}")

    os.makedirs(f"checkpoints/{tag}", exist_ok=True)
    failed = []
    for out in run_one.starmap([(label, tag, args) for label, args in runs], order_outputs=False, return_exceptions=True):
        if isinstance(out, BaseException):
            failed.append(out)
            print(f"\n!!!! a run failed: {out!r}")
            continue
        label, csv_text, ckpt = out
        new_file = not os.path.exists("results.csv")
        with open("results.csv", "a") as f:
            lines = csv_text.splitlines(keepends=True)
            f.writelines(lines if new_file else lines[1:])  # skip the header if results.csv already has one
        with open(f"checkpoints/{tag}/{label}.pt", "wb") as f:
            f.write(ckpt)
        print(f"\n==== {label} done -> results.csv, checkpoints/{tag}/{label}.pt")

    print(f"\n{len(runs) - len(failed)}/{len(runs)} runs finished. Summarize with: python summarize.py {tag}")
    if failed:
        print("Re-run `modal run modal_app.py` to retry the failed ones (finished runs are skipped).")
