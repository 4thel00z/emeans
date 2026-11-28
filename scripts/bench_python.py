# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy", "faiss-cpu"]
# ///
"""Python e-means (torch/Triton on CUDA) on the benchmark datasets: wall time and final objective."""

import argparse
import pathlib
import sys
import time

import numpy as np
import torch

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "reference" / "faiss" / "contrib"))
from e_means.e_means_torch import Emeans  # noqa: E402


def blobs(path: pathlib.Path, n: int, d: int, centers: int, seed: int = 0) -> None:
    if path.exists():
        return
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(centers, d)).astype("float32") * 3
    out = np.empty((n, d), dtype="float32")
    for begin in range(0, n, 100_000):
        end = min(begin + 100_000, n)
        labels = rng.integers(0, centers, end - begin)
        out[begin:end] = means[labels] + rng.normal(size=(end - begin, d)).astype("float32")
    np.save(path, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--synthetic", help="N:D:C, generates --data if missing")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spherical", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    path = pathlib.Path(args.data)
    if args.synthetic:
        n, d, c = (int(v) for v in args.synthetic.split(":"))
        blobs(path, n, d, c)
    x = np.load(path)
    if args.spherical:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    xt = torch.from_numpy(x).cuda()
    n, d = x.shape
    print(f"python n={n} d={d} k={args.k} epochs={args.epochs} spherical={args.spherical} gpu={torch.cuda.get_device_name()}")
    for rep in range(args.repeats):
        model = Emeans(d, args.k, nepochs=args.epochs, seed=args.seed, spherical=args.spherical)
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.train(xt)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        dist, _ = model.assign(xt)
        final = float((2 - 2 * dist.double()).sum()) if args.spherical else float(dist.double().sum())
        print(f"run={rep} train_s={elapsed:.3f} moving_objective={model.obj[-1].item():.2f} final_objective={final:.2f} "
              f"splits={model.n_splits} backend={model.recipe['assignment_backend']}")


main()
