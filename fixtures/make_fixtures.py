# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "numpy", "faiss-cpu"]
# ///
"""Train the Python e-means reference on seeded data and save fixtures."""

import json
import pathlib
import sys

import numpy as np
import torch

root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "reference" / "faiss" / "contrib"))

from e_means.base import _epoch_rows, _epoch_seed, _resolve_batch_law, _resolve_recipe, _scheduled_alpha
from e_means.e_means_torch import Emeans

out = root / "fixtures"


def blobs(n, d, centers, seed, spherical):
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(centers, d)).astype("float32") * 3
    labels = rng.integers(0, centers, n)
    x = means[labels] + rng.normal(size=(n, d)).astype("float32")
    if spherical:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype("float32")


def schedule(n, d, k, nepochs, law):
    law, _ = _resolve_batch_law(law, d)
    batch, alpha0 = _resolve_recipe(n, k, nepochs, law, None, None)
    steps = [(rows + batch - 1) // batch for rows in _epoch_rows(n, nepochs)]
    total = sum(steps)
    return {
        "n": n, "d": d, "k": k, "nepochs": nepochs, "law": law,
        "batch": batch, "alpha0": alpha0,
        "epoch_rows": _epoch_rows(n, nepochs), "epoch_steps": steps,
        "alphas": [_scheduled_alpha(alpha0, s, total) for s in range(total)],
        "epoch_seeds": [_epoch_seed(42, e) for e in range(len(steps))],
    }


schedules = [schedule(n, d, k, t, law)
             for n, d, k, t, law in [
                 (20000, 64, 50, 5, "auto"), (20000, 8, 50, 5, "auto"),
                 (30393, 1024, 50, 5, "auto"), (200000, 64, 500, 5, "auto"),
                 (1000000, 1024, 1000, 5, "auto"), (100000, 32, 200, 1.4, "throughput"),
                 (5000, 16, 10, 3, "quality"), (1000, 4, 100, 0.5, "auto"),
             ]]
(out / "schedules.json").write_text(json.dumps(schedules))

runs = []
for name, n, d, k, spherical, nepochs in [
    ("sph_small", 8000, 32, 40, True, 5),
    ("l2_small", 8000, 32, 40, False, 5),
    ("l2_lowd", 8000, 8, 50, False, 5),
]:
    x = blobs(n, d, 20, 7, spherical)
    model = Emeans(d, k, nepochs=nepochs, seed=42, spherical=spherical, closing_handover=False)
    centroids, labels = model.train(torch.from_numpy(x))
    dist, assign = model.assign(torch.from_numpy(x))
    runs.append({
        "name": name, "n": n, "d": d, "k": k, "spherical": spherical, "nepochs": nepochs,
        "obj": [float(v) for v in model.obj], "n_splits": int(model.n_splits),
        "batch": model.recipe["batch_size"], "alpha0": model.recipe["alpha0"],
    })
    np.save(out / f"{name}_x.npy", x)
    np.save(out / f"{name}_centroids.npy", centroids.numpy())
    np.save(out / f"{name}_labels.npy", labels.numpy())
    final = float(((x - centroids.numpy()[assign.numpy()]) ** 2).sum()) if not spherical else float((2 - 2 * dist.double()).sum())
    runs[-1]["final_objective"] = final
    print(name, runs[-1])
(out / "runs.json").write_text(json.dumps(runs, indent=1))
