"""Evaluate the trained surrogate against the solver.

    python scripts/evaluate_surrogate.py

Writes docs/surrogate_vs_solver.png (predicted vs true CSDs on held-out
conditions) and prints a speed benchmark comparing one PDE solve against one
network forward pass.
"""
from __future__ import annotations
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, random_split

from pbe_surrogate.config import ModelConfig, Operating, Seed
from pbe_surrogate.models.surrogate import CSDSurrogate
from pbe_surrogate.solver import solve

DATA = "data/dataset.npz"
CKPT = "artifacts/surrogate.pt"


def features_to_config(names, row) -> ModelConfig:
    """Rebuild a ModelConfig from a feature vector by NAME (robust to which
    features are present). Any feature not in the data falls back to its default.
    """
    f = {n: float(v) for n, v in zip(names, row)}
    T0 = f.get("T_initial_K", 309.15)
    T_final = f.get("T_final_K", T0)
    op = Operating(
        T_initial=T0,
        T_final=T_final,
        cooling=(T_final < T0 - 1e-6),
        size_dependent_growth=(f.get("size_dependent", 1.0) > 0.5),
    )
    seed = Seed(
        mass=f.get("seed_mass_g", 2.0) * 1e-3,
        mean_size=f.get("seed_mean_um", 27.95) * 1e-6,
        sigma_ln=f.get("seed_sigma_ln", 0.30),
    )
    return ModelConfig(operating=op, seed=seed)


def main() -> None:
    d = np.load(DATA, allow_pickle=True)
    X = torch.tensor(d["X"], dtype=torch.float32)
    Y = torch.tensor(d["Y"], dtype=torch.float32)
    x_grid = d["x_grid"] * 1e6          # microns
    names = list(d["features"])

    # Rebuild the same held-out split used by train.py (seed 0), so the plotted
    # samples are ones the model never trained on.
    ds = TensorDataset(X, Y)
    n_val = max(1, int(0.2 * len(ds)))
    _, val_ds = random_split(ds, [len(ds) - n_val, n_val],
                             generator=torch.Generator().manual_seed(0))

    model = CSDSurrogate(n_inputs=X.shape[1], n_outputs=Y.shape[1])
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()

    # ---- overlay plot on 4 held-out samples ----
    idx = [val_ds.indices[i] for i in range(min(4, len(val_ds)))]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    with torch.no_grad():
        for k, (i, ax) in enumerate(zip(idx, axes.ravel())):
            true = Y[i].numpy()
            pred = model(X[i:i+1]).squeeze(0).numpy()
            rel = np.linalg.norm(pred - true) / np.linalg.norm(true)
            ax.plot(x_grid, true, color="#059669", lw=2, label="solver (truth)")
            ax.plot(x_grid, pred, "--", color="#dc2626", lw=2, label="surrogate")
            ax.set_xlim(0, 150)
            ax.set_title(f"held-out sample {i}  \u2014  rel-L2 {rel:.1%}", fontsize=10)
            ax.set_xlabel("size [\u00b5m]"); ax.set_ylabel("f [#/m]")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Surrogate vs solver on unseen conditions", fontsize=12)
    fig.tight_layout()
    fig.savefig("docs/surrogate_vs_solver.png", dpi=130, bbox_inches="tight")
    print("wrote docs/surrogate_vs_solver.png")

    # ---- speed benchmark ----
    # solver: time a handful of full PDE solves
    n_bench = 5
    cfgs = [features_to_config(names, X[val_ds.indices[i]].numpy()) for i in range(n_bench)]
    t0 = time.perf_counter()
    for cfg in cfgs:
        solve(cfg, n_time_points=40)
    solver_per = (time.perf_counter() - t0) / n_bench

    # surrogate: time many forward passes (they're so fast we average over lots)
    n_fwd = 1000
    xb = X[:1]
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(n_fwd):
            model(xb)
        surro_per = (time.perf_counter() - t0) / n_fwd

    print("\n--- speed benchmark (per CSD) ---")
    print(f"solver (PDE integration): {solver_per*1e3:8.1f} ms")
    print(f"surrogate (forward pass): {surro_per*1e3:8.3f} ms")
    print(f"speedup: {solver_per / surro_per:,.0f}x")


if __name__ == "__main__":
    main()
