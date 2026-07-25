"""
Generate a training set for the surrogate from the physics solver.

Each sample is one crystallization run: a vector of operating conditions mapped
to the final crystal size distribution. The finite-volume solver acts as the
ground-truth generator; the network then learns the conditions -> CSD map
directly, so inference skips the PDE integration entirely.

    python -m pbe_surrogate.data.generate --n 1500 --out data/dataset.npz
"""
from __future__ import annotations
import argparse
import numpy as np

from ..config import ModelConfig, Operating
from ..solver import solve

# Input features the surrogate receives. This list and the vector built in
# `sample_to_inputs` must stay in lockstep; `tests/test_data.py` enforces it.
#
# Note the initial temperature is deliberately absent: it is held at 309.15 K in
# every run, so as a model input it carries no information (and a zero-variance
# feature is actively harmful -- see docs/DEBUGGING_LOG.md).
INPUT_FEATURES = ["T_final_K", "size_dependent", "seed_mass_g", "seed_mean_um", "seed_sigma_ln"]


def sample_to_inputs(op: Operating, seed_mass_g: float,
                     seed_mean_um: float, seed_sigma: float) -> np.ndarray:
    """Pack one set of conditions into the model's input vector.

    The order here must match INPUT_FEATURES.
    """
    return np.array([
        op.T_final,
        1.0 if op.size_dependent_growth else 0.0,
        seed_mass_g,
        seed_mean_um,
        seed_sigma,
    ], dtype=np.float64)


def random_conditions(
    rng: np.random.Generator,
) -> tuple[Operating, float, float, float]:
    """Draw one random, physically reasonable set of operating conditions.

    The seed properties matter most: the seed dominates the shape of the final
    CSD, so holding it fixed produces a dataset with very little variation for
    the network to learn from.
    """
    T0 = 309.15                                          # 36 C, as in the reference cases
    cooling = bool(rng.integers(0, 2))
    T_final = float(rng.uniform(299.15, 309.15)) if cooling else T0
    size_dep = bool(rng.integers(0, 2))
    seed_mass_g = float(rng.uniform(1.0, 4.0))
    seed_mean_um = float(rng.uniform(15.0, 45.0))        # seed mean size
    seed_sigma = float(rng.uniform(0.20, 0.45))          # seed log-normal spread
    op = Operating(
        T_initial=T0, T_final=T_final, cooling=cooling,
        size_dependent_growth=size_dep,
    )
    return op, seed_mass_g, seed_mean_um, seed_sigma


def generate(n_samples: int, seed: int = 0, n_time_points: int = 40):
    """Generate `n_samples` (input, CSD) pairs. Returns (X, Y, x_grid, meta)."""
    from ..config import Seed
    rng = np.random.default_rng(seed)
    X, Y, yields = [], [], []
    x_grid = None
    n_fail = 0
    for i in range(n_samples):
        op, seed_mass_g, seed_mean_um, seed_sigma = random_conditions(rng)
        cfg = ModelConfig(
            operating=op,
            seed=Seed(mass=seed_mass_g * 1e-3,
                      mean_size=seed_mean_um * 1e-6,
                      sigma_ln=seed_sigma),
        )
        try:
            res = solve(cfg, n_time_points=n_time_points)
        except RuntimeError:
            n_fail += 1
            continue
        if x_grid is None:
            x_grid = res.x
        X.append(sample_to_inputs(op, seed_mass_g, seed_mean_um, seed_sigma))
        Y.append(res.final_csd())
        yields.append(res.yield_frac)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n_samples} runs done")
    print(f"generated {len(X)} samples ({n_fail} failed integrations)")
    return (np.asarray(X), np.asarray(Y), x_grid,
            {"features": INPUT_FEATURES, "yields": np.asarray(yields)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200, help="number of runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="data/dataset.npz")
    args = p.parse_args()

    X, Y, x_grid, meta = generate(args.n, seed=args.seed)
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, Y=Y, x_grid=x_grid,
                        features=np.array(meta["features"]), yields=meta["yields"])
    print(f"saved {args.out}  |  X{X.shape}  Y{Y.shape}")


if __name__ == "__main__":
    main()
