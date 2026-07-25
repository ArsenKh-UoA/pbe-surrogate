"""Reproduce the four reference crystallization cases and compare yields.

    python scripts/reproduce_cases.py

Prints Python vs reference yields side by side and writes docs/four_cases.png.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pbe_surrogate.config import ModelConfig, Operating
from pbe_surrogate.solver import solve, seed_csd

# (label, reference yield %, Operating kwargs)
CASES = [
    ("Case 1  isothermal, size-dependent",   12.02, dict(cooling=False, size_dependent_growth=True)),
    ("Case 2  cooling,    size-dependent",    14.52, dict(cooling=True,  T_final=303.15, size_dependent_growth=True)),
    ("Case 3  isothermal, size-independent",  12.02, dict(cooling=False, size_dependent_growth=False)),
    ("Case 4  cooling,    size-independent",  14.52, dict(cooling=True,  T_final=303.15, size_dependent_growth=False)),
]


def main() -> None:
    os.makedirs("docs", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    print(f"{'Case':38s} {'Python':>8s} {'Ref':>8s} {'diff':>7s}")
    print("-" * 65)
    for (label, ref_y, kw), ax in zip(CASES, axes.ravel()):
        cfg = ModelConfig(operating=Operating(**kw))
        res = solve(cfg, n_time_points=80)
        py_y = res.yield_frac * 100
        print(f"{label:38s} {py_y:7.2f}% {ref_y:7.2f}% {py_y - ref_y:+6.2f}")

        x_um = cfg.grid.centers * 1e6
        ax.plot(x_um, seed_csd(cfg), "--", color="#9ca3af", label="seed")
        ax.plot(x_um, res.final_csd(), color="#2563eb", label="final")
        ax.set_xlim(0, 150)
        ax.set_title(label.split("  ")[0] + f"  (yield {py_y:.1f}%)", fontsize=10)
        ax.set_xlabel("size [\u00b5m]"); ax.set_ylabel("f [#/m]")
        ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Four reference cases  (seed \u2192 final CSD)", fontsize=12)
    fig.tight_layout()
    fig.savefig("docs/four_cases.png", dpi=130, bbox_inches="tight")
    print("\nwrote docs/four_cases.png")
    print("\nNote: size-dependence barely moves the yield, matching the reference\n"
          "study. The cooling over-prediction is the linear-solubility\n"
          "simplification documented in config.py.")


if __name__ == "__main__":
    main()
