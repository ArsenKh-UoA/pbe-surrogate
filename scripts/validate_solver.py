"""Validate the PBE solver and save a figure.

    python scripts/validate_solver.py

Writes docs/solver_validation.png: the crystal size distribution growing from
the seed, and the liquid-phase mass depleting, for the isothermal
size-dependent case.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pbe_surrogate.config import ModelConfig, Operating
from pbe_surrogate.solver import solve, seed_csd


def main() -> None:
    os.makedirs("docs", exist_ok=True)
    cfg = ModelConfig()
    res = solve(cfg, n_time_points=80)
    x_um = cfg.grid.centers * 1e6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(x_um, seed_csd(cfg), "--", color="#6b7280", label="seed")
    ax1.plot(x_um, res.final_csd(), color="#2563eb", label="final")
    ax1.set_xlim(0, 150)
    ax1.set_xlabel("crystal size  [\u00b5m]")
    ax1.set_ylabel("number density  f  [#/m]")
    ax1.set_title(f"CSD  \u2014  yield {res.yield_frac*100:.1f}%, "
                  f"mean {res.mean_size*1e6:.0f} \u00b5m")
    ax1.legend(frameon=False)

    ax2.plot(res.t / 3600.0, res.m_liquid * 1e3, color="#059669")
    ax2.set_xlabel("time  [h]")
    ax2.set_ylabel("preferred enantiomer in liquid  [g]")
    ax2.set_title("Liquid-phase mass evolution")

    fig.suptitle("PBE solver validation \u2014 isothermal, size-dependent growth",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig("docs/solver_validation.png", dpi=130, bbox_inches="tight")
    print("wrote docs/solver_validation.png")
    print(f"yield={res.yield_frac*100:.2f}%  mean_size={res.mean_size*1e6:.1f}um")


if __name__ == "__main__":
    main()
