"""
Tests that lock in the solver's physical correctness.

Mass conservation is the headline check: if the crystal mass gained does not
equal the solute lost from the liquid, the model is wrong regardless of how
plausible the distributions look.
"""
from __future__ import annotations
import numpy as np
import pytest

from pbe_surrogate.config import ModelConfig, Operating, Seed
from pbe_surrogate.solver import solve, seed_csd, van_leer


def test_seed_mass_reconstructed():
    """The log-normal seed must integrate back to the requested seed mass."""
    cfg = ModelConfig()
    x, dx = cfg.grid.centers, cfg.grid.dx
    mass = cfg.solid.kv * cfg.solid.rho_s * np.sum(seed_csd(cfg) * x**3) * dx
    assert mass == pytest.approx(cfg.seed.mass, rel=1e-3)


def test_mass_conservation():
    """Crystal mass gained (3rd moment) must equal solute lost from the liquid."""
    cfg = ModelConfig()
    res = solve(cfg, n_time_points=60)
    x, dx = cfg.grid.centers, cfg.grid.dx
    kv, rho = cfg.solid.kv, cfg.solid.rho_s
    mu3_0 = np.sum(seed_csd(cfg) * x**3) * dx
    mu3_f = np.sum(res.final_csd() * x**3) * dx
    solid_gained = kv * rho * (mu3_f - mu3_0)
    liquid_lost = res.m_liquid[0] - res.m_liquid[-1]
    assert solid_gained == pytest.approx(liquid_lost, rel=1e-2)


def test_isothermal_yield_matches_reference():
    """Isothermal, size-dependent case: yield near the reference value of 12%."""
    res = solve(ModelConfig(), n_time_points=80)
    assert 0.10 < res.yield_frac < 0.16


def test_cooling_increases_yield():
    """Cooling should recover more solid than the isothermal run."""
    iso = solve(ModelConfig(operating=Operating(cooling=False)), n_time_points=60)
    cool = solve(ModelConfig(operating=Operating(
        cooling=True, T_final=303.15)), n_time_points=60)
    assert cool.yield_frac > iso.yield_frac


def test_more_seed_reaches_yield_not_less():
    """Yield should not decrease when seed mass increases (monotone sanity)."""
    low = solve(ModelConfig(seed=Seed(mass=1.0e-3)), n_time_points=60)
    high = solve(ModelConfig(seed=Seed(mass=3.0e-3)), n_time_points=60)
    assert high.yield_frac >= low.yield_frac - 0.02


def test_van_leer_limiter_bounds():
    """van Leer limiter is 0 for r<=0 and stays in the TVD region [0, 2]."""
    r = np.array([-2.0, -0.1, 0.0, 0.5, 1.0, 5.0, 1e6])
    phi = van_leer(r)
    assert np.all(phi >= 0.0) and np.all(phi <= 2.0 + 1e-9)
    assert phi[0] == 0.0 and phi[1] == 0.0 and phi[2] == 0.0
