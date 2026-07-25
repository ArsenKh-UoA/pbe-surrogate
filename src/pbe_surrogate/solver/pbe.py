"""
High-resolution finite-volume solver for the 1-D population balance equation
(PBE) of batch preferential crystallization.

Python port of the MATLAB solver from the author's undergraduate dissertation
(*Separation of enantiomorphs using crystallization processes*, University of
Aberdeen, 2022), reproducing the same numerical scheme:

    * PBE:   df/dt + d(G f)/dx = 0
    * finite-volume discretization with a van Leer flux limiter
    * coupled liquid-phase mass balance
    * explicit Runge-Kutta time integration (scipy ``solve_ivp``, RK45)

Faithful to the original model:
    - the finite-volume discretization and van Leer limiter
    - size-dependent and size-independent growth kinetics
    - secondary nucleation entering as the inlet boundary flux
    - isothermal and exponential-cooling temperature profiles

Deliberately simplified (see ``config.py``):
    - single (preferred) enantiomer; the counter enantiomer and primary
      nucleation with the induction-time sigmoid are not modelled
    - linear, temperature-only solubility (quadratic cross-term dropped)

These simplifications account for the residual difference against the reference
yields; see the validation table in the README.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from ..config import ModelConfig


def van_leer(r: np.ndarray) -> np.ndarray:
    """van Leer flux limiter phi(r) = (r + |r|) / (1 + |r|), eqn 24.

    Returns 0 where r <= 0 (near extrema/discontinuities, fall back to the
    low-order, non-oscillatory scheme).
    """
    r = np.where(np.isfinite(r), r, 0.0)
    return (r + np.abs(r)) / (1.0 + np.abs(r))


def seed_csd(cfg: ModelConfig) -> np.ndarray:
    """Initial log-normal seed number density on the grid, eqn 5.

    Normalised so that the seed's third moment reproduces the requested seed
    mass: m_seed = kv * rho_s * integral(x^3 f dx).
    """
    x = cfg.grid.centers
    s = cfg.seed
    shape = (1.0 / (np.sqrt(2 * np.pi) * s.sigma_ln * x)) * np.exp(
        -0.5 * (np.log(x / s.mean_size) / s.sigma_ln) ** 2
    )
    # scale so the seed mass matches (A_seed in eqn 6)
    mu3 = np.sum(shape * x**3) * cfg.grid.dx
    A = s.mass / (cfg.solid.kv * cfg.solid.rho_s * mu3)
    return A * shape


@dataclass
class SolveResult:
    t: np.ndarray            # (n_t,) time points [s]
    x: np.ndarray            # (n_cells,) crystal sizes [m]
    f: np.ndarray            # (n_t, n_cells) number density over time
    m_liquid: np.ndarray     # (n_t,) preferred-enantiomer liquid mass [kg]
    yield_frac: float        # final yield [-] (recovered solid / initial solute)
    mean_size: float         # final number-mean crystal size [m]

    def final_csd(self) -> np.ndarray:
        return self.f[-1]


def _growth(cfg: ModelConfig, x: np.ndarray, supersat: float, T: float) -> np.ndarray:
    """Size-resolved growth rate G(x), eqn 12 (size-dep) or eqn 19 (size-indep).

    IMPORTANT SIGN CONVENTION: the dissertation *typesets* eqn 12 as
    G = kg (S-1)^g / (1+aASL x)^gamma (a division), but this is a transcription
    slip. Both the original MATLAB (PrefCryst.m) and the primary source
    -- Majumder & Nagy, Pharmaceutics 2017, 9(4):55, Eq. 16 -- *multiply* by
    (1+aASL x)^gamma. With gamma = -0.4 the multiplied form makes growth
    DECREASE with size, which the source presents as an empirical correlation
    fitted to the DL-threonine system (not a first-principles law). We follow
    the source and the MATLAB, i.e. multiply.
    """
    k = cfg.kinetics.kg(T)
    base = k * supersat ** cfg.kinetics.g
    if cfg.operating.size_dependent_growth:
        return base * (1.0 + cfg.kinetics.aASL * x) ** cfg.kinetics.gamma
    return np.full_like(x, base)


def _rhs(t: float, y: np.ndarray, cfg: ModelConfig,
         x: np.ndarray, x_edges: np.ndarray, dx: float) -> np.ndarray:
    """Right-hand side of the semi-discretized system: d[f, m_L]/dt."""
    n = x.size
    f = y[:n]
    m_L = y[n]

    T = cfg.operating.temperature(t)

    # --- supersaturation ---
    w_L = m_L / (m_L + cfg.operating.m_water)          # mass fraction (simplified)
    w_eq = cfg.kinetics.w_eq(T)
    S = w_L / w_eq
    supersat = max(S - 1.0, 0.0)

    # --- growth at cell centres and cell edges ---
    G_c = _growth(cfg, x, supersat, T)
    G_e = _growth(cfg, x_edges, supersat, T)           # (n+1,) growth at edges

    # --- secondary nucleation -> inlet number flux (eqn 14) ---
    mu3 = np.sum(f * x**3) * dx
    if supersat > 0.0 and mu3 > 0.0:
        B_sec = cfg.kinetics.kb_sec(T) * supersat ** cfg.kinetics.b_sec * mu3 ** cfg.kinetics.n_mu3
    else:
        B_sec = 0.0

    # --- van Leer reconstruction of f at interior edges (growth advects to larger x, G>0) ---
    # face k (k = 1 .. n-1) sits between cell k-1 and cell k; upwind cell is k-1.
    f_face = np.empty(n + 1)
    f_face[0] = 0.0            # inlet handled via B_sec below (number flux, not f)
    f_face[n] = f[n - 1]       # outflow, first order (eqn 30)

    # r ratio of consecutive gradients (eqn 23), for faces 2..n-1 we have a full stencil
    denom = np.diff(f)                       # f[k] - f[k-1], length n-1
    eps = 1e-30
    # r for face between cell k-1,k uses (f[k-1]-f[k-2]) / (f[k]-f[k-1])
    r = np.zeros(n - 1)
    r[1:] = (denom[:-1] + eps) / (denom[1:] + eps)
    phi = van_leer(r)
    # reconstructed face value from upwind cell k-1
    f_face[1:n] = f[:-1] + 0.5 * phi * (f[1:] - f[:-1])
    f_face[1] = f[0]          # first interior face: first-order (no left stencil)

    # --- number fluxes F = G * f at faces ---
    flux = G_e * f_face
    flux[0] = B_sec           # inlet boundary condition G*f|_x0 = B (eqn 26)

    # --- df/dt from flux divergence (eqn 21) ---
    df_dt = -(flux[1:] - flux[:-1]) / dx

    # --- liquid mass balance (eqn 7): mass leaving liquid = growth onto crystals ---
    dm_L_dt = -3.0 * cfg.solid.kv * cfg.solid.rho_s * np.sum(x**2 * G_c * f * dx)

    out = np.empty(n + 1)
    out[:n] = df_dt
    out[n] = dm_L_dt
    return out


def solve(cfg: ModelConfig, n_time_points: int = 100) -> SolveResult:
    """Integrate the coupled PBE + mass balance over the batch.

    Returns a SolveResult with the CSD time-history and summary metrics.
    """
    x = cfg.grid.centers
    x_edges = cfg.grid.edges
    dx = cfg.grid.dx
    n = x.size

    f0 = seed_csd(cfg)
    m_L0 = cfg.operating.m_racemate
    y0 = np.concatenate([f0, [m_L0]])

    t_eval = np.linspace(0.0, cfg.operating.batch_time, n_time_points)
    sol = solve_ivp(
        _rhs, (0.0, cfg.operating.batch_time), y0,
        method="RK45", t_eval=t_eval, args=(cfg, x, x_edges, dx),
        rtol=1e-6, atol=1e-8, max_step=cfg.operating.batch_time / 200,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    f_hist = sol.y[:n].T                      # (n_t, n_cells)
    m_L_hist = sol.y[n]                       # (n_t,)

    # yield = recovered solute fraction (eqn 32, ees ~ 1 for single population)
    m_recovered = m_L0 - m_L_hist[-1]
    yield_frac = m_recovered / cfg.operating.m_racemate

    f_final = f_hist[-1]
    total_number = np.sum(f_final) * dx
    mean_size = (np.sum(f_final * x) * dx / total_number) if total_number > 0 else 0.0

    return SolveResult(
        t=sol.t, x=x, f=f_hist, m_liquid=m_L_hist,
        yield_frac=float(yield_frac), mean_size=float(mean_size),
    )
