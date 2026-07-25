"""
Physical and numerical parameters for the batch preferential crystallization model.

Kinetic parameters for DL-threonine in water, taken from the author's
dissertation (Table A1), themselves adapted from Majumder & Nagy,
*Pharmaceutics* 2017, 9(4):55.

Units are SI throughout (kg, m, s, K). Where a source value was quoted in other
units, the conversion is shown inline.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

R_GAS = 8.314  # J / (mol K)


@dataclass(frozen=True)
class Kinetics:
    """Growth, nucleation and solubility kinetics for one enantiomer.

    Each field maps to a symbol in Table A1 of the source. Grouping them in a
    frozen dataclass keeps the parameter set explicit, testable, and easy to
    sweep when generating training data.
    """
    # --- Growth: G = kg(T) * (S - 1)**g / (1 + aASL*x)**gamma   [eqn 12/13/19]
    kg_eff: float = 1.24e7        # m/s   pre-exponential growth constant
    EA_g: float = 7.55e4          # J/mol activation energy for growth
    g: float = 1.19               # growth exponent on supersaturation
    aASL: float = 2.0e4           # 1/m   size-dependent growth parameter
    gamma: float = -0.4           # size-dependent growth exponent

    # --- Secondary nucleation: Bsec = kb(T) * (S-1)**b_sec * mu3**n_mu3  [eqn 14/15]
    kb_sec_eff: float = 3.97e24   # (m^-3 s^-1) pre-exponential
    EA_b_sec: float = 6.38e4      # J/mol activation energy, secondary nucleation
    b_sec: float = 4.8            # supersaturation exponent
    n_mu3: float = 3.0258         # third-moment exponent

    # --- Solubility: w_eq(T) = a2*w^2 + a1*w + msol*T + bsol   [eqn 10]
    # Simplification: the full expression couples the two enantiomers through
    # the counter-species mass fraction. This single-population model drops the
    # quadratic cross-terms and keeps the linear, temperature-dependent part.
    a1_sol: float = -0.0780
    a2_sol: float = -0.1043
    m_sol: float = 1.2e-3         # per degC
    b_sol: float = 0.059013

    def kg(self, T: float) -> float:
        """Temperature-dependent growth rate constant (Arrhenius), eqn 13."""
        return self.kg_eff * np.exp(-self.EA_g / (R_GAS * T))

    def kb_sec(self, T: float) -> float:
        """Temperature-dependent secondary nucleation constant, eqn 15."""
        return self.kb_sec_eff * np.exp(-self.EA_b_sec / (R_GAS * T))

    def w_eq(self, T_kelvin: float) -> float:
        """Equilibrium (saturation) mass fraction at temperature T.

        Simplified linear form; see note above. T converted to degC because the
        source solubility fit is expressed in degC.
        """
        T_c = T_kelvin - 273.15
        return self.m_sol * T_c + self.b_sol


@dataclass(frozen=True)
class Seed:
    """Log-normal seed crystal size distribution, eqn 5."""
    mean_size: float = 27.95e-6   # m   (27.95 um from Table A1)
    sigma_ln: float = 0.30        # -   log-normal spread
    mass: float = 2.0e-3          # kg  (2 g seed, Table 2)


@dataclass(frozen=True)
class Solid:
    rho_s: float = 1250.0         # kg/m^3 density of solid threonine
    kv: float = 0.1222            # -     volume shape factor


@dataclass(frozen=True)
class Grid:
    """Finite-volume mesh in the crystal-size domain."""
    x_min: float = 1.0e-7         # m   smallest size (nucleation happens here)
    x_max: float = 3.0e-4         # m   largest size tracked (300 um)
    n_cells: int = 750            # grid resolution used in the source study

    @property
    def edges(self) -> np.ndarray:
        return np.linspace(self.x_min, self.x_max, self.n_cells + 1)

    @property
    def centers(self) -> np.ndarray:
        e = self.edges
        return 0.5 * (e[:-1] + e[1:])

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.n_cells


@dataclass(frozen=True)
class Operating:
    """Operating conditions for a single simulation.

    These are the knobs swept to build the surrogate's training set; each
    distinct instance yields one (input, CSD) training example.
    """
    T_initial: float = 309.15     # K  (36 degC)
    T_final: float = 309.15       # K  (set < T_initial for a cooling run)
    cooling: bool = False         # False = isothermal (Case 1/3), True = cooling (Case 2/4)
    size_dependent_growth: bool = True   # True = Case 1/2, False = Case 3/4
    batch_time: float = 8 * 3600.0       # s  (8 hours)
    # Preferred-enantiomer mass initially dissolved. The racemate is 97.48 g total
    # (Table 2); the preferred enantiomer is half of it, 48.74 g, which is exactly
    # m_R in Table 3. Getting this wrong is a classic factor-of-two crystallization
    # bug -- it sends the yield to ~57% instead of ~12%.
    m_racemate: float = 48.74e-3         # kg initial preferred-enantiomer mass in liquid
    m_water: float = 369.83e-3           # kg solvent mass (constant)

    def temperature(self, t: float) -> float:
        """Temperature profile T(t). Isothermal or exponential cooling (eqn 18)."""
        if not self.cooling:
            return self.T_initial
        span = self.T_initial - self.T_final
        return self.T_initial - span * (1.0 - np.exp(-4.0 * t / self.batch_time))


@dataclass(frozen=True)
class ModelConfig:
    kinetics: Kinetics = field(default_factory=Kinetics)
    seed: Seed = field(default_factory=Seed)
    solid: Solid = field(default_factory=Solid)
    grid: Grid = field(default_factory=Grid)
    operating: Operating = field(default_factory=Operating)
