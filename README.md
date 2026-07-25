# Crystallization PBE → Neural Surrogate

Predicting the crystal size distribution (CSD) of a batch preferential
crystallization process in under a millisecond, using a neural surrogate trained
on data from a first-principles population balance solver.

The physics half is a Python port of my undergraduate dissertation
(*Separation of enantiomorphs using crystallization processes*, University of
Aberdeen), where I derived and implemented a high-resolution finite-volume
scheme for the population balance equation. This project rebuilds that solver in
Python, validates it against the original results, and then learns a fast
surrogate that replaces the numerical integration entirely.

## Why

Classical process simulation is accurate but slow: every new set of operating
conditions means re-integrating a stiff system of PDEs and ODEs. A surrogate
learns the mapping `operating conditions → CSD` directly, giving near-instant
predictions for design-space exploration, with the numerical solver retained as
the ground-truth generator and validator.

## Results

A compact MLP (5 operating conditions → 750-point CSD), trained on 1,500 solver
runs, reproduces the CSD on **conditions held out from training**:

| Metric | Result |
|---|---|
| Held-out accuracy (relative L2) | ~9% aggregate, 4–7% on typical samples |
| Solver time (one CSD, PDE integration) | ~457 ms |
| Surrogate time (one CSD, forward pass) | ~0.57 ms |
| **Speedup, single prediction** | **~800×** |

![Surrogate vs solver](docs/surrogate_vs_solver.png)

The surrogate captures peak position, height, width, and the long tail across
CSD shapes spanning two orders of magnitude in both size and number density.

The residual error appears as slight high-frequency roughness: the network
predicts each of the 750 bins semi-independently and has no notion that a CSD
should be smooth. Planned remedies are a curvature penalty, a physics-informed
mass-balance term (stubbed in `models/surrogate.py`), or predicting a
lower-dimensional representation and interpolating.

## Solver validation

The solver is checked against the dissertation's own results before being
trusted as a data generator:

| Check | Result |
|---|---|
| Seed mass reconstruction | exact (2.000 g vs 2.0 g target) |
| Mass conservation (solid gained vs solute lost) | closes to **0.00%** |
| Isothermal yield | 13.6% (reference: 12.0%) |
| Cooling vs isothermal yield | cooling higher, matching the reference trend |

![Solver validation](docs/solver_validation.png)

The port was also diffed against the original MATLAB
([ArsenKh-UoA/Enantioseparation](https://github.com/ArsenKh-UoA/Enantioseparation)).
That comparison found one genuine correction and confirmed three deliberate
simplifications:

- **Corrected — size-dependent growth term.** The dissertation typesets the
  growth rate as a division by `(1 + aASL·x)^γ`, but both the original MATLAB
  and the primary source (Majumder & Nagy, *Pharmaceutics* 2017, 9(4):55,
  Eq. 16) *multiply* by it. With `γ = −0.4` these give opposite size-dependence.
  The port follows the source. This term is an empirical correlation fitted to
  DL-threonine rather than a first-principles law, so growth decreasing with
  size is a property of this system, not a general result.
- **Simplified.** The original is a full two-enantiomer model with cross-coupled
  solubility and primary nucleation via an induction-time sigmoid. This solver
  models the single preferred enantiomer with linear, temperature-only
  solubility, which accounts for the residual yield difference above.

## Layout

```
src/pbe_surrogate/
  config.py            # physical and numerical parameters
  solver/pbe.py        # finite-volume PBE solver, van Leer limiter, mass balance
  data/generate.py     # sweep operating conditions -> (inputs, CSD) dataset
  models/surrogate.py  # PyTorch MLP surrogate (log-space CSD regression)
  training/train.py    # training loop and held-out evaluation
tests/                 # physics tests and dataset lockstep tests
scripts/
  validate_solver.py     # reproduces the validation figure
  reproduce_cases.py     # four reference cases vs published yields
  evaluate_surrogate.py  # prediction-vs-truth plot and speed benchmark
docs/DEBUGGING_LOG.md  # how the model was debugged from stuck to working
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[ml,dev]"

# 1. validate the physics solver
python scripts/validate_solver.py
python scripts/reproduce_cases.py
pytest -q

# 2. generate training data from the solver (~10 min for 1500 runs)
python -m pbe_surrogate.data.generate --n 1500 --out data/dataset.npz

# 3. train the surrogate
python -m pbe_surrogate.training.train --data data/dataset.npz --lr 5e-4 --epochs 600

# 4. evaluate: prediction vs truth, and the speed benchmark
python scripts/evaluate_surrogate.py
```

The solver, tests, and validation scripts need only NumPy, SciPy, and
Matplotlib; PyTorch is required from step 3 onwards.

## How this was debugged

Getting from "the model will not train" to 9% held-out error took six
diagnostic iterations, including one hypothesis that measurement falsified. The
root cause was a constant input feature (`T_initial_K`, standard deviation
~1e-8) surviving normalization as a value of ~6103 and swamping the first layer.

[`docs/DEBUGGING_LOG.md`](docs/DEBUGGING_LOG.md) records each symptom, the
measurement used to diagnose it, and the fix — including the dead ends.

## Provenance

Physics model and finite-volume scheme adapted from my dissertation, itself
based on Majumder & Nagy (2017). This repository is my own re-implementation and
extension.

## License

MIT — see [LICENSE](LICENSE).
