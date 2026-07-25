# Debugging Log

A record of what broke, how it was diagnosed, and what fixed it — kept because
the reasoning is more transferable than the result, and because "the model will
not train" is a common enough problem that a worked example of getting from
stuck to working is worth preserving.

Running theme: **every fix was preceded by a measurement.** Where a hypothesis
turned out to be wrong, it was falsified by data and abandoned.

---

## 1. Solver: yield 4.7× too high

**Symptom.** The first run of the ported solver gave a 56.8% yield against the
reference value of 12.02%.

**Diagnosis.** Tracing the mass balance by hand: the initial dissolved mass had
been set to the full racemate (97.48 g), but the *preferred enantiomer* is half
of it — 48.74 g, which is exactly the reference `m_R`.

**Fix.** Corrected the initial mass. The yield dropped to 13.6%, within
1.6 points of the reference.

**Lesson.** A classic factor-of-two domain bug, only visible because there was a
reference number to check against — the argument for validating against ground
truth before building anything on top.

---

## 2. Solver: growth term sign convention

**Symptom.** No visible failure. Found by diffing the port against the original
MATLAB (`PrefCryst.m`).

**Diagnosis.** The dissertation *typesets* the size-dependent growth rate as a
division by `(1 + aASL·x)^γ`, but both the MATLAB and the primary source
(Majumder & Nagy, *Pharmaceutics* 2017, 9(4):55, Eq. 16) *multiply* by it. With
γ = −0.4 these give opposite size-dependence: multiplying makes growth decrease
with crystal size, which is what the surrounding text describes and what was
actually run.

**Fix.** Follow the source and the executed code, not the typeset equation.

**Lesson.** Publications contain transcription errors; the code that ran and the
primary source outrank the write-up. Worth noting the term is an *empirical
correlation fitted to DL-threonine*, not a first-principles law — the sign is a
fact about this system, and it runs counter to the Gibbs-Thomson argument.

---

## 3. Solver: CSD shape is unimodal, reference is bimodal

**Symptom.** Integral metrics matched (mass conservation exact, yields close),
but the final CSD lacked the reference's second broad hump.

**Diagnosis.** The far-right hump cannot be freshly nucleated material — nuclei
appear at the small end and have no time to overtake the seed. It is the seed's
own right tail advecting forward. The source parameter table lists **two**
values for `σ_ln` (0.3, 0.34), implying the original seed was a sum of two
log-normals; the port uses a single one.

**Status.** Documented, not fixed. Integral metrics are unaffected because they
depend on total deposited mass, not its distribution. Reinstating a bimodal seed
is a one-line change if the original driver script is recovered.

**Lesson.** Not every discrepancy needs chasing. Knowing why one exists, and
that it does not affect what depends on it, is a legitimate position.

---

## 4. Training: completely flat (error stuck at 0.56)

**Symptom.** `val rel-L2` started at 0.569 and ended at 0.564 after 300 epochs —
a flat line, not a descent.

**Hypothesis.** The targets barely vary, so predicting the mean CSD is close to
optimal and there is nothing to learn.

**Test.** Measured the spread of the targets about their own average:

```python
avg = Y.mean(axis=0)
spread = (np.linalg.norm(Y - avg, axis=1) / np.linalg.norm(Y, axis=1)).mean()
# -> 0.5927
```

**Confirmed.** A spread of 0.59 against a model error of 0.56 means the network
had found the constant-prediction floor and stopped. Not an optimisation
failure — a *dataset* failure.

**Lesson.** Before blaming the model, check whether the labels contain signal.
Compare the error against the trivial baseline of predicting the mean; if they
match, the problem is upstream.

---

## 5. Feature engineering, attempt 1: batch time (failed)

**Reasoning.** Batch time was fixed at 8 h for every run and was not even a
model input. Longer batches should mean more growth, so sweeping 1–8 h should
inject variety.

**Result.** Spread moved 0.59 → 0.57. Essentially nothing.

**Diagnosis.** The plumbing was verified first (`X.shape == (300, 5)`, batch
time genuinely spanning 1.03–7.96 h), so the feature was live and the physics
simply did not care. The reason was already visible in the solver's own output:
**liquid mass plateaus within the first hour.** Crystallization is effectively
complete before the shortest batch ends, so a 2 h and an 8 h run land in the
same place.

**Lesson.** A negative result that explains itself is still progress. Check the
plumbing before concluding anything about the physics, then trust the physics.

---

## 6. Feature engineering, attempt 2: seed properties (worked)

**Reasoning.** The seed dominates the final CSD shape (established in §3), and
every run used an identical seed. If the dominant driver is held constant, the
outputs must cluster.

**Change.** Added seed mean size (15–45 µm) and seed spread `σ_ln` (0.20–0.45)
as swept inputs; widened the temperature and seed-mass ranges.

**Result.** Spread 0.59 → **2.58**, a more than fourfold increase.

**Lesson.** Vary what actually drives the output. Which knob matters is a
*domain* question, answered from the physics rather than from the ML side.

---

## 7. Training: still flat, now at 0.95

**Symptom.** With diverse data, the error pinned at ~0.95 from epoch 1 — worse
than before, and frozen.

**Reading.** An error near 1.0 means "as wrong as guessing the mean", but §6 had
established the data now carried signal. So this was no longer a data problem:
the network was failing to learn something learnable.

**Test (overfit a tiny batch).** Trained on 10 samples. A healthy model should
memorise them almost perfectly.

**Result.** The error jumped 2.55 → 7.13 by epoch 25, then collapsed and froze
at 3.72. The early *upward* explosion is the fingerprint of an unstable
optimiser.

**Caveat.** The test was confounded: the training script still held out 20%, so
it trained on 8 samples and validated on 2 — nearly meaningless as a
memorisation check. The useful signal was the instability, not the number.

**Lesson.** "Can it overfit 10 examples?" cleanly separates optimisation
failures from data failures, but the metric has to be *training* error or the
test answers the wrong question.

---

## 8. Wrong hypothesis: target normalisation (falsified)

**Hypothesis.** CSDs are zero across most bins (empty tails). After `log1p` and
per-bin normalisation, near-constant bins would have ~0 standard deviation, and
dividing by that would explode the targets into values the network cannot fit.

**Test.** Inspected the encoded targets directly:

```
y_std min: 0.160   max: 11.79
bins with y_std < 1e-6: 0 out of 750
encoded target min: -6.88   max: 8.58
any NaN/Inf: False
```

**Falsified.** The targets were entirely healthy — sensible range, no degenerate
bins, no NaNs.

**Lesson.** Worth recording precisely *because* it was wrong. Ruling out a
plausible cause with one measurement is progress, and the `y_std` range
(0.16 to 11.8) simultaneously confirmed the targets did carry real structure,
which narrowed the search to the prediction side.

---

## 9. Root cause: an unnormalised constant input

**Test.** With the targets cleared, the inputs and gradients were inspected:

```
normalized INPUT min/max: -2.16  to  6103.52   <-- !
raw network OUTPUT min/max: -1.14 to 1.16
mean gradient magnitude: 1.03e-3
```

A properly standardised input sits within roughly ±3. One feature was arriving
at **6103**.

**Confirmation.** Printing the per-feature statistics:

```
features: [T_initial_K, T_final_K, size_dependent, seed_mass_g, seed_mean_um, seed_sigma_ln]
x_std:    [9.99e-09,    3.35,      0.50,           0.88,        8.70,         0.069]
per-feature normalized max: [6103.52, 2.16, 1.05, 1.75, 1.79, 1.85]
```

`T_initial_K` had a standard deviation of **1e-8** — it was fixed at 309.15 K in
every run (physically correct; all reference cases start at 36 °C), so its
"spread" was floating-point noise. `fit_normalizers` guarded with
`.clamp_min(1e-8)`, far too low to prevent the blow-up. Dividing residual noise
by 1e-8 produced ~6000, which swamped the first layer.

**Fix.** Raised the floor to `.clamp_min(1e-2)`, so a constant feature
normalises to ≈0 instead of ~6000. `T_initial_K` was then removed from the
inputs entirely, since a constant feature carries no information.

**Result.** Immediate: the error descended 1.30 → 0.41 in the same
configuration.

**Lesson.** A single unnormalised input can freeze an otherwise healthy network.
Guard clauses need floors appropriate to the data scale — `1e-8` prevented a
literal divide-by-zero while permitting a catastrophic one. And a feature with
zero variance should not be a feature.

---

## 10. Converged

With the input fix, 1,500 samples (up from 300) and a calmer learning rate
(5e-4, 600 epochs):

```
epoch   1 | val rel-L2 1.3033
epoch  50 | val rel-L2 0.3718
epoch 150 | val rel-L2 0.1891
epoch 300 | val rel-L2 0.1218
epoch 600 | val rel-L2 0.0913
```

A smooth monotonic descent to **9.1% held-out error**, 4–7% on typical samples,
at an **~800× speedup** over the solver (457 ms → 0.57 ms per CSD).

**Remaining error.** Slight high-frequency roughness in the predictions: the
network treats the 750 output bins as semi-independent and has not learned that
a CSD is smooth. Candidate remedies: a curvature penalty, the physics-informed
mass-balance term stubbed in `models/surrogate.py`, or predicting a
lower-dimensional representation and interpolating.

---

## Summary of the diagnostic chain

| # | Symptom | Measurement | Cause |
|---|---|---|---|
| 4 | Flat at 0.56 | target spread ≈ 0.59 | no signal in labels |
| 5 | Spread unchanged | batch-time range verified live | process saturates in <1 h |
| 6 | — | spread 0.59 → 2.58 | seed drives the CSD |
| 7 | Flat at 0.95 | overfit-tiny-batch → instability | optimisation, not data |
| 8 | — | encoded targets healthy | hypothesis falsified |
| 9 | — | input max = 6103, `x_std` = 1e-8 | unnormalised constant feature |

Six iterations, each eliminating a specific cause with a specific measurement.
The pattern worth carrying forward: measure before changing, verify the plumbing
before blaming the science, and record the hypotheses that failed.
