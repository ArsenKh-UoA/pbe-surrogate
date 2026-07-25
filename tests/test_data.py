"""
Tests for dataset generation.

The important one is the lockstep check: INPUT_FEATURES documents what each
column of X means, and `sample_to_inputs` builds the column values. If the two
drift apart, nothing raises -- the labels simply start lying about the data.
"""
from __future__ import annotations
import numpy as np

from pbe_surrogate.config import Operating
from pbe_surrogate.data.generate import (
    INPUT_FEATURES,
    generate,
    random_conditions,
    sample_to_inputs,
)


def test_feature_names_match_input_vector_length():
    op = Operating()
    vec = sample_to_inputs(op, seed_mass_g=2.0, seed_mean_um=28.0, seed_sigma=0.3)
    assert len(vec) == len(INPUT_FEATURES)


def test_initial_temperature_is_not_a_feature():
    """T_initial is constant across runs, so it must not be a model input.

    A zero-variance feature carries no information and, once standardized,
    becomes numerically explosive.
    """
    assert "T_initial_K" not in INPUT_FEATURES


def test_random_conditions_varies_the_seed():
    """The seed dominates the CSD, so it must actually vary across draws."""
    rng = np.random.default_rng(0)
    draws = [random_conditions(rng) for _ in range(32)]
    means = {round(d[2], 6) for d in draws}
    sigmas = {round(d[3], 6) for d in draws}
    assert len(means) > 1 and len(sigmas) > 1


def test_generated_dataset_shapes_and_variety():
    X, Y, x_grid, meta = generate(6, seed=0, n_time_points=20)
    assert X.shape == (len(Y), len(INPUT_FEATURES))
    assert Y.shape[1] == x_grid.size
    assert list(meta["features"]) == INPUT_FEATURES
    # every input column must vary, or it is dead weight for the model
    assert np.all(X.std(axis=0) > 0.0)
