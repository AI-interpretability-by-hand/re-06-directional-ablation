"""Regression tests for the three-card example."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ablation import H, ablate, direction, solve


def test_direction():
    assert_allclose(direction(H), np.array([1., 1.]) / np.sqrt(2))


def test_zero_contrast():
    with pytest.raises(ValueError, match="coincide"):
        direction(np.zeros_like(H))


def test_mixed_batch():
    # Equal lengths hide a coordinate-wise product in a two-row batch.
    Z = ablate(H[[1, 0]], direction(H))
    assert_allclose(Z, [[.5, -.5], [0., 0.]], atol=1e-12)


def test_orthogonality():
    r = direction(H)
    Z = ablate(H, r)
    assert_allclose(Z @ r, 0., atol=1e-12)


def test_idempotence():
    r = direction(H)
    P = np.eye(2) - np.outer(r, r)
    Z = ablate(H, r)
    assert_allclose(P @ P, P, atol=1e-12)
    assert_allclose(Z, H @ P.T, atol=1e-12)
    assert_allclose(ablate(Z, r), Z, atol=1e-12)


def test_two_readouts():
    A, B = solve(H)
    assert_allclose(A, [-.5, .5, .5])
    assert_allclose(A, B)
    A_after, B_after = solve(ablate(H, direction(H)))
    assert_allclose(A_after, [-.5, -.5, -.5])
    assert_allclose(B_after, B)
