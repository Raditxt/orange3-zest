"""Numeric comparison for the zestcore.extra_trees tests (split score, value, predict_proba)."""
import numpy as np

# Score, value, and predict_proba are computed directly from the sum of weights per
# class (no matrix algebra), so the difference from brute force or a direct count is
# only the rounding of a few operations. Stricter than ATOL=1e-8 in the PCA tests,
# which compare decomposition results.
ATOL = 1e-12


def assert_close(got, expected):
    """np.allclose with rtol=0, atol=ATOL; the failure message holds the maximum difference."""
    got, expected = np.asarray(got, float), np.asarray(expected, float)
    max_diff = float(np.max(np.abs(got - expected)))
    assert np.allclose(got, expected, rtol=0, atol=ATOL), f"max {max_diff:.3g}"
