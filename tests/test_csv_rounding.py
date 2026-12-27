"""Save Data CSV vs .pkl/.npy from the same GUI run.

Save Data writes the CSV with %g = 6 significant digits, so the rounding error is
purely relative: |csv - x| <= 5e-6 |x|. Hence rtol=1e-5 with atol=0; atol > 0 would
let null-space values (~1e-15) pass without really being tested.
"""
import numpy as np
import pytest

from evidence_io import (read_components_csv, read_components_npy,
                         read_scores_csv, read_scores_pkl)
from pca_compare import compare_csv


def test_compare_csv_passes_6_digit_rounding():
    exact = np.array([1.2345649, -2.88658e-15, 0.0])
    csv = np.array([float(f"{v:g}") for v in exact])      # 1.23456, ...
    r = compare_csv(csv, exact)
    assert r["allclose"] and (r["rtol"], r["atol"]) == (1e-5, 0)
    assert r["max_rel_diff"] <= 5e-6


def test_compare_csv_zero_atol_catches_error_in_small_values():
    # An absolute difference of 2e-15 passes the default atol of 1e-8, but it is 70% relative.
    r = compare_csv(np.array([-0.88658e-15]), np.array([-2.88658e-15]))
    assert not r["allclose"]


PREFIXES = ["iris_pca_norm-on_4pc", "heart_pca_norm-on_25pc"]


@pytest.mark.parametrize("prefix", PREFIXES)
def test_scores_csv_vs_pkl(prefix):
    csv = read_scores_csv(f"{prefix}_scores.csv")
    exact = read_scores_pkl(f"{prefix}_scores.pkl")
    assert csv.shape == exact.shape
    r = compare_csv(csv, exact)
    assert r["allclose"] and r["max_rel_diff"] <= 5e-6     # the %g bound, in addition to rtol


@pytest.mark.parametrize("prefix", PREFIXES)
def test_components_csv_vs_npy(prefix):
    csv, _ = read_components_csv(f"{prefix}_components.csv")
    exact = read_components_npy(f"{prefix}_components.npy")
    assert csv.shape == exact.shape
    r = compare_csv(csv, exact)
    assert r["allclose"] and r["max_rel_diff"] <= 5e-6     # the %g bound, in addition to rtol
