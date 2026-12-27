"""zestcore.pca vs Orange PCA (widget projector, Normalize ON), test rules in
docs/orange-pca-internals.md. X for zestcore = the output of Orange preprocessors (ADR 0002)."""
import subprocess
import sys

import numpy as np
import pytest

from datasets import load_table
from pca_compare import (ATOL, RTOL, compare, compare_variance, orange_widget_pca,
                         preprocessed_X, zero_variance_count)
from zestcore.pca import pca

# n_null from zero_variance_count = the exact count for all three: guarded by
# test_pca_compare.py::test_zero_variance_count_equals_measured.
DATASETS = ["iris", "heart_disease", "bank-full"]


@pytest.fixture(scope="module", params=DATASETS)
def case(request):
    table = load_table(request.param)
    proj, ref_scores = orange_widget_pca(table)
    X = preprocessed_X(table)
    # 100 = the widget's MAX_COMPONENTS (owpca.py:27); zestcore itself cuts to min(n, p).
    return proj, ref_scores, X, zero_variance_count(table), pca(X, n_components=100)


def test_X_equals_what_sklearn_sees(case):
    proj, _, X, _, got = case
    for a, b in [(proj.mean_, X.mean(axis=0)), (proj.mean_, got.mean)]:
        max_diff = float(np.max(np.abs(a - b)))
        assert np.allclose(a, b, rtol=RTOL, atol=ATOL), f"max {max_diff:.3g}"


def test_components_and_scores_identical(case):
    proj, ref_scores, _, n_null, got = case
    assert got.components.shape == proj.components_.shape
    assert got.scores.shape == ref_scores.shape
    rows = compare(proj.components_, ref_scores, got.components, got.scores, n_null)
    assert [r for r in rows if not r["allclose"]] == []


def test_explained_variance_identical(case):
    proj, _, _, n_null, got = case
    rows = compare_variance(proj.explained_variance_, got.explained_variance, n_null)
    assert [r for r in rows if not r["allclose"]] == []


def test_explained_variance_ratio_identical(case):
    proj, _, _, n_null, got = case
    rows = compare_variance(proj.explained_variance_ratio_,
                            got.explained_variance_ratio, n_null)
    assert [r for r in rows if not r["allclose"]] == []


def test_shape_guard_warns_outside_covariance_eigh():
    X = np.random.default_rng(0).normal(size=(50, 10))     # n < 10p
    with pytest.warns(UserWarning, match="not guaranteed identical"):
        pca(X)


def test_shape_guard_silent_on_covariance_eigh_path():
    import warnings
    X = np.random.default_rng(0).normal(size=(40, 4))      # n = 10p, the inclusive limit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pca(X)


def test_n_below_2_raises():
    with pytest.raises(ValueError, match="at least 2 rows"):
        pca(np.ones((1, 3)))


def test_n_components_cut_to_min_shape():
    X = np.random.default_rng(0).normal(size=(3, 4))
    with pytest.warns(UserWarning, match="not guaranteed identical"):  # shape guard: 3 < 40
        assert pca(X, n_components=100).components.shape == (3, 4)   # cut to n
    X = np.random.default_rng(0).normal(size=(60, 4))
    assert pca(X).components.shape == (4, 4)                         # None -> min(n, p)
    assert pca(X, n_components=2).scores.shape == (60, 2)


def test_zestcore_does_not_import_orange_or_sklearn():
    # The two-layer rule in CLAUDE.md. A regression guard: green from the start.
    code = ("import sys, zestcore.pca; "
            "bad = [m for m in ('Orange', 'sklearn') if m in sys.modules]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)
