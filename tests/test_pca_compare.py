"""GUI evidence (.pkl/.npy) vs Orange PCA from a script, test rules in
docs/orange-pca-internals.md. Expected numbers come from the specification (Claims 5, 7)."""
import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table

import pytest

from datasets import load_table
from pca_compare import (compare, compare_ratio, compare_variance, orange_widget_pca,
                         tied_rows, zero_variance_count)


def test_zero_variance_count_from_metadata():
    # Claim 7: heart_disease has 7 discrete variables, all declared values present -> 7.
    assert zero_variance_count(Table("heart_disease")) == 7
    assert zero_variance_count(Table("iris")) == 0


@pytest.mark.parametrize("dataset", ["iris", "heart_disease", "bank-full"])
def test_zero_variance_count_equals_measured(dataset):
    # The formula is only a lower bound (test rule 2); compare() uses it as the exact
    # count, so for the data in use it must equal the measured count.
    table = load_table(dataset)
    proj, _ = orange_widget_pca(table)
    assert zero_variance_count(table) == int((proj.explained_variance_ < 1e-10).sum())


def test_zero_variance_count_all_formula_branches():
    # Synthetic data from Claim 7 (docs/proofs/pca_internals_check.py): expected 6,
    # equal to the number of explained_variance_ < 1e-10 measured there.
    rng = np.random.default_rng(0)
    n = 50
    columns = [
        (ContinuousVariable("k1"), rng.normal(size=n)),
        (ContinuousVariable("k2"), rng.normal(size=n)),
        (ContinuousVariable("const"), np.full(n, 7.0)),                    # 1
        (DiscreteVariable("A", values=("a", "b", "c")),
         np.r_[rng.integers(0, 3, n - 3), [np.nan] * 3]),                  # 1
        (DiscreteVariable("B", values=("a", "b", "c")),
         rng.integers(0, 2, n).astype(float)),                             # 2
        (DiscreteVariable("C", values=("a", "b")), np.zeros(n)),           # 2
        (DiscreteVariable("D", values=("a", "b")), np.full(n, np.nan)),    # 0
        (DiscreteVariable("E", values=("a",)), np.zeros(n)),               # 0
    ]
    synthetic = Table.from_numpy(Domain([v for v, _ in columns]),
                                 np.column_stack([x for _, x in columns]))
    assert zero_variance_count(synthetic) == 6


def test_tied_components_only_from_binary_variables():
    # Claim 5: outside the null space, heart_disease PC2 (gender) and PC3 (fasting
    # blood sugar) are tied; iris has none. The null-space rows (PC19, 22, 24, 25) are
    # tied too, but they are not compared (test rule 2), so they are not tested here.
    heart = Table("heart_disease")
    proj, scores = orange_widget_pca(heart)
    comp = proj.components_
    assert comp.shape == (25, 25) and scores.shape == (303, 25)
    n_nonnull = len(comp) - zero_variance_count(heart)
    assert tied_rows(comp[:n_nonnull]) == [1, 2]
    assert tied_rows(orange_widget_pca(Table("iris"))[0].components_) == []


@pytest.fixture(scope="module")
def heart_ref():
    heart = Table("heart_disease")
    proj, scores = orange_widget_pca(heart)
    return proj.components_, scores, zero_variance_count(heart)


def _find(rows, kind, pc):
    [r] = [r for r in rows if r["kind"] == kind and r["pc"] == pc]
    return r


def test_compare_identical_all_pass_and_difference_recorded(heart_ref):
    comp, scores, n_null = heart_ref
    rows = compare(comp, scores, comp.copy(), scores.copy(), n_null)
    assert all(r["allclose"] for r in rows)
    assert all(r["max_diff"] == 0.0 for r in rows)
    # 18 components + 25 scores; null-space components (PC19-25) are not compared.
    assert len(rows) == 18 + 25
    assert _find(rows, "scores", 19)["rtol"] == 0 and _find(rows, "scores", 19)["atol"] == 1e-8


def test_compare_flipped_sign_on_untied_component_fails(heart_ref):
    comp, scores, n_null = heart_ref
    c, x = comp.copy(), scores.copy()
    c[0], x[:, 0] = -c[0], -x[:, 0]                       # PC1 is not tied
    rows = compare(comp, scores, c, x, n_null)
    assert not _find(rows, "components", 1)["allclose"]
    assert not _find(rows, "scores", 1)["allclose"]


def test_compare_flipped_sign_on_tied_component_passes_with_s(heart_ref):
    comp, scores, n_null = heart_ref
    c, x = comp.copy(), scores.copy()
    c[1], x[:, 1] = -c[1], -x[:, 1]                       # PC2 is tied
    rows = compare(comp, scores, c, x, n_null)
    assert all(r["allclose"] for r in rows)
    assert _find(rows, "components", 2)["s"] == -1 and _find(rows, "scores", 2)["s"] == -1


def test_compare_s_from_component_also_used_for_scores(heart_ref):
    # Component flipped but scores not: s = -1 makes the scores fail (no "or").
    comp, scores, n_null = heart_ref
    c = comp.copy()
    c[1] = -c[1]
    rows = compare(comp, scores, c, scores.copy(), n_null)
    assert _find(rows, "components", 2)["allclose"]
    assert not _find(rows, "scores", 2)["allclose"]


def test_compare_null_space_only_scores_with_atol(heart_ref):
    comp, scores, n_null = heart_ref
    c, x = comp.copy(), scores.copy()
    c[18:] = 0.5                                           # arbitrary null vectors
    x[:, 18:] += 5e-9                                      # < atol 1e-8
    assert all(r["allclose"] for r in compare(comp, scores, c, x, n_null))
    x[:, 18:] += 1e-8                                      # total 1.5e-8 > atol
    rows = compare(comp, scores, c, x, n_null)
    assert not any(_find(rows, "scores", k)["allclose"] for k in range(19, 26))


def test_compare_ratio_non_null_relative_null_space_absolute():
    # Non-null: %g rounding, rtol=1e-5 atol=0. Null space: a ratio of ~1e-16 is
    # numerical noise, so the same rule as null-space scores (rtol=0, atol=1e-8).
    ref = np.array([0.6, 0.4, 1.5e-16, 0.0])
    rows = compare_ratio(np.array([0.600001, 0.4, 3e-16, 0.0]), ref, n_null=2)
    assert [(r["pc"], r["rtol"], r["atol"], r["allclose"]) for r in rows] == [
        ("PC1-2", 1e-5, 0, True), ("PC3-4", 0, 1e-8, True)]
    rows = compare_ratio(np.array([0.60001, 0.4, 0.0, 2e-8]), ref, n_null=2)
    assert [r["allclose"] for r in rows] == [False, False]


def test_compare_orthogonal_tied_component_raises(heart_ref):
    # a_k . b_k = 0 -> s = sign(0) = 0: the sign cannot be determined, so do not
    # silently compare with a zero vector.
    comp, scores, n_null = heart_ref
    c = comp.copy()
    c[1] = 0.0                                             # a . b exactly 0
    with pytest.raises(ValueError, match="PC2"):
        compare(comp, scores, c, scores.copy(), n_null)


def test_compare_variance_non_null_default_null_space_absolute():
    # Non-null: np.allclose default (rtol=1e-5, atol=1e-8). Null space: rtol=0, atol=1e-8.
    ref = np.array([2.0, 1.0, 3e-15, 0.0])
    rows = compare_variance(np.array([2.00001, 1.0, 0.0, 5e-9]), ref, n_null=2)
    assert [(r["pc"], r["rtol"], r["atol"], r["allclose"]) for r in rows] == [
        ("PC1-2", 1e-5, 1e-8, True), ("PC3-4", 0, 1e-8, True)]
    rows = compare_variance(np.array([2.0001, 1.0, 0.0, 2e-8]), ref, n_null=2)
    assert [r["allclose"] for r in rows] == [False, False]
    assert len(compare_variance(ref[:2], ref[:2], n_null=0)) == 1   # no null space
