"""Orange 3.40.0 GUI evidence (evidence/pca/) vs Orange PCA from a script.

Reference: the PCA widget's projector (Normalize ON) run on the same dataset as the
File widget in the .ows (built-in iris.tab, heart_disease.tab; bank-full.csv with
`y` as the target, see datasets.load_table).
"""
import pytest

from datasets import load_table
from evidence_io import EVIDENCE, read_components_csv, read_components_npy, read_scores_pkl
from pca_compare import compare, compare_ratio, orange_widget_pca, zero_variance_count

CASES = [("iris", "iris_pca_norm-on_4pc"),
         ("heart_disease", "heart_pca_norm-on_25pc"),
         ("bank-full", "bank_pca_norm-on_51pc")]   # GUI evidence to follow


def _evidence_or_skip(prefix):
    """Skip if any evidence file the tests below read does not exist yet."""
    missing = [s for s in ("_components.npy", "_components.csv", "_scores.pkl")
               if not (EVIDENCE / f"{prefix}{s}").exists()]
    if missing:
        pytest.skip(f"GUI evidence {prefix} is incomplete, missing: {missing}")


@pytest.mark.parametrize("dataset, prefix", CASES)
def test_gui_pkl_npy_identical_to_script(dataset, prefix):
    _evidence_or_skip(prefix)
    table = load_table(dataset)
    proj, ref_scores = orange_widget_pca(table)
    ref_comp = proj.components_
    gui_comp = read_components_npy(f"{prefix}_components.npy")
    gui_scores = read_scores_pkl(f"{prefix}_scores.pkl")
    assert gui_comp.shape == ref_comp.shape and gui_scores.shape == ref_scores.shape
    rows = compare(ref_comp, ref_scores, gui_comp, gui_scores,
                   zero_variance_count(table))
    assert [r for r in rows if not r["allclose"]] == []


@pytest.mark.parametrize("dataset, prefix", CASES)
def test_gui_variance_ratio_csv_vs_script(dataset, prefix):
    # The GUI outputs only the ratio of explained_variance_ (the `variance` column in
    # the Components CSV), so test rule 1 can only be tested through the ratio.
    _evidence_or_skip(prefix)
    table = load_table(dataset)
    proj, _ = orange_widget_pca(table)
    _, gui_ratio = read_components_csv(f"{prefix}_components.csv")
    rows = compare_ratio(gui_ratio, proj.explained_variance_ratio_,
                         zero_variance_count(table))
    assert [r for r in rows if not r["allclose"]] == []
    assert rows[0]["max_rel_diff"] <= 5e-6                  # non-null PCs: the %g bound
