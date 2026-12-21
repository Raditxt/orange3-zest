"""Loaders for the Orange 3.40.0 GUI evidence in evidence/pca/.

Expected values are literals read directly from the files (the first CSV row), so
they do not reuse the loader's own computation.
"""
import numpy as np

from evidence_io import (read_components_csv, read_components_npy,
                         read_scores_csv, read_scores_pkl)

IRIS_SCORES_ROW0 = [-2.26454, 0.505704, 0.121943, -0.0230733]
IRIS_PC1 = [0.522372, -0.263355, 0.581254, 0.565611]
IRIS_VARIANCE = [0.727705, 0.230305, 0.0368383, 0.00515193]  # `variance` column


def test_scores_csv_has_only_pc_columns_without_class():
    X = read_scores_csv("iris_pca_norm-on_4pc_scores.csv")
    assert X.shape == (150, 4)
    assert X.dtype == np.float64
    assert X[0].tolist() == IRIS_SCORES_ROW0


def test_components_csv_separates_loadings_and_variance_ratio():
    C, ratio = read_components_csv("iris_pca_norm-on_4pc_components.csv")
    assert C.shape == (4, 4)
    assert C[0].tolist() == IRIS_PC1
    assert ratio.tolist() == IRIS_VARIANCE


# CSV literal = the same value written with %g (6 significant digits): relative error
# <= 5e-6, so rtol=1e-5 with atol=0.
def test_scores_pkl_through_orange_table():
    X = read_scores_pkl("iris_pca_norm-on_4pc_scores.pkl")
    assert X.shape == (150, 4)
    assert np.allclose(X[0], IRIS_SCORES_ROW0, rtol=1e-5, atol=0)


def test_components_npy_through_np_load():
    C = read_components_npy("iris_pca_norm-on_4pc_components.npy")
    assert C.shape == (4, 4)
    assert np.allclose(C[0], IRIS_PC1, rtol=1e-5, atol=0)
