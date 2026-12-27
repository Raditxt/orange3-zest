"""zestcore.transform vs Orange's compute_value path for new data (ADR 0003).

Seam A: the PCA widget projector is fitted on the even rows (training); the odd rows
are the new data. Reference = model(test).X, the same path as Apply Domain
(Orange/projection/base.py:118-119, 139-142). zestcore input = the new data processed
with the training statistics (test.transform(model.pre_domain)), plus mean/components
from model.proj. Since mean/components are the same on both sides, only the transform
formula is tested: np.allclose default on the whole score matrix, without the
tie/null-space rules.

Split note: half of heart_disease has n_train < 10p, so Orange uses the 'full' solver
instead of covariance_eigh (ADR 0001). That does not matter here because
mean/components come from model.proj. Widget tests with new data must use a split with
n_train >= 10p, or iris only.
"""
import numpy as np
import pytest

from datasets import load_table
from pca_compare import ATOL, RTOL, _widget_projector
from zestcore.pca import transform

DATASETS = ["iris", "heart_disease", "bank-full"]


@pytest.mark.parametrize("name", DATASETS)
def test_transform_new_data_equals_apply_domain(name):
    table = load_table(name)
    train, test = table[::2], table[1::2]
    model = _widget_projector()(train)
    ref = model(test).X
    X_new = test.transform(model.pre_domain).X

    got = transform(X_new, model.proj.mean_, model.proj.components_)

    assert got.shape == ref.shape
    max_diff = float(np.max(np.abs(got - ref)))
    assert np.allclose(got, ref, rtol=RTOL, atol=ATOL), f"max {max_diff:.3g}"


@pytest.mark.parametrize("name", ["iris", "heart_disease"])
def test_transform_single_new_row(name):
    """Seam B: one new data row, shape (1, p). pca() rejects n < 2; transform accepts it."""
    table = load_table(name)
    train, test = table[::2], table[1::2]
    model = _widget_projector()(train)
    ref = model(test[:1]).X
    X_new = test[:1].transform(model.pre_domain).X

    got = transform(X_new, model.proj.mean_, model.proj.components_)

    assert got.shape == ref.shape == (1, len(model.proj.components_))
    max_diff = float(np.max(np.abs(got - ref)))
    assert np.allclose(got, ref, rtol=RTOL, atol=ATOL), f"max {max_diff:.3g}"
