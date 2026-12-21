"""Orange adapter ZestPCA/ZestPCAModel vs the PCA widget's projector (ADR 0003,
option 1c).

Scores on both sides come through the same compute_value path as OWPCA
(model(data), owpca.py:321). Zest components come from zestcore, so they are compared
with the full compare() (tie + null-space rules, docs/orange-pca-internals.md).
n_null = zero_variance_count: equal to the measured count for the full data
(test_pca_compare.py) and for the training subsets below (checked).
"""
import pickle

import numpy as np
import pytest
from Orange.data import DiscreteVariable, Domain, Table
from Orange.preprocess import Normalize
from scipy.sparse import csr_matrix

from datasets import load_table, sparse_flagged
from pca_compare import _widget_projector, compare, compare_variance, zero_variance_count
from orangecontrib.zest.pca import NoUsableAttributesError, SparseDataError, ZestPCA


def zest_projector(normalize=True):
    """ZestPCA with the PCA widget projector's settings; default Normalize ON
    (owpca.py:278-282)."""
    extra = [Normalize(center=False)] if normalize else []
    return ZestPCA(n_components=100, preprocessors=ZestPCA.preprocessors + extra)


def failed_rows(ref, got, ref_scores, got_scores, n_null):
    """compare/compare_variance rows that do not pass the tolerance."""
    rows = compare(ref.components_, ref_scores, got.components_, got_scores, n_null)
    rows += compare_variance(ref.explained_variance_, got.explained_variance_, n_null)
    rows += compare_variance(ref.explained_variance_ratio_,
                             got.explained_variance_ratio_, n_null)
    return [r for r in rows if not r["allclose"]]


@pytest.mark.parametrize("name", ["iris", "heart_disease", "bank-full"])
def test_full_data_equals_owpca(name):
    table = load_table(name)
    ref, got = _widget_projector()(table), zest_projector()(table)
    ref_t, got_t = ref(table), got(table)

    assert [a.name for a in got_t.domain.attributes] == \
        [a.name for a in ref_t.domain.attributes]
    assert failed_rows(ref, got, ref_t.X, got_t.X, zero_variance_count(table)) == []


@pytest.mark.parametrize("name", ["iris", "heart_disease"])
def test_normalize_off_equals_owpca(name):
    """ZestPCA's default preprocessors = the widget projector with Normalize unchecked."""
    table = load_table(name)
    ref = _widget_projector(normalize=False)(table)
    got = ZestPCA(n_components=100)(table)
    ref_t, got_t = ref(table), got(table)

    assert failed_rows(ref, got, ref_t.X, got_t.X, zero_variance_count(table)) == []


# n_train >= 10p so Orange stays on the covariance_eigh path (ADR 0001):
# even iris rows 75 >= 40; heart_disease 250 = 10 * 25.
SPLITS = {"iris": (slice(None, None, 2), slice(1, None, 2)),
          "heart_disease": (slice(None, 250), slice(250, None))}


def split(name):
    table = load_table(name)
    train_rows, test_rows = SPLITS[name]
    return table[train_rows], table[test_rows]


@pytest.mark.parametrize("name", SPLITS)
def test_new_data_through_apply_domain(name):
    """Apply Domain = data.transform(template.domain) (owtransform.py:27). New data is
    preprocessed with the training statistics stored in pre_domain."""
    train, test = split(name)
    ref, got = _widget_projector()(train), zest_projector()(train)

    ref_new = test.transform(ref(train).domain).X
    got_new = test.transform(got(train).domain).X

    assert got_new.shape == ref_new.shape == (len(test), len(ref.components_))
    assert failed_rows(ref, got, ref_new, got_new, zero_variance_count(train)) == []


def test_pickle_round_trip():
    """The output domain (the content of a Save Data .pkl) and the model can still
    project new data after pickling. The process and computation path are the same, so
    the results must be bit-identical."""
    train, test = split("iris")
    model = zest_projector()(train)
    template = model(train)
    before = test.transform(template.domain).X

    template_back = pickle.loads(pickle.dumps(template))
    model_back = pickle.loads(pickle.dumps(model))

    assert not np.isnan(before).any()
    assert np.array_equal(test.transform(template_back.domain).X, before)
    assert np.array_equal(model_back(test).X, before)


@pytest.mark.parametrize("values", [(), ("a",)])
def test_discrete_with_fewer_than_two_values_leaves_no_usable_columns(values):
    """0 columns after Continuize, before SklImpute gets to reject them."""
    domain = Domain([DiscreteVariable("d", values)])
    X = np.full((100, 1), 0.0 if values else np.nan)
    with pytest.raises(NoUsableAttributesError):
        zest_projector()(Table.from_numpy(domain, X))


def test_all_nan_leaves_no_usable_columns():
    """0 columns after SklImpute (NaN columns are dropped)."""
    with pytest.raises(NoUsableAttributesError):
        zest_projector()(Table.from_numpy(None, np.full((100, 3), np.nan)))


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("name", ["iris", "heart_disease"])
@pytest.mark.parametrize("make_sparse", [Table.to_sparse, sparse_flagged])
def test_still_sparse_after_preprocessing_rejected(make_sparse, name, normalize):
    with pytest.raises(SparseDataError):
        zest_projector(normalize)(make_sparse(load_table(name)))


@pytest.mark.parametrize("normalize", [True, False])
def test_csr_without_sparse_flag_equals_owpca(normalize):
    """Continuize makes X dense because its attributes are not flagged sparse."""
    table = Table.from_numpy(None, csr_matrix(load_table("iris").X))
    ref = _widget_projector(normalize)(table)
    got = zest_projector(normalize)(table)
    assert not failed_rows(ref, got, ref(table).X, got(table).X,
                           zero_variance_count(table))


def test_preprocess_progress_equals_projector():
    """The preprocess override still reports per step like Projector.preprocess."""
    def calls(preprocess):
        seen = []
        preprocess(load_table("iris"), progress_callback=lambda i, *_: seen.append(i))
        return seen

    projector = zest_projector()
    expected = calls(super(ZestPCA, projector).preprocess)
    assert len(expected) == 4
    assert calls(projector.preprocess) == expected
