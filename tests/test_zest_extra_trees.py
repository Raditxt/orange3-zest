"""Orange adapter ZestExtraTreesLearner/ZestExtraTreesModel (ADR 0004, options 4c and
5a).

The adapter adds no algorithm: its results must equal calling
zestcore.extra_trees.build_forest and forest_predict_proba directly on X, Y, W after
preprocessing. Rejected conditions raise typed exceptions (ValueError subclasses), so
the widget does not have to read error text.

Defaults follow Geurts 2006 (§2.2.2.5 and Table 6): M = 100 trees, K = √p rounded to
the nearest integer, n_min = 2, paper score 2I/(Hs+Hc)."""
import pickle

import numpy as np
import pytest
from Orange.data import Domain, Table
from Orange.evaluation import CA, CrossValidation

from datasets import load_table, sparse_flagged
from orangecontrib.zest.extra_trees import (DiscreteAttributesError, InvalidWeightsError,
                                            MissingClassError, MissingValuesError,
                                            NoUsableAttributesError, SparseDataError,
                                            ZestExtraTreesLearner, ZestExtraTreesModel)
from zestcore.extra_trees import (build_forest, forest_predict_proba, score_entropy,
                                  score_paper)

IRIS = Table("iris")
# Predictions are compared on rows not used for training: on a training row every
# tree with pure leaves votes for that row's own class, so the result is the same for
# any seed, K, or score and the test could not tell them apart.
TRAIN, TEST = IRIS[::2], IRIS[1::2]


def _core_proba(X, Y, W, X_new, *, n_trees, K, n_min=2, score=score_paper, seed=0):
    trees = build_forest(X, Y.reshape(-1, 1), W, n_trees=n_trees, K=K, n_min=n_min,
                         score=score, seed=seed)
    return forest_predict_proba(trees, X_new, n_classes=int(Y.max()) + 1)


def _with(table, *, X=None, Y=None, W=None):
    """A copy of table with X, Y, or W replaced."""
    return Table.from_numpy(table.domain, table.X if X is None else X,
                            table.Y if Y is None else Y, W=W)


# --- Results through the Learner equal zestcore called directly -------------------

@pytest.mark.parametrize("score_name, score", [("paper", score_paper),
                                               ("entropy", score_entropy)])
def test_fit_predict_on_table_equals_zestcore(score_name, score):
    learner = ZestExtraTreesLearner(n_trees=10, K=2, score=score_name, random_state=3)
    model = learner(TRAIN)
    assert isinstance(model, ZestExtraTreesModel)
    values, probs = model(TEST, model.ValueProbs)
    expected = _core_proba(TRAIN.X, TRAIN.Y, np.ones(len(TRAIN)), TEST.X,
                           n_trees=10, K=2, score=score, seed=3)
    np.testing.assert_array_equal(probs, expected)
    np.testing.assert_array_equal(values, np.argmax(expected, axis=1))


def test_iris_training_data_all_predicted_correctly():
    # n_min = 2 gives pure leaves; iris has no rows with equal X and different classes,
    # so every tree votes for the class of its own training row.
    model = ZestExtraTreesLearner(n_trees=10)(IRIS)
    np.testing.assert_array_equal(model(IRIS), IRIS.Y)


def test_defaults_follow_paper():
    learner = ZestExtraTreesLearner()
    assert (learner.n_trees, learner.K, learner.n_min, learner.score,
            learner.random_state) == (100, None, 2, "paper", 0)
    assert learner.name == "Zest Extra Trees"


@pytest.mark.parametrize("name, K", [("iris", 2), ("wine", 4)])
def test_default_K_is_sqrt_p_rounded_to_nearest(name, K):
    # wine: √13 = 3.61 -> 4 (sklearn "sqrt" uses floor, so 3).
    table = load_table(name)
    train, test = table[::2], table[1::2]
    model = ZestExtraTreesLearner(n_trees=5)(train)
    expected = _core_proba(train.X, train.Y, np.ones(len(train)), test.X,
                           n_trees=5, K=K)
    np.testing.assert_array_equal(model(test, model.Probs), expected)


def test_same_random_state_same_result_different_random_state_different_result():
    def probs(seed):
        model = ZestExtraTreesLearner(n_trees=5, random_state=seed)(TRAIN)
        return model(TEST, model.Probs)

    np.testing.assert_array_equal(probs(1), probs(1))
    assert not np.array_equal(probs(1), probs(2))


# --- Default preprocessing and new data --------------------------------------------

def test_heart_disease_discrete_and_nan_through_default_preprocessors():
    table = load_table("heart_disease")
    assert np.isnan(table.X).any()
    model = ZestExtraTreesLearner(n_trees=5)(table[:200])
    # New data (NaN included) goes through the fitted Continuize + Impute via the model domain.
    probs = model(table[200:], model.Probs)
    assert probs.shape == (103, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert all(not var.is_discrete for var in model.domain.attributes)


def test_rows_without_class_dropped_by_default_preprocessors():
    Y = TRAIN.Y.copy()
    Y[:5] = np.nan
    model = ZestExtraTreesLearner(n_trees=5)(_with(TRAIN, Y=Y))
    expected = _core_proba(TRAIN.X[5:], TRAIN.Y[5:], np.ones(len(TRAIN) - 5), TEST.X,
                           n_trees=5, K=2)
    np.testing.assert_array_equal(model(TEST, model.Probs), expected)


def test_class_missing_from_training_data_still_has_column():
    model = ZestExtraTreesLearner(n_trees=5)(IRIS[:100])  # only setosa, versicolor
    probs = model(IRIS, model.Probs)
    assert probs.shape == (150, 3)
    np.testing.assert_array_equal(probs[:, 2], 0)


def test_orange_cross_validation_runs():
    learner = ZestExtraTreesLearner(n_trees=10)
    results = CrossValidation(k=5, random_state=0)(IRIS, [learner])
    assert CA(results)[0] > 0.9


def test_pickle_model():
    model = ZestExtraTreesLearner(n_trees=5)(IRIS)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(loaded(IRIS, loaded.Probs), model(IRIS, model.Probs))


# --- Row weights --------------------------------------------------------------------

def test_table_weights_passed_to_zestcore():
    W = np.random.default_rng(0).uniform(0.5, 2.0, len(TRAIN))
    model = ZestExtraTreesLearner(n_trees=5)(_with(TRAIN, W=W))
    expected = _core_proba(TRAIN.X, TRAIN.Y, W, TEST.X, n_trees=5, K=2)
    np.testing.assert_array_equal(model(TEST, model.Probs), expected)


def test_zero_weight_rows_dropped_first():
    # zestcore rejects w = 0 (ADR 0004, review fixes); the adapter drops those rows.
    W = np.ones(len(TRAIN))
    W[::4] = 0
    model = ZestExtraTreesLearner(n_trees=5)(_with(TRAIN, W=W))
    keep = W > 0
    expected = _core_proba(TRAIN.X[keep], TRAIN.Y[keep], W[keep], TEST.X,
                           n_trees=5, K=2)
    np.testing.assert_array_equal(model(TEST, model.Probs), expected)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_negative_or_non_finite_weights_rejected(bad):
    W = np.ones(len(IRIS))
    W[7] = bad
    with pytest.raises(InvalidWeightsError):
        ZestExtraTreesLearner(n_trees=2)(_with(IRIS, W=W))


def test_all_zero_weights_rejected():
    with pytest.raises(InvalidWeightsError):
        ZestExtraTreesLearner(n_trees=2)(_with(IRIS, W=np.zeros(len(IRIS))))


# --- Rejected conditions = typed exceptions ----------------------------------------

def test_all_exceptions_are_value_errors():
    for exc in (DiscreteAttributesError, InvalidWeightsError, MissingClassError,
                MissingValuesError, NoUsableAttributesError, SparseDataError):
        assert issubclass(exc, ValueError)


def test_discrete_attributes_rejected_when_preprocessors_replaced():
    # Preprocessors from the widget replace the defaults (Orange/base.py), so discrete
    # attributes can reach the adapter.
    with pytest.raises(DiscreteAttributesError):
        ZestExtraTreesLearner(n_trees=2, preprocessors=[])(load_table("heart_disease"))


def test_nan_in_X_rejected_when_preprocessors_replaced():
    X = IRIS.X.copy()
    X[3, 1] = np.nan
    with pytest.raises(MissingValuesError):
        ZestExtraTreesLearner(n_trees=2, preprocessors=[])(_with(IRIS, X=X))


def test_nan_class_rejected_when_preprocessors_replaced():
    Y = IRIS.Y.copy()
    Y[0] = np.nan
    with pytest.raises(MissingClassError):
        ZestExtraTreesLearner(n_trees=2, preprocessors=[])(_with(IRIS, Y=Y))


def test_no_attributes_rejected():
    table = Table.from_numpy(Domain([], IRIS.domain.class_var),
                             np.empty((len(IRIS), 0)), IRIS.Y)
    with pytest.raises(NoUsableAttributesError):
        ZestExtraTreesLearner(n_trees=2)(table)


def test_sparse_data_rejected():
    with pytest.raises(SparseDataError):
        ZestExtraTreesLearner(n_trees=2)(sparse_flagged(IRIS))


def test_continuous_class_rejected_through_incompatibility_reason():
    # The pilot is classification only (ADR 0004 option 5a). Orange's learner widgets
    # check incompatibility_reason before fit; Learner.__call__ raises ValueError.
    learner = ZestExtraTreesLearner(n_trees=2)
    housing = Table("housing")
    assert learner.incompatibility_reason(housing.domain) is not None
    assert learner.incompatibility_reason(IRIS.domain) is None
    with pytest.raises(ValueError):
        learner(housing)


def test_predict_numpy_with_nan_rejected():
    # Through a Table, Impute in the model domain fills NaN. A raw array skips the
    # domain, so NaN is rejected instead of silently going to the right branch.
    model = ZestExtraTreesLearner(n_trees=2)(IRIS)
    X = IRIS.X[:3].copy()
    X[1, 0] = np.nan
    with pytest.raises(MissingValuesError):
        model(X)


@pytest.mark.parametrize("kwargs", [{"n_trees": 0}, {"K": 0}, {"n_min": 1},
                                    {"score": "gini"}])
def test_invalid_parameters_rejected_on_creation(kwargs):
    with pytest.raises(ValueError):
        ZestExtraTreesLearner(**kwargs)
