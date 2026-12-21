"""zestcore.extra_trees: an ensemble of M trees (ADR 0004, claim 3b).

Tree seeds: SeedSequence(seed).spawn(n_trees), tree i uses default_rng(child i).
Aggregation: the share of trees that vote for each class; a tied vote within one tree
goes to the smallest class index (ADR 0004, criterion for 3b)."""
import numpy as np
from sklearn.datasets import load_iris

from zestcore.extra_trees import build_forest, forest_predict_proba, score_entropy

X_IRIS, Y_IRIS = load_iris(return_X_y=True)
Y2 = Y_IRIS.reshape(-1, 1).astype(float)
W1 = np.ones(len(Y_IRIS))


def _forest(seed, n_trees=5):
    return build_forest(X_IRIS, Y2, W1, n_trees=n_trees, K=2, n_min=2,
                        score=score_entropy, seed=seed)


def _same(a, b):
    return all(np.array_equal(fa, fb, equal_nan=True) for fa, fb in zip(a, b))


def test_same_seed_gives_same_trees_different_seed_gives_different_trees():
    a, b, c = _forest(7), _forest(7), _forest(8)
    assert len(a) == 5
    assert all(_same(ta, tb) for ta, tb in zip(a, b))
    assert not all(_same(ta, tc) for ta, tc in zip(a, c))


def test_predict_proba_has_shape_n_by_classes_with_vote_shares():
    trees = _forest(0, n_trees=4)
    p = forest_predict_proba(trees, X_IRIS[:10], n_classes=3)
    assert p.shape == (10, 3)
    # Vote shares from 4 trees: multiples of 1/4, summing to 1 per row.
    np.testing.assert_array_equal(p * 4, np.round(p * 4))
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    # Columns for classes that are never voted for still exist (n_classes > classes seen).
    assert forest_predict_proba(trees, X_IRIS[:1], n_classes=5).shape == (1, 5)


def test_tied_vote_in_leaf_goes_to_smallest_class_index():
    # Two rows with equal X and classes 2 and 1: all attributes are constant, so the
    # root is a leaf with weights [0, 1, 1]. Classes 1 and 2 tie, the vote goes to 1.
    X = np.array([[0.5, 3.0], [0.5, 3.0]])
    y = np.array([[2.0], [1.0]])
    trees = build_forest(X, y, np.ones(2), n_trees=3, K=1, n_min=2,
                         score=score_entropy, seed=0)
    np.testing.assert_array_equal(forest_predict_proba(trees, X, n_classes=3),
                                  [[0, 1, 0], [0, 1, 0]])
