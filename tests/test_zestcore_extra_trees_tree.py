"""zestcore.extra_trees: a single tree (ADR 0004 options 2a, 4c, claim 3a).

Tested here are the deterministic properties of the tree (accuracy is not tested):
thresholds within the node range, the stopping rule, the choice of the highest-scoring
split, and prediction.

Implementation choices (ADR 0004, "Decisions made during implementation"):
- K attributes are drawn without replacement from the attributes that are not constant
  at the node (Geurts 2006, Table 6), constant = max == min exactly.
- The threshold is drawn from [min, max), replaced by min if it equals max, and
  x <= t goes left (the sklearn 1.5.2 rule, _splitter.pyx), so neither side is ever
  empty."""
import numpy as np
import pytest
from sklearn.datasets import load_iris

from tree_compare import assert_close
from zestcore.extra_trees import (Tree, build_tree, predict_proba, propose_extra_trees,
                                  score_entropy, score_paper, stop_extra_trees)

X_IRIS, Y_IRIS = load_iris(return_X_y=True)
Y2 = Y_IRIS.reshape(-1, 1).astype(float)
W1 = np.ones(len(Y_IRIS))
N = len(Y_IRIS)
SEEDS = range(10)


def _fit(seed, n_min=2, score=score_entropy, X=X_IRIS, w=W1):
    return build_tree(X, Y2, w, score=score, propose_splits=propose_extra_trees(2),
                      should_stop=stop_extra_trees(n_min),
                      rng=np.random.default_rng(seed))


def _rows_per_node(tree, X):
    """Indices of the rows of X that reach each node, walking the tree from the root.
    Relies on the Tree contract: a parent always has a smaller index than its children."""
    rows = {0: np.arange(len(X))}
    for node in range(len(tree.feature)):
        if tree.left[node] < 0:
            continue
        r = rows[node]
        go_left = X[r, tree.feature[node]] <= tree.threshold[node]
        rows[tree.left[node]], rows[tree.right[node]] = r[go_left], r[~go_left]
    return rows


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("score", [score_entropy, score_paper])
def test_threshold_in_node_range_and_children_not_empty(seed, score):
    tree = _fit(seed, score=score)
    rows = _rows_per_node(tree, X_IRIS)
    for node in np.flatnonzero(tree.left >= 0):
        x = X_IRIS[rows[node], tree.feature[node]]
        assert x.min() <= tree.threshold[node] < x.max()
        assert len(rows[tree.left[node]]) > 0 and len(rows[tree.right[node]]) > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_node_value_equals_class_weight_sums(seed):
    w = np.random.default_rng(seed).uniform(0.1, 3.0, N)
    tree = _fit(seed, w=w)
    rows = _rows_per_node(tree, X_IRIS)
    expected = np.array([np.bincount(Y_IRIS[rows[i]], weights=w[rows[i]], minlength=3)
                         for i in range(len(tree.feature))])
    assert_close(tree.value, expected)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_min", [2, 5, 20])
def test_every_leaf_meets_stopping_rule(seed, n_min):
    tree = _fit(seed, n_min=n_min)
    rows = _rows_per_node(tree, X_IRIS)
    for node in np.flatnonzero(tree.left < 0):
        r = rows[node]
        pure = len(np.unique(Y_IRIS[r])) == 1
        constant = np.all(X_IRIS[r].max(axis=0) == X_IRIS[r].min(axis=0))
        assert pure or len(r) < n_min or constant


@pytest.mark.parametrize("seed", SEEDS)
def test_internal_node_does_not_meet_stopping_rule(seed):
    n_min = 5
    tree = _fit(seed, n_min=n_min)
    rows = _rows_per_node(tree, X_IRIS)
    for node in np.flatnonzero(tree.left >= 0):
        r = rows[node]
        assert len(r) >= n_min and len(np.unique(Y_IRIS[r])) > 1
        assert np.any(X_IRIS[r].max(axis=0) > X_IRIS[r].min(axis=0))


# At the iris root, entropy picks (0, 5.8) and paper picks (2, 5.1), so this test also
# checks that the score argument is really used.
@pytest.mark.parametrize("score, winner", [(score_entropy, (0, 5.8)),
                                           (score_paper, (2, 5.1))])
def test_chosen_split_has_highest_score(score, winner):
    candidates = [(0, 5.8), (2, 5.1), (1, 3.0)]
    tree = build_tree(X_IRIS, Y2, W1, score=score,
                      propose_splits=lambda X, y, w, rng: candidates,
                      should_stop=stop_extra_trees(N),   # only the root is split
                      rng=np.random.default_rng(0))
    scores = [score(Y2, W1, X_IRIS[:, f] <= t) for f, t in candidates]
    assert candidates[int(np.argmax(scores))] == winner
    assert (tree.feature[0], tree.threshold[0]) == winner
    assert len(tree.feature) == 3


def test_propose_only_non_constant_attributes_without_replacement():
    X = np.column_stack([X_IRIS[:, 0], np.full(N, 7.0), X_IRIS[:, 2], X_IRIS[:, 3]])
    # K = 2 < 3 non-constant attributes: two distinct attributes, column 1 never takes
    # part, and over 10 seeds all three non-constant attributes get picked.
    propose = propose_extra_trees(2)
    seen = set()
    for seed in SEEDS:
        features = [f for f, _ in propose(X, Y2, W1, np.random.default_rng(seed))]
        assert len(features) == 2 and len(set(features)) == 2 and 1 not in features
        seen.update(features)
    assert seen == {0, 2, 3}
    # K larger than the number of non-constant attributes: use all of them.
    candidates = propose_extra_trees(4)(X, Y2, W1, np.random.default_rng(0))
    assert sorted(f for f, _ in candidates) == [0, 2, 3]


def test_predict_proba_hand_built_tree():
    tree = Tree(feature=np.array([0, -1, -1]),
                threshold=np.array([1.0, np.nan, np.nan]),
                left=np.array([1, -1, -1]),
                right=np.array([2, -1, -1]),
                value=np.array([[3.0, 1.0], [3.0, 0.0], [0.0, 1.0]]))
    X = np.array([[0.5], [1.0], [2.0]])
    expected = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert_close(predict_proba(tree, X), expected)


@pytest.mark.parametrize("seed", SEEDS)
def test_full_tree_predicts_training_data(seed):
    # n_min=2: leaves are pure or have all attributes constant, so a training row lands
    # in a leaf whose majority class is that row's class, except duplicate rows with
    # different classes.
    tree = _fit(seed)
    proba = predict_proba(tree, X_IRIS)
    assert proba.shape == (N, 3)
    assert_close(proba.sum(axis=1), np.ones(N))
    _, idx, counts = np.unique(X_IRIS, axis=0, return_inverse=True, return_counts=True)
    unique = counts[idx.ravel()] == 1
    assert np.all(proba[unique].argmax(axis=1) == Y_IRIS[unique])


def test_same_seed_same_tree():
    a, b = _fit(3), _fit(3)
    for name in Tree._fields:
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True)


def test_n_min_above_n_gives_single_leaf():
    tree = _fit(0, n_min=N + 1)
    assert len(tree.feature) == 1 and tree.left[0] == -1
    assert_close(tree.value[0], [50, 50, 50])


def test_constant_X_gives_single_leaf():
    tree = _fit(0, X=np.ones((N, 4)))
    assert len(tree.feature) == 1 and tree.left[0] == -1


def test_tree_deeper_than_python_recursion_limit():
    # Threshold = the second largest value, so each split sends exactly one row right
    # and the depth is exactly n - 1, past Python's recursion limit (1000). Labels
    # alternate, so a node with >= 2 rows is never pure.
    n = 1500
    X = np.arange(float(n)).reshape(-1, 1)
    y = (np.arange(n) % 2).astype(float).reshape(-1, 1)

    def split_off_largest(X, y, w, rng):
        return [(0, float(np.sort(X[:, 0])[-2]))]

    tree = build_tree(X, y, np.ones(n), score=score_entropy,
                      propose_splits=split_off_largest, should_stop=stop_extra_trees(2),
                      rng=np.random.default_rng(0))
    m = len(tree.feature)
    assert m == 2 * n - 1
    depth = np.zeros(m, dtype=int)
    for node in np.flatnonzero(tree.left >= 0):
        kids = [tree.left[node], tree.right[node]]
        assert min(kids) > node
        depth[kids] = depth[node] + 1
    assert depth.max() == n - 1


# --- rejected input -------------------------------------------------------------

def test_nan_in_X_rejected():
    X = X_IRIS.copy()
    X[5, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _fit(0, X=X)


def test_w_with_zero_rejected():
    # A row with weight 0 used to pass validation and then fail inside the tree: the
    # threshold guarantees rows on both sides, but not weight (ADR 0004 review).
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([[0.0], [0.0], [1.0], [1.0]])
    with pytest.raises(ValueError, match="positive"):
        build_tree(X, y, np.array([1.0, 1.0, 0.0, 0.0]), score=score_paper,
                   propose_splits=propose_extra_trees(1),
                   should_stop=stop_extra_trees(2), rng=np.random.default_rng(0))


def test_is_discrete_all_false_accepted():
    tree = build_tree(X_IRIS, Y2, W1, score=score_entropy,
                      propose_splits=propose_extra_trees(2),
                      should_stop=stop_extra_trees(2), rng=np.random.default_rng(0),
                      is_discrete=np.zeros(4, bool))
    for name in Tree._fields:
        assert np.array_equal(getattr(tree, name), getattr(_fit(0), name), equal_nan=True)


def test_discrete_attribute_rejected():
    with pytest.raises(ValueError, match="discrete"):
        build_tree(X_IRIS, Y2, W1, score=score_entropy,
                   propose_splits=propose_extra_trees(2),
                   should_stop=stop_extra_trees(2), rng=np.random.default_rng(0),
                   is_discrete=np.array([False, True, False, False]))


@pytest.mark.parametrize("is_discrete", [np.zeros(99, bool), np.zeros(3, bool),
                                         np.zeros((4, 1), bool)],
                         ids=["too_long", "too_short", "two_dimensional"])
def test_is_discrete_wrong_shape_rejected(is_discrete):
    # is_discrete has one value per attribute, (p,). Any other shape means the caller
    # mapped the columns wrongly, so it is rejected even if all values are False.
    with pytest.raises(ValueError, match="is_discrete"):
        build_tree(X_IRIS, Y2, W1, score=score_entropy,
                   propose_splits=propose_extra_trees(2),
                   should_stop=stop_extra_trees(2), rng=np.random.default_rng(0),
                   is_discrete=is_discrete)
