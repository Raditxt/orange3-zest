"""Zest Extra Trees, pure NumPy (ADR 0004): split score functions, a single tree, and
an ensemble of M trees with majority voting.

Two score modes (ADR 0004 option 1c):
- `score_entropy`: information gain I, which sklearn criterion="entropy" maximizes.
  Used to compare with sklearn ExtraTreesClassifier.
- `score_paper`: 2I / (Hs + Hc), Geurts, Ernst, Wehenkel (2006), "Extremely
  randomized trees", Machine Learning 63(1), Appendix A p. 29. This normalization
  was proposed by Wehenkel & Pavella (1991).

Input contract (ADR 0004 option 2a): y has shape (n, 1) and holds integer class codes
>= 0 (float dtype allowed, NaN rejected), w is the row weights (n,), all > 0, left is a boolean mask (n,) for the left side. Entropy is in bits (log2); the paper does
not name a base, and the base changes neither the paper score nor the split order."""
from typing import NamedTuple

import numpy as np


def _validate_yw(y, w):
    y, w = np.asarray(y), np.asarray(w, dtype=float)
    if y.ndim != 2 or y.shape[1] < 1:
        raise ValueError(f"y must have shape (n, 1), got {y.shape}")
    if y.shape[1] > 1:
        raise ValueError(f"y with {y.shape[1]} columns: multi-label is not supported yet")
    # Class codes are checked by value, since Orange's Table.Y is float64 and the
    # codes arrive as 0., 1., 2. NaN (a missing class in Orange) is checked first
    # so the message is accurate.
    if np.isnan(y).any():
        raise ValueError("y contains NaN: drop rows with a missing class first")
    if np.any(y != np.floor(y)) or np.any(y < 0):
        raise ValueError("class codes in y must be integers >= 0")
    # w > 0 (ADR 0004): a row with weight 0 contributes nothing, so the caller drops
    # it first. A side that has rows then always has weight.
    if w.shape != (len(y),) or not np.all(w > 0):
        raise ValueError(f"w must have shape ({len(y)},) and be positive (> 0)")
    return y, w


def _validate_split(y, w, left):
    y, w = _validate_yw(y, w)
    left = np.asarray(left)
    n = len(y)
    if left.dtype != bool or left.shape != (n,):
        raise ValueError(f"left must be a boolean mask of shape ({n},)")
    # The paper does not cover an empty side (Hs = 0). A side with no rows is
    # rejected; the threshold picker keeps both sides non-empty (ADR 0004). Since
    # w > 0, a side with rows also has weight.
    if left.all() or not left.any():
        raise ValueError("a split with an empty side cannot be scored")
    return y[:, 0], w, left


def _entropy(y, w):
    """Weighted class entropy (bits) of class codes y and weights w."""
    _, codes = np.unique(y, return_inverse=True)
    p = np.bincount(codes, weights=w)
    p = p[p > 0] / w.sum()
    return float(-(p * np.log2(p)).sum())


def _gain_parts(y, w, left):
    """(I, Hs, Hc) for split `left` at node (y, w)."""
    y, w, left = _validate_split(y, w, left)
    total, w_left = w.sum(), w[left].sum()
    p_left = w_left / total
    hc = _entropy(y, w)
    h_children = (p_left * _entropy(y[left], w[left])
                  + (1 - p_left) * _entropy(y[~left], w[~left]))
    hs = _entropy(left, w)
    return hc - h_children, hs, hc


def score_entropy(y, w, left):
    """Information gain I (bits) of split `left`."""
    i, _, _ = _gain_parts(y, w, left)
    return i


def score_paper(y, w, left):
    """Geurts 2006 score: 2I / (Hs + Hc), always in [0, 1]. Hs > 0 because both sides
    hold rows with positive weight (checked in _validate_split), so the denominator
    is never zero."""
    i, hs, hc = _gain_parts(y, w, left)
    return 2 * i / (hs + hc)


class Tree(NamedTuple):
    """A tree as flat arrays, one row per node, like sklearn's tree_.

    Node 0 is the root, and a parent always has a smaller index than its children
    (pre-order). Leaf: feature = left = right = -1, threshold = NaN."""
    feature: np.ndarray    # (m,) int, attribute that is split
    threshold: np.ndarray  # (m,) float, x <= threshold goes left
    left: np.ndarray       # (m,) int, index of the left child
    right: np.ndarray      # (m,) int, index of the right child
    value: np.ndarray      # (m, n_classes) sum of weights per class at the node


def build_tree(X, y, w, *, score, propose_splits, should_stop, rng, is_discrete=None):
    """Build one tree, node by node in pre-order (ADR 0004 option 2a).

    score(y, w, left) -> float; propose_splits(X, y, w, rng) -> [(attribute, t), ...];
    should_stop(X, y, w) -> bool. All three are called with the data of one node. A
    node is split with the highest-scoring candidate (the first candidate on a tie).
    A node becomes a leaf when should_stop is true or there are no candidates.

    y holds class codes 0..C-1 with shape (n, 1); C = largest code + 1. w > 0, so
    every node that has rows also has weight.
    is_discrete (p,) is reserved for the next ExtDT members (ADR 0004 option 4c);
    the pilot accepts only continuous attributes."""
    y, w = _validate_yw(y, w)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError(f"X must have shape (n, p) with n = {len(y)}")
    if np.isnan(X).any():
        raise ValueError("X contains NaN; the Extra Trees pilot does not handle missing values yet")
    if is_discrete is not None:
        is_discrete = np.asarray(is_discrete)
        if is_discrete.shape != (X.shape[1],):
            raise ValueError(f"is_discrete must have shape ({X.shape[1]},), "
                             f"got {is_discrete.shape}")
        if np.any(is_discrete):
            raise ValueError("discrete attributes are not supported yet")
    codes = y[:, 0].astype(int)
    n_classes = int(codes.max()) + 1

    feature, threshold, left, right, value = [], [], [], [], []

    # A loop with an explicit stack: an Extra Trees tree can be deeper than Python's
    # recursion limit (1000). Stack item = (node rows, parent index, the parent's
    # child list to fill: left or right). The right child is pushed first, so the
    # left is processed first: pre-order node order, as in the recursive version.
    stack = [(np.arange(len(X)), -1, None)]
    while stack:
        rows, parent, side = stack.pop()
        node = len(feature)
        if side is not None:
            side[parent] = node
        feature.append(-1)
        threshold.append(np.nan)
        left.append(-1)
        right.append(-1)
        value.append(np.bincount(codes[rows], weights=w[rows], minlength=n_classes))
        Xn, yn, wn = X[rows], y[rows], w[rows]
        if should_stop(Xn, yn, wn):
            continue
        candidates = propose_splits(Xn, yn, wn, rng)
        if not candidates:
            continue
        scores = [score(yn, wn, Xn[:, f] <= t) for f, t in candidates]
        f, t = candidates[int(np.argmax(scores))]
        go_left = Xn[:, f] <= t
        feature[node], threshold[node] = f, t
        stack.append((rows[~go_left], node, right))
        stack.append((rows[go_left], node, left))

    return Tree(np.array(feature), np.array(threshold), np.array(left),
                np.array(right), np.array(value))


def _constant_features(X):
    """Mask (p,) of attributes that are constant at the node: max == min exactly. One
    definition for the candidate picker and the stopping rule."""
    return X.max(axis=0) == X.min(axis=0)


def propose_extra_trees(K):
    """Extra Trees split candidates: K attributes that are not constant at the node,
    drawn without replacement (Geurts 2006, Table 6), constant = max == min exactly.
    If fewer than K attributes are non-constant, all of them are used.

    The threshold is drawn uniformly from [min, max) and replaced by min if it equals
    max, with x <= t going left (the sklearn 1.5.2 rule, _splitter.pyx:785-792 and
    :1006), so neither side is ever empty. The paper writes [min, max] and does not
    cover an empty side (ADR 0004)."""
    def propose(X, y, w, rng):
        lo, hi = X.min(axis=0), X.max(axis=0)
        non_constant = np.flatnonzero(~_constant_features(X))
        chosen = rng.choice(non_constant, size=min(K, len(non_constant)), replace=False)
        candidates = []
        for f in chosen:
            t = rng.uniform(lo[f], hi[f])
            if t == hi[f]:
                t = lo[f]
            candidates.append((int(f), float(t)))
        return candidates
    return propose


def stop_extra_trees(n_min):
    """Stopping rule of Geurts 2006, Table 6: a leaf when |S| < n_min, all classes at
    the node are the same, or all attributes are constant. |S| is the number of rows
    (the sum of weights is not used)."""
    def should_stop(X, y, w):
        return (len(y) < n_min or np.all(y == y[0])
                or np.all(_constant_features(X)))
    return should_stop


def build_forest(X, y, w, *, n_trees, K, n_min, score, seed):
    """Ensemble of n_trees Extra Trees trees on all of (X, y, w), without bootstrap
    (Geurts 2006). Tree i uses default_rng(SeedSequence(seed).spawn(n_trees)[i]), so
    each tree has its own random stream that depends only on seed and i."""
    children = np.random.SeedSequence(seed).spawn(n_trees)
    return [build_tree(X, y, w, score=score, propose_splits=propose_extra_trees(K),
                       should_stop=stop_extra_trees(n_min),
                       rng=np.random.default_rng(child))
            for child in children]


def forest_predict_proba(trees, X, n_classes):
    """Share of trees that vote for each class, (n, n_classes). Each tree gives one
    vote: the class with the largest proportion in its leaf, ties to the smallest
    class index (argmax). This is the majority voting of Geurts 2006 (§2.1); with
    pure leaves the result equals sklearn's average of tree probabilities (ADR 0004,
    claim 3b)."""
    X = np.asarray(X, dtype=float)
    votes = np.zeros((len(X), n_classes))
    rows = np.arange(len(X))
    for tree in trees:
        votes[rows, np.argmax(predict_proba(tree, X), axis=1)] += 1
    return votes / len(trees)


def predict_proba(tree, X):
    """Class weight proportions in the leaf each row of X lands in, (n, n_classes)."""
    X = np.asarray(X, dtype=float)
    node = np.zeros(len(X), dtype=int)
    while True:
        rows = np.flatnonzero(tree.left[node] >= 0)
        if len(rows) == 0:
            break
        node_idx = node[rows]
        go_left = X[rows, tree.feature[node_idx]] <= tree.threshold[node_idx]
        node[rows] = np.where(go_left, tree.left[node_idx], tree.right[node_idx])
    value = tree.value[node]
    return value / value.sum(axis=1, keepdims=True)
