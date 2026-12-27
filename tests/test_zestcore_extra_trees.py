"""zestcore.extra_trees: split score functions (ADR 0004 option 1c, claim 3a).

The `paper` score = 2I/(Hs+Hc), Geurts, Ernst, Wehenkel (2006) Appendix A p. 29
(normalization from Wehenkel & Pavella 1991). The `entropy` score = information gain I
alone, which sklearn criterion="entropy" maximizes. Entropy in bits (log2).

Contract (ADR 0004 option 2a): y has shape (n, 1), w = row weights (n,),
left = boolean mask (n,) for the left side of the split."""
import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from tree_compare import assert_close
from zestcore.extra_trees import score_entropy, score_paper

SCORES = [score_entropy, score_paper]

X_IRIS, Y_IRIS = load_iris(return_X_y=True)
Y2 = Y_IRIS.reshape(-1, 1).astype(float)
W1 = np.ones(len(Y_IRIS))
N = len(Y_IRIS)


def _entropy_brute(y, w):
    """Weighted class entropy in bits, with a plain Python loop."""
    total = sum(w)
    h = 0.0
    for c in set(y.tolist()):
        p = sum(wi for yi, wi in zip(y, w) if yi == c) / total
        h -= p * np.log2(p)
    return h


def _score_brute(y, w, left):
    """Weighted (I, 2I/(Hs+Hc)), the Appendix A formula of Geurts 2006."""
    w_l, w_r = w[left], w[~left]
    total = w.sum()
    hc = _entropy_brute(y, w)
    i = (hc - w_l.sum() / total * _entropy_brute(y[left], w_l)
         - w_r.sum() / total * _entropy_brute(y[~left], w_r))
    hs = _entropy_brute(left.astype(int), w)
    return i, 2 * i / (hs + hc)


SPLITS = {
    "petal_length<2.45": X_IRIS[:, 2] < 2.45,   # separates setosa perfectly
    "sepal_length<5.8": X_IRIS[:, 0] < 5.8,     # mixed split
    "petal_width<1.75": X_IRIS[:, 3] < 1.75,
}


@pytest.mark.parametrize("name", SPLITS)
def test_score_equals_brute_force(name):
    left = SPLITS[name]
    assert_close([score_entropy(Y2, W1, left), score_paper(Y2, W1, left)],
                 _score_brute(Y_IRIS, W1, left))


@pytest.mark.parametrize("name", SPLITS)
def test_weighted_score_equals_brute_force(name):
    left = SPLITS[name]
    w = np.random.default_rng(0).uniform(0.1, 3.0, N)
    assert_close([score_entropy(Y2, w, left), score_paper(Y2, w, left)],
                 _score_brute(Y_IRIS, w, left))


def test_perfect_iris_split():
    # This split separates setosa (50 of 150): Hc = log2(3), and all of the split
    # information is class information, so I = Hs = H(1/3, 2/3).
    left = SPLITS["petal_length<2.45"]
    hs = -(1 / 3 * np.log2(1 / 3) + 2 / 3 * np.log2(2 / 3))
    assert_close([score_entropy(Y2, W1, left), score_paper(Y2, W1, left)],
                 [hs, 2 * hs / (hs + np.log2(3))])


def test_entropy_equals_sklearn_gain():
    """The entropy mode vs sklearn DecisionTreeClassifier(criterion="entropy"):
    gain = parent impurity - weighted average of child impurities, read from tree_.
    sklearn's root impurity = log2(3), so sklearn also uses log2."""
    x = X_IRIS[:, [0]]
    t = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=0)
    tree = t.fit(x, Y_IRIS).tree_
    imp, n_node = tree.impurity, tree.weighted_n_node_samples
    gain_skl = imp[0] - (n_node[1] * imp[1] + n_node[2] * imp[2]) / n_node[0]
    left = x[:, 0] <= tree.threshold[0]
    assert_close(score_entropy(Y2, W1, left), gain_skl)


@pytest.mark.parametrize("score", SCORES)
def test_weight_two_equals_duplicated_row(score):
    left = SPLITS["sepal_length<5.8"]
    idx = np.array([0, 60, 61, 120])
    w = W1.copy()
    w[idx] = 2.0
    y_dup = np.vstack([Y2, Y2[idx]])
    left_dup = np.concatenate([left, left[idx]])
    assert_close(score(Y2, w, left), score(y_dup, np.ones(len(y_dup)), left_dup))


@pytest.mark.parametrize("score", SCORES)
def test_weight_scale_does_not_change_score(score):
    left = SPLITS["sepal_length<5.8"]
    assert_close(score(Y2, 3.5 * W1, left), score(Y2, W1, left))


@pytest.mark.parametrize("col", range(4))
@pytest.mark.parametrize("q", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_paper_score_between_0_and_1(col, q):
    x = X_IRIS[:, col]
    left = x < np.quantile(x, q)
    assert 0 < left.sum() < N
    assert 0.0 <= score_paper(Y2, W1, left) <= 1.0


@pytest.mark.parametrize("score", SCORES)
def test_pure_node_scores_zero(score):
    y = np.zeros((10, 1))
    assert_close(score(y, np.ones(10), np.arange(10) < 4), 0.0)


# --- rejected input -------------------------------------------------------------

@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("left", [np.zeros(N, bool), np.ones(N, bool)])
def test_split_with_empty_side_rejected(score, left):
    # The paper does not cover an empty side (Hs = 0). Decision: reject (ADR 0004).
    with pytest.raises(ValueError, match="empty"):
        score(Y2, W1, left)


@pytest.mark.parametrize("score", SCORES)
def test_w_with_zero_rejected(score):
    # w > 0 (ADR 0004): a row with weight 0 contributes nothing, so the caller drops
    # it first. A side that has rows then always has weight.
    w = W1.copy()
    w[7] = 0.0
    with pytest.raises(ValueError, match="positive"):
        score(Y2, w, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_one_dimensional_y_rejected(score):
    with pytest.raises(ValueError, match=r"\(n, 1\)"):
        score(Y_IRIS.astype(float), W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_multi_label_y_rejected(score):
    with pytest.raises(ValueError, match="multi-label"):
        score(np.hstack([Y2, Y2]), W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_fractional_y_rejected(score):
    y = Y2.copy()
    y[3, 0] = 0.7                      # class code is not an integer
    with pytest.raises(ValueError, match="integers"):
        score(y, W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_negative_y_rejected(score):
    y = Y2.copy()
    y[3, 0] = -1.0
    with pytest.raises(ValueError, match="integers"):
        score(y, W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_nan_y_rejected(score):
    # Orange uses NaN for a missing class.
    y = Y2.copy()
    y[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        score(y, W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_integral_float_y_accepted(score):
    # Orange's Table.Y is float64: class codes arrive as 0., 1., 2.
    left = SPLITS["sepal_length<5.8"]
    assert_close(score(Y2, W1, left), score(Y_IRIS.reshape(-1, 1), W1, left))


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("w", [np.ones(N - 1), -W1], ids=["length", "negative"])
def test_wrong_weights_rejected(score, w):
    with pytest.raises(ValueError, match="w"):
        score(Y2, w, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("left", [SPLITS["sepal_length<5.8"][:-1],
                                  SPLITS["sepal_length<5.8"].astype(int)],
                         ids=["length", "not_boolean"])
def test_wrong_left_rejected(score, left):
    with pytest.raises(ValueError, match="left"):
        score(Y2, W1, left)
