"""zestcore.extra_trees, tiket 1: fungsi skor split (ADR 0004 opsi 1c, klaim 3a).

Skor `paper` = 2I/(Hs+Hc) dari Geurts, Ernst, Wehenkel (2006), Appendix A hlm. 29
(normalisasi Wehenkel & Pavella 1991). Skor `entropy` = information gain I saja,
yang dimaksimalkan sklearn criterion="entropy". Entropi dalam bit (log2).

Kontrak (ADR 0004 opsi 2a): y berbentuk (n, 1), w = bobot baris (n,),
left = mask boolean (n,) untuk sisi kiri split."""
import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from zestcore.extra_trees import score_entropy, score_paper

X_IRIS, Y_IRIS = load_iris(return_X_y=True)
Y2 = Y_IRIS.reshape(-1, 1).astype(float)
W1 = np.ones(len(Y_IRIS))


def _entropi_brute(y):
    """Entropi kelas dalam bit, dihitung dengan loop Python biasa."""
    n = len(y)
    h = 0.0
    for c in set(y.tolist()):
        p = sum(1 for v in y if v == c) / n
        h -= p * np.log2(p)
    return h


def _skor_brute(y, left):
    n, n_l = len(y), int(left.sum())
    hc = _entropi_brute(y)
    i = hc - n_l / n * _entropi_brute(y[left]) - (n - n_l) / n * _entropi_brute(y[~left])
    hs = _entropi_brute(left.astype(int))
    return i, 2 * i / (hs + hc)


SPLITS = {
    "petal_length<2.45": X_IRIS[:, 2] < 2.45,   # memisahkan setosa sempurna
    "sepal_length<5.8": X_IRIS[:, 0] < 5.8,     # split campur
    "petal_width<1.75": X_IRIS[:, 3] < 1.75,
}


@pytest.mark.parametrize("name", SPLITS)
def test_skor_sama_dengan_brute_force(name):
    left = SPLITS[name]
    i, paper = _skor_brute(Y_IRIS, left)
    got = np.array([score_entropy(Y2, W1, left), score_paper(Y2, W1, left)])
    maks = float(np.max(np.abs(got - [i, paper])))
    assert np.allclose(got, [i, paper], rtol=0, atol=1e-12), f"maks {maks:.3g}"


def test_angka_iris_contoh():
    # Angka dari contoh di thread: Hc = log2(3), I = Hs = H(1/3, 2/3).
    left = SPLITS["petal_length<2.45"]
    hs = -(1 / 3 * np.log2(1 / 3) + 2 / 3 * np.log2(2 / 3))
    assert np.isclose(score_entropy(Y2, W1, left), hs, rtol=0, atol=1e-12)
    assert np.isclose(score_paper(Y2, W1, left), 2 * hs / (hs + np.log2(3)),
                      rtol=0, atol=1e-12)


def test_entropy_sama_dengan_gain_sklearn():
    """Mode entropy vs sklearn DecisionTreeClassifier(criterion="entropy"):
    gain = impurity induk - rata-rata berbobot impurity anak, dibaca dari tree_.
    Sekaligus memastikan sklearn juga memakai log2."""
    x = X_IRIS[:, [0]]
    t = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=0)
    tree = t.fit(x, Y_IRIS).tree_
    imp, n_node = tree.impurity, tree.weighted_n_node_samples
    gain_skl = imp[0] - (n_node[1] * imp[1] + n_node[2] * imp[2]) / n_node[0]
    left = x[:, 0] <= tree.threshold[0]
    got = score_entropy(Y2, W1, left)
    assert np.isclose(got, gain_skl, rtol=0, atol=1e-12), f"selisih {abs(got - gain_skl):.3g}"


@pytest.mark.parametrize("score", [score_entropy, score_paper])
def test_bobot_dua_sama_dengan_baris_digandakan(score):
    left = SPLITS["sepal_length<5.8"]
    idx = np.array([0, 60, 61, 120])
    w = W1.copy()
    w[idx] = 2.0
    y_dup = np.vstack([Y2, Y2[idx]])
    left_dup = np.concatenate([left, left[idx]])
    expected = score(y_dup, np.ones(len(y_dup)), left_dup)
    assert np.isclose(score(Y2, w, left), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("score", [score_entropy, score_paper])
def test_skala_bobot_tidak_mengubah_skor(score):
    left = SPLITS["sepal_length<5.8"]
    assert np.isclose(score(Y2, 3.5 * W1, left), score(Y2, W1, left), rtol=0, atol=1e-12)


def test_skor_paper_di_antara_0_dan_1():
    rng = np.random.default_rng(0)
    for _ in range(200):
        left = X_IRIS[:, rng.integers(4)] < rng.uniform(4.4, 7.8)
        if 0 < left.sum() < len(left):
            assert 0.0 <= score_paper(Y2, W1, left) <= 1.0


@pytest.mark.parametrize("score", [score_entropy, score_paper])
def test_node_murni_skor_nol(score):
    y = np.zeros((10, 1))
    left = np.arange(10) < 4
    assert score(y, np.ones(10), left) == 0.0


@pytest.mark.parametrize("score", [score_entropy, score_paper])
@pytest.mark.parametrize("left", [np.zeros(150, bool), np.ones(150, bool)])
def test_split_dengan_sisi_kosong_ditolak(score, left):
    # Paper tidak membahas sisi kosong (Hs = 0); keputusan kita: tolak.
    with pytest.raises(ValueError, match="kosong"):
        score(Y2, W1, left)


@pytest.mark.parametrize("score", [score_entropy, score_paper])
def test_y_satu_dimensi_ditolak(score):
    with pytest.raises(ValueError, match=r"\(n, 1\)"):
        score(Y_IRIS.astype(float), W1, SPLITS["sepal_length<5.8"])
