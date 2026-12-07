"""zestcore.extra_trees: fungsi skor split (ADR 0004 opsi 1c, klaim 3a).

Skor `paper` = 2I/(Hs+Hc), Geurts, Ernst, Wehenkel (2006) Appendix A hlm. 29
(normalisasi dari Wehenkel & Pavella 1991). Skor `entropy` = information gain I saja,
yang dimaksimalkan sklearn criterion="entropy". Entropi dalam bit (log2).

Kontrak (ADR 0004 opsi 2a): y berbentuk (n, 1), w = bobot baris (n,),
left = mask boolean (n,) untuk sisi kiri split."""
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


def _entropi_brute(y, w):
    """Entropi kelas berbobot dalam bit, dengan loop Python biasa."""
    total = sum(w)
    h = 0.0
    for c in set(y.tolist()):
        p = sum(wi for yi, wi in zip(y, w) if yi == c) / total
        h -= p * np.log2(p)
    return h


def _skor_brute(y, w, left):
    """(I, 2I/(Hs+Hc)) berbobot, rumus Appendix A Geurts 2006."""
    w_l, w_r = w[left], w[~left]
    total = w.sum()
    hc = _entropi_brute(y, w)
    i = (hc - w_l.sum() / total * _entropi_brute(y[left], w_l)
         - w_r.sum() / total * _entropi_brute(y[~left], w_r))
    hs = _entropi_brute(left.astype(int), w)
    return i, 2 * i / (hs + hc)


SPLITS = {
    "petal_length<2.45": X_IRIS[:, 2] < 2.45,   # memisahkan setosa sempurna
    "sepal_length<5.8": X_IRIS[:, 0] < 5.8,     # split campur
    "petal_width<1.75": X_IRIS[:, 3] < 1.75,
}


@pytest.mark.parametrize("name", SPLITS)
def test_skor_sama_dengan_brute_force(name):
    left = SPLITS[name]
    assert_close([score_entropy(Y2, W1, left), score_paper(Y2, W1, left)],
                 _skor_brute(Y_IRIS, W1, left))


@pytest.mark.parametrize("name", SPLITS)
def test_skor_berbobot_sama_dengan_brute_force(name):
    left = SPLITS[name]
    w = np.random.default_rng(0).uniform(0.1, 3.0, N)
    assert_close([score_entropy(Y2, w, left), score_paper(Y2, w, left)],
                 _skor_brute(Y_IRIS, w, left))


def test_split_sempurna_iris():
    # Split ini memisahkan setosa (50 dari 150): Hc = log2(3), dan semua
    # informasi split adalah informasi kelas, jadi I = Hs = H(1/3, 2/3).
    left = SPLITS["petal_length<2.45"]
    hs = -(1 / 3 * np.log2(1 / 3) + 2 / 3 * np.log2(2 / 3))
    assert_close([score_entropy(Y2, W1, left), score_paper(Y2, W1, left)],
                 [hs, 2 * hs / (hs + np.log2(3))])


def test_entropy_sama_dengan_gain_sklearn():
    """Mode entropy vs sklearn DecisionTreeClassifier(criterion="entropy"):
    gain = impurity induk - rata-rata berbobot impurity anak, dibaca dari tree_.
    Impurity akar sklearn = log2(3), jadi sklearn juga memakai log2."""
    x = X_IRIS[:, [0]]
    t = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=0)
    tree = t.fit(x, Y_IRIS).tree_
    imp, n_node = tree.impurity, tree.weighted_n_node_samples
    gain_skl = imp[0] - (n_node[1] * imp[1] + n_node[2] * imp[2]) / n_node[0]
    left = x[:, 0] <= tree.threshold[0]
    assert_close(score_entropy(Y2, W1, left), gain_skl)


@pytest.mark.parametrize("score", SCORES)
def test_bobot_dua_sama_dengan_baris_digandakan(score):
    left = SPLITS["sepal_length<5.8"]
    idx = np.array([0, 60, 61, 120])
    w = W1.copy()
    w[idx] = 2.0
    y_dup = np.vstack([Y2, Y2[idx]])
    left_dup = np.concatenate([left, left[idx]])
    assert_close(score(Y2, w, left), score(y_dup, np.ones(len(y_dup)), left_dup))


@pytest.mark.parametrize("score", SCORES)
def test_skala_bobot_tidak_mengubah_skor(score):
    left = SPLITS["sepal_length<5.8"]
    assert_close(score(Y2, 3.5 * W1, left), score(Y2, W1, left))


@pytest.mark.parametrize("col", range(4))
@pytest.mark.parametrize("q", [0.1, 0.3, 0.5, 0.7, 0.9])
def test_skor_paper_di_antara_0_dan_1(col, q):
    x = X_IRIS[:, col]
    left = x < np.quantile(x, q)
    assert 0 < left.sum() < N
    assert 0.0 <= score_paper(Y2, W1, left) <= 1.0


@pytest.mark.parametrize("score", SCORES)
def test_node_murni_skor_nol(score):
    y = np.zeros((10, 1))
    assert_close(score(y, np.ones(10), np.arange(10) < 4), 0.0)


# --- input ditolak -------------------------------------------------------------

@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("left", [np.zeros(N, bool), np.ones(N, bool)])
def test_split_dengan_sisi_kosong_ditolak(score, left):
    # Paper tidak membahas sisi kosong (Hs = 0). Keputusan: tolak (ADR 0004).
    with pytest.raises(ValueError, match="kosong"):
        score(Y2, W1, left)


@pytest.mark.parametrize("score", SCORES)
def test_w_berisi_nol_ditolak(score):
    # w > 0 (ADR 0004): baris berbobot 0 tidak menyumbang apa pun, jadi pemanggil
    # membuangnya dulu. Dengan begitu sisi yang punya baris pasti punya bobot.
    w = W1.copy()
    w[7] = 0.0
    with pytest.raises(ValueError, match="positif"):
        score(Y2, w, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_y_satu_dimensi_ditolak(score):
    with pytest.raises(ValueError, match=r"\(n, 1\)"):
        score(Y_IRIS.astype(float), W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_y_multi_label_ditolak(score):
    with pytest.raises(ValueError, match="multi-label"):
        score(np.hstack([Y2, Y2]), W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_y_pecahan_ditolak(score):
    y = Y2.copy()
    y[3, 0] = 0.7                      # kode kelas bukan bilangan bulat
    with pytest.raises(ValueError, match="bilangan bulat"):
        score(y, W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_y_negatif_ditolak(score):
    y = Y2.copy()
    y[3, 0] = -1.0
    with pytest.raises(ValueError, match="bilangan bulat"):
        score(y, W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_y_nan_ditolak(score):
    # Orange memakai NaN untuk kelas yang hilang.
    y = Y2.copy()
    y[3, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        score(y, W1, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
def test_y_float_bulat_diterima(score):
    # Table.Y dari Orange bertipe float64: kode kelas datang sebagai 0., 1., 2.
    left = SPLITS["sepal_length<5.8"]
    assert_close(score(Y2, W1, left), score(Y_IRIS.reshape(-1, 1), W1, left))


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("w", [np.ones(N - 1), -W1], ids=["panjang", "negatif"])
def test_bobot_salah_ditolak(score, w):
    with pytest.raises(ValueError, match="w"):
        score(Y2, w, SPLITS["sepal_length<5.8"])


@pytest.mark.parametrize("score", SCORES)
@pytest.mark.parametrize("left", [SPLITS["sepal_length<5.8"][:-1],
                                  SPLITS["sepal_length<5.8"].astype(int)],
                         ids=["panjang", "bukan_boolean"])
def test_left_salah_ditolak(score, left):
    with pytest.raises(ValueError, match="left"):
        score(Y2, W1, left)
