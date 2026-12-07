"""zestcore.extra_trees: satu pohon (ADR 0004 opsi 2a, 4c, klaim 3a).

Yang diuji di sini sifat deterministik pohon, bukan akurasi: threshold di dalam
rentang node, aturan berhenti, pilihan split dengan skor tertinggi, dan prediksi.

Pilihan implementasi (ADR 0004, "Decisions made during implementation"):
- K atribut diundi tanpa pengembalian dari atribut yang tidak konstan di node
  (Geurts 2006, Table 6), konstan = max == min persis.
- Threshold diundi di [min, max), diganti min bila tepat max, dan x <= t ke kiri
  (aturan sklearn 1.5.2, _splitter.pyx), jadi kedua sisi tidak pernah kosong."""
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
    """Indeks baris X yang sampai di tiap node, dengan menelusuri pohon dari akar.
    Mengandalkan kontrak Tree: induk selalu berindeks lebih kecil dari anaknya."""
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
def test_threshold_di_rentang_node_dan_anak_tidak_kosong(seed, score):
    tree = _fit(seed, score=score)
    rows = _rows_per_node(tree, X_IRIS)
    for node in np.flatnonzero(tree.left >= 0):
        x = X_IRIS[rows[node], tree.feature[node]]
        assert x.min() <= tree.threshold[node] < x.max()
        assert len(rows[tree.left[node]]) > 0 and len(rows[tree.right[node]]) > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_value_node_sama_dengan_jumlah_bobot_kelas(seed):
    w = np.random.default_rng(seed).uniform(0.1, 3.0, N)
    tree = _fit(seed, w=w)
    rows = _rows_per_node(tree, X_IRIS)
    expected = np.array([np.bincount(Y_IRIS[rows[i]], weights=w[rows[i]], minlength=3)
                         for i in range(len(tree.feature))])
    assert_close(tree.value, expected)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("n_min", [2, 5, 20])
def test_setiap_daun_memenuhi_aturan_berhenti(seed, n_min):
    tree = _fit(seed, n_min=n_min)
    rows = _rows_per_node(tree, X_IRIS)
    for node in np.flatnonzero(tree.left < 0):
        r = rows[node]
        murni = len(np.unique(Y_IRIS[r])) == 1
        konstan = np.all(X_IRIS[r].max(axis=0) == X_IRIS[r].min(axis=0))
        assert murni or len(r) < n_min or konstan


@pytest.mark.parametrize("seed", SEEDS)
def test_node_internal_tidak_memenuhi_aturan_berhenti(seed):
    n_min = 5
    tree = _fit(seed, n_min=n_min)
    rows = _rows_per_node(tree, X_IRIS)
    for node in np.flatnonzero(tree.left >= 0):
        r = rows[node]
        assert len(r) >= n_min and len(np.unique(Y_IRIS[r])) > 1
        assert np.any(X_IRIS[r].max(axis=0) > X_IRIS[r].min(axis=0))


# Di akar iris, entropy memilih (0, 5.8) dan paper memilih (2, 5.1), jadi tes ini
# juga memastikan argumen score benar-benar dipakai.
@pytest.mark.parametrize("score, pemenang", [(score_entropy, (0, 5.8)),
                                             (score_paper, (2, 5.1))])
def test_split_terpilih_adalah_skor_tertinggi(score, pemenang):
    kandidat = [(0, 5.8), (2, 5.1), (1, 3.0)]
    tree = build_tree(X_IRIS, Y2, W1, score=score,
                      propose_splits=lambda X, y, w, rng: kandidat,
                      should_stop=stop_extra_trees(N),   # hanya akar yang di-split
                      rng=np.random.default_rng(0))
    skor = [score(Y2, W1, X_IRIS[:, f] <= t) for f, t in kandidat]
    assert kandidat[int(np.argmax(skor))] == pemenang
    assert (tree.feature[0], tree.threshold[0]) == pemenang
    assert len(tree.feature) == 3


def test_propose_hanya_atribut_tidak_konstan_tanpa_pengembalian():
    X = np.column_stack([X_IRIS[:, 0], np.full(N, 7.0), X_IRIS[:, 2], X_IRIS[:, 3]])
    # K = 2 < 3 atribut tidak konstan: dua atribut berbeda, kolom 1 tidak pernah ikut,
    # dan dalam 10 seed ketiga atribut tidak konstan pernah terpilih.
    propose = propose_extra_trees(2)
    pernah = set()
    for seed in SEEDS:
        fitur = [f for f, _ in propose(X, Y2, W1, np.random.default_rng(seed))]
        assert len(fitur) == 2 and len(set(fitur)) == 2 and 1 not in fitur
        pernah.update(fitur)
    assert pernah == {0, 2, 3}
    # K lebih besar dari jumlah atribut tidak konstan: pakai semua yang ada.
    kandidat = propose_extra_trees(4)(X, Y2, W1, np.random.default_rng(0))
    assert sorted(f for f, _ in kandidat) == [0, 2, 3]


def test_predict_proba_pohon_buatan_tangan():
    tree = Tree(feature=np.array([0, -1, -1]),
                threshold=np.array([1.0, np.nan, np.nan]),
                left=np.array([1, -1, -1]),
                right=np.array([2, -1, -1]),
                value=np.array([[3.0, 1.0], [3.0, 0.0], [0.0, 1.0]]))
    X = np.array([[0.5], [1.0], [2.0]])
    expected = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert_close(predict_proba(tree, X), expected)


@pytest.mark.parametrize("seed", SEEDS)
def test_prediksi_data_latih_pohon_penuh(seed):
    # n_min=2: daun murni atau semua atribut konstan, jadi baris latih jatuh ke daun
    # yang kelas mayoritasnya kelas baris itu, kecuali baris kembar beda kelas.
    tree = _fit(seed)
    proba = predict_proba(tree, X_IRIS)
    assert proba.shape == (N, 3)
    assert_close(proba.sum(axis=1), np.ones(N))
    _, idx, counts = np.unique(X_IRIS, axis=0, return_inverse=True, return_counts=True)
    unik = counts[idx.ravel()] == 1
    assert np.all(proba[unik].argmax(axis=1) == Y_IRIS[unik])


def test_seed_sama_pohon_sama():
    a, b = _fit(3), _fit(3)
    for name in Tree._fields:
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True)


def test_n_min_lebih_dari_n_jadi_satu_daun():
    tree = _fit(0, n_min=N + 1)
    assert len(tree.feature) == 1 and tree.left[0] == -1
    assert_close(tree.value[0], [50, 50, 50])


def test_X_konstan_jadi_satu_daun():
    tree = _fit(0, X=np.ones((N, 4)))
    assert len(tree.feature) == 1 and tree.left[0] == -1


def test_pohon_lebih_dalam_dari_batas_rekursi_python():
    # Threshold = nilai terbesar kedua, jadi tiap split melepas tepat satu baris ke
    # kanan dan kedalaman pasti n - 1, melewati batas rekursi Python (1000). Label
    # selang-seling, jadi node dengan >= 2 baris tidak pernah murni.
    n = 1500
    X = np.arange(float(n)).reshape(-1, 1)
    y = (np.arange(n) % 2).astype(float).reshape(-1, 1)

    def lepas_terbesar(X, y, w, rng):
        return [(0, float(np.sort(X[:, 0])[-2]))]

    tree = build_tree(X, y, np.ones(n), score=score_entropy,
                      propose_splits=lepas_terbesar, should_stop=stop_extra_trees(2),
                      rng=np.random.default_rng(0))
    m = len(tree.feature)
    assert m == 2 * n - 1
    depth = np.zeros(m, dtype=int)
    for node in np.flatnonzero(tree.left >= 0):
        kids = [tree.left[node], tree.right[node]]
        assert min(kids) > node
        depth[kids] = depth[node] + 1
    assert depth.max() == n - 1


# --- input ditolak -------------------------------------------------------------

def test_nan_di_X_ditolak():
    X = X_IRIS.copy()
    X[5, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _fit(0, X=X)


def test_w_berisi_nol_ditolak():
    # Dulu baris berbobot 0 lolos validasi lalu gagal di tengah pohon: threshold
    # menjamin baris di kedua sisi, bukan bobot (review ADR 0004).
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([[0.0], [0.0], [1.0], [1.0]])
    with pytest.raises(ValueError, match="positif"):
        build_tree(X, y, np.array([1.0, 1.0, 0.0, 0.0]), score=score_paper,
                   propose_splits=propose_extra_trees(1),
                   should_stop=stop_extra_trees(2), rng=np.random.default_rng(0))


def test_is_discrete_semua_false_diterima():
    tree = build_tree(X_IRIS, Y2, W1, score=score_entropy,
                      propose_splits=propose_extra_trees(2),
                      should_stop=stop_extra_trees(2), rng=np.random.default_rng(0),
                      is_discrete=np.zeros(4, bool))
    for name in Tree._fields:
        assert np.array_equal(getattr(tree, name), getattr(_fit(0), name), equal_nan=True)


def test_atribut_diskret_ditolak():
    with pytest.raises(ValueError, match="diskret"):
        build_tree(X_IRIS, Y2, W1, score=score_entropy,
                   propose_splits=propose_extra_trees(2),
                   should_stop=stop_extra_trees(2), rng=np.random.default_rng(0),
                   is_discrete=np.array([False, True, False, False]))


@pytest.mark.parametrize("is_discrete", [np.zeros(99, bool), np.zeros(3, bool),
                                         np.zeros((4, 1), bool)],
                         ids=["terlalu_panjang", "terlalu_pendek", "dua_dimensi"])
def test_is_discrete_bentuk_salah_ditolak(is_discrete):
    # is_discrete satu nilai per atribut, (p,). Bentuk lain menandakan pemanggil
    # salah memetakan kolom, jadi ditolak walau isinya semua False.
    with pytest.raises(ValueError, match="is_discrete"):
        build_tree(X_IRIS, Y2, W1, score=score_entropy,
                   propose_splits=propose_extra_trees(2),
                   should_stop=stop_extra_trees(2), rng=np.random.default_rng(0),
                   is_discrete=is_discrete)
