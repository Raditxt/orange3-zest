"""zestcore.extra_trees: ensemble M pohon (ADR 0004, 3b).

Seed pohon: SeedSequence(seed).spawn(n_trees), pohon i memakai default_rng(anak i)
(keputusan Raditya 9 Des 2026). Agregasi: pangsa pohon yang memilih tiap kelas, suara
seri di satu pohon jatuh ke indeks kelas terkecil (ADR 0004, kriteria 3b)."""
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


def test_seed_sama_memberi_pohon_sama_seed_beda_memberi_pohon_beda():
    a, b, c = _forest(7), _forest(7), _forest(8)
    assert len(a) == 5
    assert all(_same(ta, tb) for ta, tb in zip(a, b))
    assert not all(_same(ta, tc) for ta, tc in zip(a, c))


def test_predict_proba_berbentuk_n_kali_kelas_berisi_pangsa_suara():
    trees = _forest(0, n_trees=4)
    p = forest_predict_proba(trees, X_IRIS[:10], n_classes=3)
    assert p.shape == (10, 3)
    # Pangsa suara dari 4 pohon: kelipatan 1/4, jumlah per baris 1.
    np.testing.assert_array_equal(p * 4, np.round(p * 4))
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    # Kolom kelas yang tidak pernah dipilih tetap ada (n_classes > kelas terlihat).
    assert forest_predict_proba(trees, X_IRIS[:1], n_classes=5).shape == (1, 5)


def test_suara_seri_di_daun_jatuh_ke_indeks_kelas_terkecil():
    # Dua baris dengan X sama dan kelas 2 dan 1: semua atribut konstan, jadi akar
    # langsung daun berisi bobot [0, 1, 1]. Kelas 1 dan 2 seri, suara ke kelas 1.
    X = np.array([[0.5, 3.0], [0.5, 3.0]])
    y = np.array([[2.0], [1.0]])
    trees = build_forest(X, y, np.ones(2), n_trees=3, K=1, n_min=2,
                         score=score_entropy, seed=0)
    np.testing.assert_array_equal(forest_predict_proba(trees, X, n_classes=3),
                                  [[0, 1, 0], [0, 1, 0]])
