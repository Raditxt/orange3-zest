"""Adaptor Orange ZestExtraTreesLearner/ZestExtraTreesModel (ADR 0004, opsi 4c dan 5a).

Adaptor tidak menambah algoritma: hasilnya harus persis sama dengan memanggil
zestcore.extra_trees.build_forest dan forest_predict_proba langsung pada X, Y, W
sesudah preprocessing. Kondisi yang ditolak memberi exception bertipe (subkelas
ValueError), supaya widget tidak perlu membaca teks error.

Default mengikuti Geurts 2006 (§2.2.2.5 dan Table 6): M = 100 pohon, K = √p
dibulatkan ke bilangan bulat terdekat, n_min = 2, skor paper 2I/(Hs+Hc)."""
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
# Prediksi dibandingkan pada baris yang tidak ikut dilatih: pada baris latih setiap
# pohon dengan daun murni memilih kelas baris itu sendiri, jadi hasilnya sama untuk
# seed, K, atau skor apa pun dan test tidak bisa membedakannya.
TRAIN, TEST = IRIS[::2], IRIS[1::2]


def _core_proba(X, Y, W, X_new, *, n_trees, K, n_min=2, score=score_paper, seed=0):
    trees = build_forest(X, Y.reshape(-1, 1), W, n_trees=n_trees, K=K, n_min=n_min,
                         score=score, seed=seed)
    return forest_predict_proba(trees, X_new, n_classes=int(Y.max()) + 1)


def _with(table, *, X=None, Y=None, W=None):
    """Salinan table dengan X, Y, atau W diganti."""
    return Table.from_numpy(table.domain, table.X if X is None else X,
                            table.Y if Y is None else Y, W=W)


# --- Hasil lewat Learner sama dengan zestcore langsung -----------------------------

@pytest.mark.parametrize("score_name, score", [("paper", score_paper),
                                               ("entropy", score_entropy)])
def test_fit_predict_pada_table_sama_dengan_zestcore(score_name, score):
    learner = ZestExtraTreesLearner(n_trees=10, K=2, score=score_name, random_state=3)
    model = learner(TRAIN)
    assert isinstance(model, ZestExtraTreesModel)
    values, probs = model(TEST, model.ValueProbs)
    expected = _core_proba(TRAIN.X, TRAIN.Y, np.ones(len(TRAIN)), TEST.X,
                           n_trees=10, K=2, score=score, seed=3)
    np.testing.assert_array_equal(probs, expected)
    np.testing.assert_array_equal(values, np.argmax(expected, axis=1))


def test_iris_data_latih_terprediksi_benar_semua():
    # n_min = 2 membuat daun murni; iris tidak punya baris X sama dengan kelas beda,
    # jadi setiap pohon memilih kelas baris latihnya sendiri.
    model = ZestExtraTreesLearner(n_trees=10)(IRIS)
    np.testing.assert_array_equal(model(IRIS), IRIS.Y)


def test_default_mengikuti_paper():
    learner = ZestExtraTreesLearner()
    assert (learner.n_trees, learner.K, learner.n_min, learner.score,
            learner.random_state) == (100, None, 2, "paper", 0)
    assert learner.name == "Zest Extra Trees"


@pytest.mark.parametrize("name, K", [("iris", 2), ("wine", 4)])
def test_K_default_akar_p_dibulatkan_ke_terdekat(name, K):
    # wine: √13 = 3.61 -> 4 (sklearn "sqrt" memakai floor, jadi 3).
    table = load_table(name)
    train, test = table[::2], table[1::2]
    model = ZestExtraTreesLearner(n_trees=5)(train)
    expected = _core_proba(train.X, train.Y, np.ones(len(train)), test.X,
                           n_trees=5, K=K)
    np.testing.assert_array_equal(model(test, model.Probs), expected)


def test_random_state_sama_hasil_sama_beda_hasil_beda():
    def probs(seed):
        model = ZestExtraTreesLearner(n_trees=5, random_state=seed)(TRAIN)
        return model(TEST, model.Probs)

    np.testing.assert_array_equal(probs(1), probs(1))
    assert not np.array_equal(probs(1), probs(2))


# --- Preprocessing default dan data baru -------------------------------------------

def test_heart_disease_diskret_dan_nan_lewat_preprocessor_default():
    table = load_table("heart_disease")
    assert np.isnan(table.X).any()
    model = ZestExtraTreesLearner(n_trees=5)(table[:200])
    # Data baru (termasuk NaN) melewati Continuize + Impute hasil fit lewat domain model.
    probs = model(table[200:], model.Probs)
    assert probs.shape == (103, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert all(not var.is_discrete for var in model.domain.attributes)


def test_baris_tanpa_kelas_dibuang_preprocessor_default():
    Y = TRAIN.Y.copy()
    Y[:5] = np.nan
    model = ZestExtraTreesLearner(n_trees=5)(_with(TRAIN, Y=Y))
    expected = _core_proba(TRAIN.X[5:], TRAIN.Y[5:], np.ones(len(TRAIN) - 5), TEST.X,
                           n_trees=5, K=2)
    np.testing.assert_array_equal(model(TEST, model.Probs), expected)


def test_kelas_yang_tidak_ada_di_data_latih_tetap_punya_kolom():
    model = ZestExtraTreesLearner(n_trees=5)(IRIS[:100])  # hanya setosa, versicolor
    probs = model(IRIS, model.Probs)
    assert probs.shape == (150, 3)
    np.testing.assert_array_equal(probs[:, 2], 0)


def test_cross_validation_orange_berjalan():
    learner = ZestExtraTreesLearner(n_trees=10)
    results = CrossValidation(k=5, random_state=0)(IRIS, [learner])
    assert CA(results)[0] > 0.9


def test_pickle_model():
    model = ZestExtraTreesLearner(n_trees=5)(IRIS)
    loaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(loaded(IRIS, loaded.Probs), model(IRIS, model.Probs))


# --- Bobot baris --------------------------------------------------------------------

def test_bobot_table_diteruskan_ke_zestcore():
    W = np.random.default_rng(0).uniform(0.5, 2.0, len(TRAIN))
    model = ZestExtraTreesLearner(n_trees=5)(_with(TRAIN, W=W))
    expected = _core_proba(TRAIN.X, TRAIN.Y, W, TEST.X, n_trees=5, K=2)
    np.testing.assert_array_equal(model(TEST, model.Probs), expected)


def test_baris_berbobot_nol_dibuang_dulu():
    # zestcore menolak w = 0 (ADR 0004, review fixes); adaptor membuang barisnya.
    W = np.ones(len(TRAIN))
    W[::4] = 0
    model = ZestExtraTreesLearner(n_trees=5)(_with(TRAIN, W=W))
    keep = W > 0
    expected = _core_proba(TRAIN.X[keep], TRAIN.Y[keep], W[keep], TEST.X,
                           n_trees=5, K=2)
    np.testing.assert_array_equal(model(TEST, model.Probs), expected)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_bobot_negatif_atau_tidak_hingga_ditolak(bad):
    W = np.ones(len(IRIS))
    W[7] = bad
    with pytest.raises(InvalidWeightsError):
        ZestExtraTreesLearner(n_trees=2)(_with(IRIS, W=W))


def test_semua_bobot_nol_ditolak():
    with pytest.raises(InvalidWeightsError):
        ZestExtraTreesLearner(n_trees=2)(_with(IRIS, W=np.zeros(len(IRIS))))


# --- Kondisi ditolak = exception bertipe --------------------------------------------

def test_semua_exception_adalah_value_error():
    for exc in (DiscreteAttributesError, InvalidWeightsError, MissingClassError,
                MissingValuesError, NoUsableAttributesError, SparseDataError):
        assert issubclass(exc, ValueError)


def test_atribut_diskret_ditolak_bila_preprocessor_diganti():
    # Preprocessor dari widget menggantikan default (Orange/base.py), jadi atribut
    # diskret bisa sampai ke adaptor.
    with pytest.raises(DiscreteAttributesError):
        ZestExtraTreesLearner(n_trees=2, preprocessors=[])(load_table("heart_disease"))


def test_nan_di_X_ditolak_bila_preprocessor_diganti():
    X = IRIS.X.copy()
    X[3, 1] = np.nan
    with pytest.raises(MissingValuesError):
        ZestExtraTreesLearner(n_trees=2, preprocessors=[])(_with(IRIS, X=X))


def test_kelas_nan_ditolak_bila_preprocessor_diganti():
    Y = IRIS.Y.copy()
    Y[0] = np.nan
    with pytest.raises(MissingClassError):
        ZestExtraTreesLearner(n_trees=2, preprocessors=[])(_with(IRIS, Y=Y))


def test_tanpa_atribut_ditolak():
    table = Table.from_numpy(Domain([], IRIS.domain.class_var),
                             np.empty((len(IRIS), 0)), IRIS.Y)
    with pytest.raises(NoUsableAttributesError):
        ZestExtraTreesLearner(n_trees=2)(table)


def test_data_sparse_ditolak():
    with pytest.raises(SparseDataError):
        ZestExtraTreesLearner(n_trees=2)(sparse_flagged(IRIS))


def test_kelas_kontinu_ditolak_lewat_incompatibility_reason():
    # Pilot hanya klasifikasi (ADR 0004 opsi 5a). Widget learner Orange memeriksa
    # incompatibility_reason sebelum fit; Learner.__call__ melempar ValueError.
    learner = ZestExtraTreesLearner(n_trees=2)
    housing = Table("housing")
    assert learner.incompatibility_reason(housing.domain) is not None
    assert learner.incompatibility_reason(IRIS.domain) is None
    with pytest.raises(ValueError):
        learner(housing)


def test_predict_numpy_dengan_nan_ditolak():
    # Lewat Table, NaN diisi oleh Impute di domain model. Array mentah tidak lewat
    # domain, jadi NaN ditolak, tidak diam-diam masuk cabang kanan.
    model = ZestExtraTreesLearner(n_trees=2)(IRIS)
    X = IRIS.X[:3].copy()
    X[1, 0] = np.nan
    with pytest.raises(MissingValuesError):
        model(X)


@pytest.mark.parametrize("kwargs", [{"n_trees": 0}, {"K": 0}, {"n_min": 1},
                                    {"score": "gini"}])
def test_parameter_tidak_valid_ditolak_saat_dibuat(kwargs):
    with pytest.raises(ValueError):
        ZestExtraTreesLearner(**kwargs)
