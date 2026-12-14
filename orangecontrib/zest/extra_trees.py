"""Adaptor Orange untuk zestcore.extra_trees: pasangan Learner/Model klasifikasi
(ADR 0004 opsi 4c dan 5a, tanpa Fitter). Semua kelas di level modul supaya model bisa
di-pickle.

Preprocessor default sama dengan SklLearner Orange (HasClass, Continuize,
RemoveNaNColumns, SklImpute), jadi zestcore menerima X numerik tanpa NaN. Preprocessor
dari widget menggantikan default (Orange/base.py, Learner), jadi fit() memeriksa ulang
data sesudah preprocessing dan menolak dengan exception bertipe."""
import numpy as np
from Orange.base import Learner, Model
from Orange.data.filter import HasClass
from Orange.preprocess import Continuize, RemoveNaNColumns, SklImpute
from Orange.util import dummy_callback
from scipy.sparse import issparse

from orangecontrib.zest.pca import NoUsableAttributesError, SparseDataError
from zestcore.extra_trees import (build_forest, forest_predict_proba, score_entropy,
                                  score_paper)

__all__ = ["DiscreteAttributesError", "InvalidWeightsError", "MissingClassError",
           "MissingValuesError", "NoUsableAttributesError", "SparseDataError",
           "ZestExtraTreesLearner", "ZestExtraTreesModel"]

SCORES = {"paper": score_paper, "entropy": score_entropy}


class DiscreteAttributesError(ValueError):
    """Masih ada atribut diskret sesudah preprocessing; pilot hanya menerima atribut
    kontinu (ADR 0004 opsi 4c)."""


class MissingValuesError(ValueError):
    """X berisi NaN; pilot belum menangani nilai hilang (ADR 0004 opsi 4c)."""


class MissingClassError(ValueError):
    """Ada baris tanpa kelas sesudah preprocessing (HasClass tidak dipakai)."""


class InvalidWeightsError(ValueError):
    """Bobot baris negatif, NaN, tak hingga, atau semuanya nol."""


class ZestExtraTreesModel(Model):
    """Hutan hasil satu fit. predict() mengembalikan pangsa suara pohon per kelas;
    Model.__call__ Orange mengambil argmax-nya sebagai nilai prediksi."""

    def __init__(self, domain, trees):
        super().__init__(domain)
        self.trees = trees

    def predict(self, X):
        if issparse(X):
            raise SparseDataError("X sparse; zestcore butuh X dense")
        X = np.asarray(X, dtype=float)
        if np.isnan(X).any():
            raise MissingValuesError("X berisi NaN")
        n_classes = len(self.domain.class_var.values)
        return forest_predict_proba(self.trees, X, n_classes)


class ZestExtraTreesLearner(Learner):
    """Extra Trees (Geurts, Ernst, Wehenkel 2006) dengan pohon dari zestcore.

    Default dari paper: n_trees = 100, K = √p dibulatkan ke bilangan bulat terdekat
    (§2.2.2.5; p dihitung sesudah preprocessing), n_min = 2, skor paper 2I/(Hs+Hc).
    score="entropy" memberi information gain seperti criterion="entropy" sklearn.
    random_state adalah seed build_forest; default 0 supaya hasil bisa diulang."""
    name = "Zest Extra Trees"
    __returns__ = ZestExtraTreesModel  # tipe output Model di OWBaseLearner
    supports_weights = True
    preprocessors = [HasClass(), Continuize(), RemoveNaNColumns(), SklImpute()]

    def __init__(self, n_trees=100, K=None, n_min=2, score="paper", random_state=0,
                 preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        if n_trees < 1:
            raise ValueError("n_trees harus >= 1")
        if K is not None and K < 1:
            raise ValueError("K harus >= 1 atau None")
        if n_min < 2:
            raise ValueError("n_min harus >= 2")
        if score not in SCORES:
            raise ValueError(f"score harus salah satu dari {sorted(SCORES)}")
        self.n_trees = n_trees
        self.K = K
        self.n_min = n_min
        self.score = score
        self.random_state = random_state

    def incompatibility_reason(self, domain):
        if domain.class_var is None or not domain.class_var.is_discrete:
            return "Zest Extra Trees hanya untuk kelas diskret"
        return None

    def preprocess(self, data, progress_callback=None):
        """Seperti Learner.preprocess, tetapi 0 kolom dicek sesudah tiap langkah:
        SklImpute menolak 0 kolom dengan ValueError sklearn (pola ZestPCA)."""
        if progress_callback is None:
            progress_callback = dummy_callback
        pps = list(self.active_preprocessors)
        for i, pp in enumerate(pps):
            progress_callback(i / len(pps))
            if not data.domain.attributes:
                raise NoUsableAttributesError("0 kolom sesudah preprocessing")
            data = pp(data)
        progress_callback(1)
        return data

    def fit_storage(self, data):
        domain = data.domain
        if not domain.attributes:
            raise NoUsableAttributesError("0 kolom sesudah preprocessing")
        if any(var.is_discrete for var in domain.attributes):
            raise DiscreteAttributesError("atribut diskret belum didukung")
        if issparse(data.X):
            raise SparseDataError("X masih sparse sesudah preprocessing")
        X, Y = data.X, data.Y
        if np.isnan(X).any():
            raise MissingValuesError("X berisi NaN sesudah preprocessing")
        if np.isnan(Y).any():
            raise MissingClassError("ada baris tanpa kelas")
        W = data.W if data.has_weights() else np.ones(len(data))
        if not np.all(np.isfinite(W)) or np.any(W < 0):
            raise InvalidWeightsError("bobot harus >= 0 dan hingga")
        # zestcore menolak w = 0 (ADR 0004, review fixes): baris berbobot nol dibuang.
        keep = W > 0
        if not keep.any():
            raise InvalidWeightsError("semua bobot nol")
        X, Y, W = X[keep], Y[keep], W[keep]

        p = X.shape[1]
        K = self.K if self.K is not None else max(1, round(np.sqrt(p)))
        trees = build_forest(X, Y.reshape(-1, 1), W, n_trees=self.n_trees, K=K,
                             n_min=self.n_min, score=SCORES[self.score],
                             seed=self.random_state)
        return ZestExtraTreesModel(domain, trees)
