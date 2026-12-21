"""Orange adapter for zestcore.extra_trees: a classification Learner/Model pair
(ADR 0004 options 4c and 5a, without Fitter). All classes are at module level so the
model can be pickled.

The default preprocessors are the same as Orange's SklLearner (HasClass, Continuize,
RemoveNaNColumns, SklImpute), so zestcore receives numeric X without NaN.
Preprocessors from the widget replace the defaults (Orange/base.py, Learner), so fit()
checks the data again after preprocessing and rejects it with typed exceptions."""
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
    """Discrete attributes remain after preprocessing; the pilot accepts only
    continuous attributes (ADR 0004 option 4c)."""


class MissingValuesError(ValueError):
    """X contains NaN; the pilot does not handle missing values yet (ADR 0004 option
    4c)."""


class MissingClassError(ValueError):
    """Some rows have no class after preprocessing (HasClass was not used)."""


class InvalidWeightsError(ValueError):
    """Row weights are negative, NaN, infinite, or all zero."""


class ZestExtraTreesModel(Model):
    """The forest from one fit. predict() returns the share of tree votes per class;
    Orange's Model.__call__ takes its argmax as the predicted value."""

    def __init__(self, domain, trees):
        super().__init__(domain)
        self.trees = trees

    def predict(self, X):
        if issparse(X):
            raise SparseDataError("X is sparse; zestcore needs dense X")
        X = np.asarray(X, dtype=float)
        if np.isnan(X).any():
            raise MissingValuesError("X contains NaN")
        n_classes = len(self.domain.class_var.values)
        return forest_predict_proba(self.trees, X, n_classes)


class ZestExtraTreesLearner(Learner):
    """Extra Trees (Geurts, Ernst, Wehenkel 2006) with trees from zestcore.

    Defaults from the paper: n_trees = 100, K = √p rounded to the nearest integer
    (§2.2.2.5; p is counted after preprocessing), n_min = 2, paper score 2I/(Hs+Hc).
    score="entropy" gives information gain like sklearn's criterion="entropy".
    random_state is the build_forest seed; the default is 0 so results are
    reproducible."""
    name = "Zest Extra Trees"
    __returns__ = ZestExtraTreesModel  # type of the Model output in OWBaseLearner
    supports_weights = True
    preprocessors = [HasClass(), Continuize(), RemoveNaNColumns(), SklImpute()]

    def __init__(self, n_trees=100, K=None, n_min=2, score="paper", random_state=0,
                 preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        if n_trees < 1:
            raise ValueError("n_trees must be >= 1")
        if K is not None and K < 1:
            raise ValueError("K must be >= 1 or None")
        if n_min < 2:
            raise ValueError("n_min must be >= 2")
        if score not in SCORES:
            raise ValueError(f"score must be one of {sorted(SCORES)}")
        self.n_trees = n_trees
        self.K = K
        self.n_min = n_min
        self.score = score
        self.random_state = random_state

    def incompatibility_reason(self, domain):
        if domain.class_var is None or not domain.class_var.is_discrete:
            return "Zest Extra Trees only supports a discrete class"
        return None

    def preprocess(self, data, progress_callback=None):
        """Like Learner.preprocess, with a check for 0 columns after each step:
        SklImpute rejects 0 columns with an sklearn ValueError (the ZestPCA pattern)."""
        if progress_callback is None:
            progress_callback = dummy_callback
        pps = list(self.active_preprocessors)
        for i, pp in enumerate(pps):
            progress_callback(i / len(pps))
            if not data.domain.attributes:
                raise NoUsableAttributesError("0 columns after preprocessing")
            data = pp(data)
        progress_callback(1)
        return data

    def fit_storage(self, data):
        domain = data.domain
        if not domain.attributes:
            raise NoUsableAttributesError("0 columns after preprocessing")
        if any(var.is_discrete for var in domain.attributes):
            raise DiscreteAttributesError("discrete attributes are not supported yet")
        if issparse(data.X):
            raise SparseDataError("X is still sparse after preprocessing")
        X, Y = data.X, data.Y
        if np.isnan(X).any():
            raise MissingValuesError("X contains NaN after preprocessing")
        if np.isnan(Y).any():
            raise MissingClassError("some rows have no class")
        W = data.W if data.has_weights() else np.ones(len(data))
        if not np.all(np.isfinite(W)) or np.any(W < 0):
            raise InvalidWeightsError("weights must be >= 0 and finite")
        # zestcore rejects w = 0 (ADR 0004, review fixes): rows with zero weight are dropped.
        keep = W > 0
        if not keep.any():
            raise InvalidWeightsError("all weights are zero")
        X, Y, W = X[keep], Y[keep], W[keep]

        p = X.shape[1]
        K = self.K if self.K is not None else max(1, round(np.sqrt(p)))
        trees = build_forest(X, Y.reshape(-1, 1), W, n_trees=self.n_trees, K=K,
                             n_min=self.n_min, score=SCORES[self.score],
                             seed=self.random_state)
        return ZestExtraTreesModel(domain, trees)
