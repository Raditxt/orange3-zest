"""Orange adapter for zestcore.pca: a Projector/DomainProjection pair like Orange's
PCA/PCAModel (Orange/projection/pca.py). Design: docs/adr/0003 (option 1c,
Implementation notes). All classes are at module level so the output domain can be
pickled."""
from Orange.data.util import get_unique_names
from Orange.preprocess import Continuize, SklImpute
from Orange.projection import DomainProjection, Projector
from Orange.util import dummy_callback
from scipy.sparse import issparse

from zestcore.pca import ShapeWarning, pca, transform

# ShapeWarning is re-exported: the widget does not import zestcore directly (ADR 0003)
__all__ = ["NoUsableAttributesError", "ShapeWarning", "SparseDataError", "ZestPCA",
           "ZestPCAFit", "ZestPCAModel"]


class NoUsableAttributesError(ValueError):
    """No columns are left after preprocessing. A separate class so the widget does
    not have to match sklearn/NumPy error text (the ShapeWarning pattern)."""


class SparseDataError(ValueError):
    """X is still sparse after preprocessing; zestcore needs dense X."""


class ZestPCAFit:
    """The result of one fit, created anew on every ZestPCA.fit() and not changed
    afterwards. It plays the role of the sklearn PCA object inside PCAModel
    (model.proj)."""

    def __init__(self, result):
        self.mean_ = result.mean
        self.components_ = result.components
        self.explained_variance_ = result.explained_variance
        self.explained_variance_ratio_ = result.explained_variance_ratio

    def transform(self, X):
        return transform(X, self.mean_, self.components_)


class ZestPCAModel(DomainProjection):
    var_prefix = "PC"

    def _get_var_names(self, n):
        # PC1, PC2, ... as in PCAModel (Orange/projection/pca.py:76-78)
        names = [f"{self.var_prefix}{i}" for i in range(1, n + 1)]
        return get_unique_names(self.orig_domain, names)


class ZestPCA(Projector):
    """zestcore PCA through Orange preprocessors (ADR 0002). The default preprocessors
    are the same as Orange's PCA; the widget adds Normalize(center=False) when checked
    (owpca.py:281-282). The widget passes n_components=100 (owpca.py:27)."""
    name = "Zest PCA"
    preprocessors = [Continuize(), SklImpute()]

    def __init__(self, n_components=None, preprocessors=None):
        super().__init__(preprocessors=preprocessors)
        self.n_components = n_components

    def preprocess(self, data, progress_callback=None):
        """Like Projector.preprocess, with a check for 0 columns after each step:
        Continuize drops discrete attributes with < 2 values, SklImpute drops NaN
        columns and rejects 0 columns with an sklearn ValueError."""
        if progress_callback is None:
            progress_callback = dummy_callback
        for i, pp in enumerate(self.preprocessors):
            progress_callback(i / len(self.preprocessors))
            data = pp(data)
            if not data.domain.attributes:
                raise NoUsableAttributesError("0 columns after preprocessing")
        progress_callback(1)
        return data

    def fit(self, X, Y=None):
        if issparse(X):
            raise SparseDataError("X is still sparse after preprocessing")
        fitted = ZestPCAFit(pca(X, n_components=self.n_components))
        return ZestPCAModel(fitted, self.domain, len(fitted.components_))
