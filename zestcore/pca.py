"""Pure NumPy PCA: steps 4-7 of docs/orange-pca-internals.md (the covariance_eigh path
of sklearn 1.5.2, ADR 0001). The caller must preprocess X first (ADR 0002)."""
import warnings
from typing import NamedTuple

import numpy as np


class ShapeWarning(UserWarning):
    """X outside p <= 1000 and n >= 10p: Orange uses another path (ADR 0001).
    A separate category so the widget can catch it without matching text."""


class PCAResult(NamedTuple):
    mean: np.ndarray                      # (p,)
    components: np.ndarray                # (k, p), row = component
    explained_variance: np.ndarray        # (k,)
    explained_variance_ratio: np.ndarray  # (k,)
    scores: np.ndarray                    # (n, k)


def pca(X, n_components=None):
    """PCA of X (n x p, numeric, no NaN) as sklearn PCA(svd_solver='auto') computes it
    in Orange 3.40.0 for shapes with p <= 1000 and n >= 10p.

    k = min(n, p), or min(n_components, n, p) when given. Orange's widget uses
    n_components=100 (owpca.py:27), so to match the widget for p > 100 the caller
    must pass n_components=100.

    The covariance is computed exactly as in sklearn (_pca.py:611-617): C = X.T @ X,
    then C -= (n * column_mean) * row_mean, then C /= n - 1. This is mathematically
    equal to Xc.T @ Xc / (n - 1) (Xc = X - mean), but the floating-point results
    differ. The multiplication order (n·a)·b is followed too: n * outer(mean, mean) =
    n·(a·b) changes the last digit of C. The sklearn form is used so that C equals
    Orange's matrix exactly, as the target is identical results.

    Scores come from transform() below: X @ components.T - mean @ components.T, also
    the sklearn form (decomposition/_base.py:149, 156), which Orange calls through
    transform (Orange/projection/base.py:115-116).

    Sign: each row of components is flipped so that its largest |element| is positive
    (the first index on a tie), as in svd_flip(u_based_decision=False).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n < 2:
        raise ValueError(f"PCA needs at least 2 rows, got n = {n}")
    k = min(n, p) if n_components is None else min(n_components, n, p)
    if not (p <= 1000 and n >= 10 * p):
        warnings.warn(
            f"X {n}x{p} does not meet p <= 1000 and n >= 10p: Orange uses the 'full' "
            "or 'randomized' path for this shape, so zestcore results are only "
            "approximate and not guaranteed identical (ADR 0001).",
            ShapeWarning, stacklevel=2)

    mean = X.mean(axis=0)
    C = X.T @ X
    C -= n * mean.reshape(-1, 1) * mean.reshape(1, -1)   # (n·a)·b, order of _pca.py:613-616
    C /= n - 1
    eigenvals, eigenvecs = np.linalg.eigh(C)
    eigenvals = eigenvals[::-1].copy()       # descending
    components = eigenvecs[:, ::-1].T.copy()
    eigenvals[eigenvals < 0.0] = 0.0         # numerical error, C is positive semidefinite (_pca.py:637)

    # row-based svd_flip (_pca.py:647, extmath.py:898-905)
    max_abs = np.argmax(np.abs(components), axis=1)
    components *= np.sign(components[np.arange(p), max_abs])[:, None]

    ratio = eigenvals / eigenvals.sum()      # divided by all eigenvalues, before slicing
    components = components[:k]
    scores = transform(X, mean, components)
    return PCAResult(mean, components, eigenvals[:k], ratio[:k], scores)


def transform(X, mean, components):
    """Project X (n x p, preprocessed with the training statistics) onto the components
    from pca(): X @ components.T - mean @ components.T, the sklearn form
    (decomposition/_base.py:149, 156). Used for new data (ADR 0003)."""
    X = np.asarray(X, dtype=float)
    scores = X @ components.T
    scores -= mean @ components.T
    return scores
