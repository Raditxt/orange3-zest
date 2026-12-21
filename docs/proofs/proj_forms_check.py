"""Proof for the choice of proj object form for ZestPCAModel (ADR 0003, Implementation notes).

Run with Orange's bundled Python:
    python docs/proofs/proj_forms_check.py

A: ZestPCA itself becomes proj (the LinearProjector pattern, Orange/projection/base.py:251-259).
B: a separate small object created anew on every fit (the PCA → sklearn object pattern,
   Orange/projection/pca.py:51-53). Form B is the one used in orangecontrib/zest/pca.py.

Two things are checked on iris (Continuize → SklImpute):
1. The same projector refitted on iris[:50]: does the model from the first fit change
   too?
2. Pickle of the output domain (what Save Data stores in .pkl) and pickle of the model.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
from Orange.data import Table
from Orange.preprocess import Continuize, SklImpute
from Orange.projection import Projector, DomainProjection

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import zestcore.pca as zp


class ZestPCAModel(DomainProjection):
    var_prefix = "PC"


# ---------- Form A: projector = proj ----------
class ZestPCA_A(Projector):
    name = "Zest PCA"
    preprocessors = [Continuize(), SklImpute()]

    def fit(self, X, Y=None):
        r = zp.pca(X, n_components=100)
        self.mean_, self.components_ = r.mean, r.components
        self.explained_variance_ = r.explained_variance
        self.explained_variance_ratio_ = r.explained_variance_ratio
        return ZestPCAModel(self, self.domain, len(r.components))

    def transform(self, X):
        return zp.transform(X, self.mean_, self.components_)


# ---------- Form B: separate small object ----------
class ZestPCAFit:
    def __init__(self, r):
        self.mean_, self.components_ = r.mean, r.components
        self.explained_variance_ = r.explained_variance
        self.explained_variance_ratio_ = r.explained_variance_ratio

    def transform(self, X):
        return zp.transform(X, self.mean_, self.components_)


class ZestPCA_B(Projector):
    name = "Zest PCA"
    preprocessors = [Continuize(), SklImpute()]

    def fit(self, X, Y=None):
        r = zp.pca(X, n_components=100)
        return ZestPCAModel(ZestPCAFit(r), self.domain, len(r.components))


def main():
    iris = Table("iris")
    for label, cls in [("A", ZestPCA_A), ("B", ZestPCA_B)]:
        print(f"===== Form {label} =====")
        projector = cls()
        model = projector(iris)
        print("type(model.proj)          :", type(model.proj).__name__)
        print("model.proj is projector   :", model.proj is projector)
        print("model attributes from proj:",
              sorted(k for k in vars(model) if k.endswith("_") or "tls" in k))
        before = model(iris).X.copy()

        # 1) Refit the SAME projector on other data (setosa only, 50 rows)
        projector(iris[:50])
        after = model(iris).X  # the FIRST model, recomputed
        print("model 1 changed after refit? max |diff| =",
              np.max(np.abs(after - before)))
        print("  model.components_ (copy made at init) == model.proj.components_ ?",
              np.array_equal(model.components_, model.proj.components_))

        # 2) Pickle the output domain (what Save Data stores in .pkl) and the model
        for what, obj in [("output domain", model(iris).domain), ("model", model)]:
            try:
                blob = pickle.dumps(obj)
                pickle.loads(blob)
                print(f"pickle {what:13s}: OK, {len(blob):6d} bytes")
            except Exception as e:
                print(f"pickle {what:13s}: FAILED -> {type(e).__name__}: {e}")
        print()


if __name__ == "__main__":
    main()
