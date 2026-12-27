"""Proof of 7 claims about how Orange 3.40.0 runs PCA.

Run with Orange's bundled Python:
    python docs/proofs/pca_internals_check.py

Each claim has one check_claimN() function. The resulting specification is in
docs/orange-pca-internals.md.
"""
import Orange
from Orange.data import Table
from Orange.preprocess import Continuize, SklImpute, Normalize
from Orange.projection import PCA
from Orange.widgets.unsupervised.owpca import OWPCA


def check_claim1():
    print("=== Claim 1: PCA default preprocessors and what the widget adds ===")
    print("Orange version:", Orange.version.version)

    # (a) Default preprocessors at the PCA class level (inherited from SklProjector)
    print("PCA.preprocessors      :", [type(p).__name__ for p in PCA.preprocessors])

    # (b) The projector the widget builds, without opening the GUI.
    #     _create_projector() only reads self.normalize and self.ncomponents,
    #     so a mock object with those two attributes is enough.
    class FakeWidget:
        normalize = True     # widget default: Setting(True)
        ncomponents = 2

    proj = OWPCA._create_projector(FakeWidget())
    print("widget, normalize=True :", [type(p).__name__ for p in proj.preprocessors])
    norm = proj.preprocessors[-1]
    print("  last Normalize       : center =", norm.center,
          "| norm_type =", norm.norm_type)

    FakeWidget.normalize = False
    proj = OWPCA._create_projector(FakeWidget())
    print("widget, normalize=False:", [type(p).__name__ for p in proj.preprocessors])


def check_claim2():
    import numpy as np
    from Orange.data import Domain, ContinuousVariable, DiscreteVariable

    print("=== Claim 2: Continuize default = Indicators, zero_based ===")
    c = Continuize()
    print("default: multinomial_treatment =", c.multinomial_treatment,
          "| zero_based =", c.zero_based)

    # Mini table: 1 continuous, 1 binary, 1 discrete with 3 values, 1 discrete with 1 value.
    # Discrete values are stored as indices (0, 1, 2); NaN = missing.
    domain = Domain([
        ContinuousVariable("age"),
        DiscreteVariable("sex", values=("M", "F")),              # binary
        DiscreteVariable("color", values=("red", "green", "blue")),
        DiscreteVariable("constant", values=("x",)),             # 1 value
    ])
    X = np.array([
        [20, 0, 0,      0],
        [30, 1, 1,      0],
        [40, 1, 2,      0],
        [50, 0, np.nan, 0],   # color missing
    ], dtype=float)
    data = Table.from_numpy(domain, X)

    out = c(data)
    print("columns before:", [v.name for v in data.domain.attributes])
    print("columns after :", [v.name for v in out.domain.attributes])
    print(out.X)


def check_claim3():
    import numpy as np

    print("=== Claim 3: Normalize uses ddof=0, PCA covariance uses ddof=1 ===")
    iris = Table("iris")
    X = iris.X                                    # 150 x 4, no NaN

    # (a) Normalize(center=False): X is only divided by the SD
    Xn = Normalize(center=False)(iris).X
    ref0 = X / X.std(axis=0, ddof=0)              # population SD (divide by n)
    ref1 = X / X.std(axis=0, ddof=1)              # sample SD (divide by n-1)
    print("Normalize vs X/std(ddof=0): allclose =", np.allclose(Xn, ref0),
          "| max|diff| =", np.abs(Xn - ref0).max())
    print("Normalize vs X/std(ddof=1): allclose =", np.allclose(Xn, ref1),
          "| max|diff| =", np.abs(Xn - ref1).max())

    # (b) Orange PCA (without Normalize) on iris: explained_variance_
    #     compared with the covariance eigenvalues for ddof=1 and ddof=0
    model = PCA(n_components=4, random_state=0)(iris)
    ev = model.proj.explained_variance_
    eig1 = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False, ddof=1)))[::-1]
    eig0 = np.sort(np.linalg.eigvalsh(np.cov(X, rowvar=False, ddof=0)))[::-1]
    print("explained_variance_      :", ev)
    print("vs eig cov ddof=1: allclose =", np.allclose(ev, eig1),
          "| max|diff| =", np.abs(ev - eig1).max())
    print("vs eig cov ddof=0: allclose =", np.allclose(ev, eig0),
          "| max|diff| =", np.abs(ev - eig0).max())

    # (c) Effect of a wrong ddof in Normalize: a uniform scale of sqrt((n-1)/n)
    #     -> components_ and ratio equal, explained_variance_ and scores differ.
    from sklearn.decomposition import PCA as SkPCA
    a = SkPCA().fit(ref0)
    b = SkPCA().fit(ref1)
    print("[wrong ddof] components_ equal   :", np.allclose(a.components_, b.components_))
    print("[wrong ddof] ratio equal         :", np.allclose(a.explained_variance_ratio_,
                                                           b.explained_variance_ratio_))
    print("[wrong ddof] explained_var equal :", np.allclose(a.explained_variance_,
                                                           b.explained_variance_),
          "| ratio b/a =", (b.explained_variance_ / a.explained_variance_)[0],
          "| (n-1)/n =", (len(X) - 1) / len(X))
    print("[wrong ddof] PC scores equal     :", np.allclose(a.transform(ref0),
                                                           b.transform(ref1)),
          "| max|diff| =", np.abs(a.transform(ref0) - b.transform(ref1)).max())


def _widget_projector():
    """A projector exactly like the PCA widget's with default settings."""
    class FakeWidget:
        normalize = True
        ncomponents = 2
    return OWPCA._create_projector(FakeWidget())


def check_claim4():
    import numpy as np

    print("=== Claim 4: the solver chosen by svd_solver='auto' ===")
    import sklearn
    print("scikit-learn version:", sklearn.__version__)
    for name in ["iris", "heart_disease"]:
        data = Table(name)
        model = _widget_projector()(data)       # widget path, Normalize ON
        skl = model.proj                        # the fitted sklearn PCA object
        n, p = skl.n_samples_, skl.n_features_in_
        print(f"{name:14s} X after preprocessing = {n} x {p} | "
              f"n >= 10p? {n >= 10 * p} (10p = {10 * p}) | "
              f"n_components = {skl.n_components_} | "
              f"_fit_svd_solver = {skl._fit_svd_solver}")
    print("bank marketing: not in the repo, checked separately")

    # Note from Claim 2: each discrete variable contributes 1 direction with ~0 variance
    model = _widget_projector()(Table("heart_disease"))
    ev = model.proj.explained_variance_
    np.set_printoptions(precision=4, linewidth=100)
    print("heart_disease explained_variance_:")
    print(ev)
    print("number of components < 1e-10:", int((ev < 1e-10).sum()),
          "| smallest value =", ev.min())


def check_claim5():
    import numpy as np

    print("=== Claim 5: component sign through svd_flip(u_based_decision=False) ===")
    np.set_printoptions(precision=4, linewidth=100)

    # (a) Each row of components_: the element with the largest |value| must be
    #     positive. |largest| - |second largest| is printed to see whether any row is
    #     nearly tied (argmax picks the first index on a tie).
    for name in ["iris", "heart_disease"]:
        C = _widget_projector()(Table(name)).proj.components_
        idx = np.abs(C).argmax(axis=1)
        signs = C[np.arange(len(C)), idx]
        sorted_abs = np.sort(np.abs(C), axis=1)
        margins = sorted_abs[:, -1] - sorted_abs[:, -2]
        print(f"{name:14s} rows = {len(C)} | rows with |largest| element > 0: "
              f"{int((signs > 0).sum())} | minimum gap |largest|-|second| = "
              f"{margins.min():.3e} (row {margins.argmin() + 1})")

    # (b) heart_disease: gaps between consecutive eigenvalues. Repeated eigenvalues
    #     mean their eigenvectors are not unique (free to rotate within that space).
    ev = _widget_projector()(Table("heart_disease")).proj.explained_variance_
    gap = ev[:-1] - ev[1:]
    print("heart_disease eigenvalue gap k - (k+1), k = 1..18:")
    print(gap[:18])
    print("smallest gap for k = 1..18 =", f"{gap[:18].min():.3e}",
          "| eigenvalue 18 =", f"{ev[17]:.3e}", "| 19 =", f"{ev[18]:.3e}")

    # (c) Compare covariance_eigh (chosen by 'auto') with 'full' (LAPACK SVD).
    #     Preprocessing and other settings exactly as in the widget.
    data = Table("heart_disease")
    pre = PCA.preprocessors + [Normalize(center=False)]
    eigh = PCA(n_components=100, random_state=0, preprocessors=pre)(data).proj
    full = PCA(n_components=100, random_state=0, svd_solver="full",
               preprocessors=pre)(data).proj
    print("solver:", eigh._fit_svd_solver, "vs", full._fit_svd_solver)
    a, b = eigh.components_, full.components_
    print("components_ 1-18 : allclose =", np.allclose(a[:18], b[:18]),
          "| max|diff| =", f"{np.abs(a[:18] - b[:18]).max():.3e}")
    print("components_ 19-25: allclose =", np.allclose(a[18:], b[18:]),
          "| max|diff| =", f"{np.abs(a[18:] - b[18:]).max():.3e}")
    print("explained_variance_ 1-18: allclose =",
          np.allclose(eigh.explained_variance_[:18], full.explained_variance_[:18]),
          "| max|diff| =",
          f"{np.abs(eigh.explained_variance_[:18] - full.explained_variance_[:18]).max():.3e}")

    # (d) Nearly tied rows: the two largest |elements| are equal. Column names are
    #     taken from the data after the widget's preprocessing.
    proj = _widget_projector()
    pre = data
    for pp in proj.preprocessors:
        pre = pp(pre)
    column_names = [v.name for v in pre.domain.attributes]
    C0 = proj(data).proj.components_
    sorted_abs = np.sort(np.abs(C0), axis=1)
    margins = sorted_abs[:, -1] - sorted_abs[:, -2]
    for k in np.where(margins < 1e-10)[0]:
        i, j = np.argsort(-np.abs(C0[k]))[:2]
        print(f"tied row {k + 1:2d} (gap {margins[k]:.1e}): "
              f"{column_names[i]} = {C0[k, i]:+.15f}, {column_names[j]} = {C0[k, j]:+.15f}")

    # (e) Same data, row order shuffled (20 times): which of components 1-18 flip
    #     sign compared with the original order?
    rng = np.random.default_rng(0)
    flips = np.zeros(18, dtype=int)
    for _ in range(20):
        C = _widget_projector()(data[rng.permutation(len(data))]).proj.components_
        flips += np.array([C[k] @ C0[k] < 0 for k in range(18)])
    print("rows shuffled 20x, components 1-18 whose sign flipped at least once:",
          {k + 1: int(flips[k]) for k in range(18) if flips[k] > 0})


def check_claim6():
    import numpy as np
    from sklearn.decomposition import PCA as SkPCA

    print("=== Claim 6: n_components=100, random_state=0, truncated to min(X.shape) ===")

    # (a) Parameters of the projector the widget builds
    proj = _widget_projector()
    print("widget: n_components =", proj.params["n_components"],
          "| random_state =", proj.params["random_state"],
          "| svd_solver =", proj.params["svd_solver"],
          "| projector.component =", proj.component)

    # (b) Truncation min(min(X.shape), 100). X = the data AFTER preprocessing.
    iris = Table("iris")
    for name, data in [("iris", iris), ("heart_disease", Table("heart_disease")),
                       ("iris 3 rows", iris[:3])]:
        skl = _widget_projector()(data).proj
        print(f"{name:14s} X = {skl.n_samples_} x {skl.n_features_in_} | "
              f"n_components_ = {skl.n_components_} | "
              f"components_.shape = {skl.components_.shape} | "
              f"sum(ratio) = {skl.explained_variance_ratio_.sum():.15f}")

    # (c) Without Orange's truncation, sklearn rejects n_components=100
    try:
        SkPCA(n_components=100).fit(iris.X)
        print("sklearn n_components=100 on iris: passes")
    except ValueError as e:
        print("sklearn n_components=100 on iris: ValueError:", str(e)[:70], "...")

    # (d) The number of components chosen in the widget (ncomponents) does not change the fit
    class FakeWidgetFiveComponents:
        normalize = True
        ncomponents = 5
    a = _widget_projector()(Table("heart_disease")).proj
    b = OWPCA._create_projector(FakeWidgetFiveComponents())(Table("heart_disease")).proj
    print("ncomponents 2 vs 5: n_components_ =", a.n_components_, b.n_components_,
          "| components_ exactly equal =", np.array_equal(a.components_, b.components_))

    # (e) random_state is not used by the covariance_eigh / full paths
    for solver in ["auto", "full"]:
        pre = PCA.preprocessors + [Normalize(center=False)]
        r0 = PCA(n_components=100, random_state=0, svd_solver=solver,
                 preprocessors=pre)(Table("heart_disease")).proj
        r1 = PCA(n_components=100, random_state=12345, svd_solver=solver,
                 preprocessors=pre)(Table("heart_disease")).proj
        print(f"svd_solver={solver:4s} ({r0._fit_svd_solver}): random_state 0 vs 12345, "
              f"components_ exactly equal = {np.array_equal(r0.components_, r1.components_)}")

    # (f) The 100-component limit: if min(n, p) > 125 then 100 < 0.8*min(n, p),
    #     and 'auto' can choose 'randomized' (_pca.py:539). Synthetic normal data.
    from Orange.data import Domain, ContinuousVariable
    rng = np.random.default_rng(0)
    for n, p in [(1000, 125), (1000, 126), (1000, 200), (600, 130)]:
        dom = Domain([ContinuousVariable(f"x{i}") for i in range(p)])
        skl = PCA(n_components=100, random_state=0)(
            Table.from_numpy(dom, rng.normal(size=(n, p)))).proj
        print(f"synthetic {n}x{p}: solver = {skl._fit_svd_solver} | "
              f"n_components_ = {skl.n_components_}")


def check_claim7():
    import numpy as np

    print("=== Claim 7: heart_disease, NaN, discrete variables, 7 directions with ~0 variance ===")
    np.set_printoptions(precision=4, linewidth=100, suppress=True)
    data = Table("heart_disease")

    # (a) Raw data: type of each attribute and number of NaN (the target is left out of PCA)
    attrs = data.domain.attributes
    print("raw X =", data.X.shape, "| target =", data.domain.class_var.name)
    for i, v in enumerate(attrs):
        kind = f"discrete, {len(v.values)} values" if v.is_discrete else "continuous"
        print(f"  {v.name:26s} {kind:18s} NaN = {int(np.isnan(data.X[:, i]).sum())}")
    discrete = [v for v in attrs if v.is_discrete]
    print("total NaN =", int(np.isnan(data.X).sum()),
          "| rows with NaN =", int(np.isnan(data.X).any(axis=1).sum()),
          "| discrete variables =", len(discrete),
          "| continuous =", len(attrs) - len(discrete))

    # (b) Columns before/after Continuize: a continuous variable stays 1 column,
    #     a discrete one becomes 1 column per value
    con = Continuize()(data)
    expected = (len(attrs) - len(discrete)) + sum(len(v.values) for v in discrete)
    print("columns: before =", len(attrs), "| after Continuize =",
          len(con.domain.attributes), "| expected 6 + sum(number of values) =", expected)

    # (c) SklImpute: NaN is replaced with the column mean. thal indicators in the
    #     missing rows become fractions, and the indicators of one variable still sum to 1.
    imp = SklImpute()(con)
    names = [v.name for v in imp.domain.attributes]
    print("columns after SklImpute =", len(names), "| NaN left =",
          int(np.isnan(imp.X).sum()))
    missing_rows = np.where(np.isnan(data.X[:, attrs.index(data.domain["thal"])]))[0]
    thal_cols = [j for j, s in enumerate(names) if s.startswith("thal=")]
    print("rows with thal missing:", missing_rows + 1, "| columns:", [names[j] for j in thal_cols])
    print(imp.X[np.ix_(missing_rows, thal_cols)])
    print("thal column means (complete data):",
          np.nanmean(con.X[:, thal_cols], axis=0))
    # sum of indicator columns per discrete variable, all rows
    groups = {v.name: [j for j, s in enumerate(names) if s.startswith(v.name + "=")]
              for v in discrete}
    sums = np.array([imp.X[:, g].sum(axis=1) for g in groups.values()])
    print("indicators per variable sum to 1 in all rows:",
          np.allclose(sums, 1), "| max|sum - 1| =", f"{np.abs(sums - 1).max():.1e}")

    # (d) Match with Claim 4. After Normalize, column z_j = x_j / sd_j.
    #     Since sum_j x_j = 1 for each group, the vector w (w_j = sd_j on the group's
    #     columns, 0 elsewhere) gives a constant z @ w = 1, so the variance along w = 0.
    model = _widget_projector()(data)
    ev, C = model.proj.explained_variance_, model.proj.components_
    null = ev < 1e-10
    print("components with explained_variance_ < 1e-10:", int(null.sum()),
          "| numbers:", np.where(null)[0] + 1)
    sd = imp.X.std(axis=0, ddof=0)                  # the SD that Normalize uses
    W = np.zeros((len(groups), len(names)))
    for r, g in enumerate(groups.values()):
        W[r, g] = sd[g]
    W /= np.linalg.norm(W, axis=1, keepdims=True)   # length 1
    # The projection of each w onto the 18 components with variance > 0 must be ~0,
    # and the remainder of w after projecting onto the 7 ~0 components must be ~0.
    onto_nonnull = np.abs(W @ C[~null].T).max()
    Cn = C[null]
    remainder = np.abs(W - (W @ Cn.T) @ Cn).max()
    print("max|w . components 1-18|        =", f"{onto_nonnull:.2e}")
    print("max|w - projection onto 19-25|  =", f"{remainder:.2e}")
    print("rank W =", np.linalg.matrix_rank(W),
          "| data variance along w (ddof=1):",
          np.var(_preprocessed(data) @ W.T, axis=0, ddof=1))

    # (e) The formula for the number of zero-variance directions, tested on 50 rows of
    #     synthetic data. Continuize drops variables by the declared len(var.values)
    #     (continuize.py:21), not by the values that occur. Normalize replaces
    #     SD = 0 with 1 (normalize.py:53-54), so a constant column stays constant.
    from Orange.data import Domain, ContinuousVariable, DiscreteVariable
    rng = np.random.default_rng(0)
    n = 50
    columns = {
        # name: (variable, column values, original formula prediction, corrected prediction)
        "k1": (ContinuousVariable("k1"), rng.normal(size=n), 0, 0),
        "k2": (ContinuousVariable("k2"), rng.normal(size=n), 0, 0),
        "const": (ContinuousVariable("const"), np.full(n, 7.0), 1, 1),
        # A: 3 values, all occur, 3 NaN
        "A": (DiscreteVariable("A", values=("a", "b", "c")),
              np.r_[rng.integers(0, 3, n - 3), [np.nan] * 3], 1, 1),
        # B: 3 values, only 2 occur -> (3-2)+1 = 2
        "B": (DiscreteVariable("B", values=("a", "b", "c")),
              rng.integers(0, 2, n).astype(float), 1, 2),
        # C: 2 values, only 1 occurs -> (2-1)+1 = 2
        "C": (DiscreteVariable("C", values=("a", "b")), np.zeros(n), 1, 2),
        # D: 2 values, entirely NaN -> dropped by SklImpute, 0
        "D": (DiscreteVariable("D", values=("a", "b")), np.full(n, np.nan), 0, 0),
        # E: 1 value -> dropped by Continuize, 0
        "E": (DiscreteVariable("E", values=("a",)), np.zeros(n), 0, 0),
    }
    synthetic = Table.from_numpy(Domain([v for v, *_ in columns.values()]),
                                 np.column_stack([x for _, x, *_ in columns.values()]))
    ev = _widget_projector()(synthetic).proj.explained_variance_
    print(f"synthetic {n} rows: columns after preprocessing =",
          _preprocessed(synthetic).shape[1], "| components =", len(ev),
          "| explained_variance_ < 1e-10 =", int((ev < 1e-10).sum()))
    print("  original formula prediction (discrete >=2 values, not entirely NaN, + constant continuous) =",
          sum(a for *_, a, _ in columns.values()))
    print("  corrected prediction (per discrete: declared values - values that occur + 1) =",
          sum(b for *_, b in columns.values()))


def _preprocessed(data):
    """X after the widget's preprocessing (Continuize, SklImpute, Normalize)."""
    for pp in _widget_projector().preprocessors:
        data = pp(data)
    return data.X


if __name__ == "__main__":
    check_claim1()
    print()
    check_claim2()
    print()
    check_claim3()
    print()
    check_claim4()
    print()
    check_claim5()
    print()
    check_claim6()
    print()
    check_claim7()
