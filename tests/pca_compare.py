"""Compare two PCA results by the test rules in docs/orange-pca-internals.md."""
import numpy as np
from Orange.widgets.unsupervised.owpca import OWPCA

RTOL, ATOL = 1e-5, 1e-8  # np.allclose default = spec tolerance
TIE_GAP = 1e-10          # test rule 3


def _widget_projector(normalize=True):
    """The PCA widget's projector; default = the widget's default settings (Normalize
    ON). The widget's ncomponents only slices the output (Claim 6), so it has no effect
    here. OWPCA._create_projector is a private API of Orange 3.40.0."""
    class Setting:
        pass
    Setting.normalize = normalize
    Setting.ncomponents = 2
    return OWPCA._create_projector(Setting())


def orange_widget_pca(table):
    """(proj, scores) through the PCA widget's projector.

    proj = the sklearn PCA object inside the Orange model (components_,
    explained_variance_, explained_variance_ratio_); scores n x k. k = min(n, p, 100)."""
    model = _widget_projector()(table)
    return model.proj, model(table).X


def preprocessed_X(table):
    """The X that sklearn receives inside Orange: the widget projector's preprocessors
    (Continuize -> SklImpute -> Normalize) run in order (ADR 0002)."""
    data = table
    for pp in _widget_projector().preprocessors:
        data = pp(data)
    return data.X


def tied_rows(components):
    """Indices of tied rows: |largest| - |second largest| < TIE_GAP."""
    top = -np.sort(-np.abs(components), axis=1)
    return [int(k) for k in np.flatnonzero(top[:, 0] - top[:, 1] < TIE_GAP)]


def zero_variance_count(table):
    """Lower bound on the number of zero-variance directions (test rule 2), from the
    data before fit: sum(declared values - values present + 1) per discrete variable
    that is not dropped, + the number of constant continuous columns."""
    count = 0
    for var in table.domain.attributes:
        col = table.get_column(var)
        present = col[~np.isnan(col)]
        if present.size == 0:          # all NaN: dropped by SklImpute
            continue
        if var.is_discrete:
            if len(var.values) < 2:    # dropped by Continuize (continuize.py:21)
                continue
            count += len(var.values) - len(np.unique(present)) + 1
        elif present.min() == present.max():
            count += 1
    return count


def _row(kind, k, tied, s, a, b, rtol, atol):
    return {"kind": kind, "pc": k + 1, "tied": tied, "s": s, "rtol": rtol,
            "atol": atol, "allclose": bool(np.allclose(a, b, rtol=rtol, atol=atol)),
            "max_diff": float(np.max(np.abs(a - b)))}


def compare(ref_comp, ref_scores, got_comp, got_scores, n_null):
    """One row per component per kind ("components" or "scores"),
    test rules 1-3.

    - n_null is taken as the exact number of null directions. zero_variance_count is
      only a lower bound (test rule 2); for iris and heart_disease it equals the
      measured number of explained_variance_ < 1e-10 (tested). Check new data first.
    - The last n_null components (null space): components are not compared; scores
      are compared with atol=1e-8, rtol=0 (the values are ~1e-15 noise, so relative
      error is meaningless).
    - Tied components in the reference: s = sign(a_k . b_k), used for the component
      **and** the k-th score column. Otherwise s = 1.
    - Other tolerances: np.allclose default (rtol=1e-5, atol=1e-8).
    """
    k_all = len(ref_comp)
    n_nonnull = k_all - n_null
    tied = set(tied_rows(ref_comp[:n_nonnull]))
    rows = []
    for k in range(k_all):
        if k >= n_nonnull:
            rows.append(_row("scores", k, False, 1, ref_scores[:, k],
                             got_scores[:, k], 0, ATOL))
            continue
        is_tied = k in tied
        s = int(np.sign(ref_comp[k] @ got_comp[k])) if is_tied else 1
        if s == 0:
            raise ValueError(f"PC{k + 1} is tied and a_k . b_k = 0: sign s cannot be "
                             "determined (the compared component is orthogonal or zero)")
        rows.append(_row("components", k, is_tied, s, ref_comp[k], s * got_comp[k],
                         RTOL, ATOL))
        rows.append(_row("scores", k, is_tied, s, ref_scores[:, k],
                         s * got_scores[:, k], RTOL, ATOL))
    return rows


def compare_variance(ref, got, n_null):
    """explained_variance_ or the ratio, two rows: non-null PCs with np.allclose
    default; null-space PCs (~1e-15, some clipped to 0) with rtol=0, atol=1e-8, the
    same rule as null-space scores (test rule 2)."""
    k = len(ref) - n_null
    rows = []
    for pc, a, b, rtol in [(f"PC1-{k}", ref[:k], got[:k], RTOL),
                           (f"PC{k + 1}-{len(ref)}", ref[k:], got[k:], 0)]:
        if a.size:
            rows.append({"pc": pc, "rtol": rtol, "atol": ATOL,
                         "allclose": bool(np.allclose(a, b, rtol=rtol, atol=ATOL)),
                         "max_diff": float(np.max(np.abs(a - b)))})
    return rows


def compare_csv(csv, exact):
    """Save Data CSV vs its original float values (.pkl/.npy). %g = 6 significant
    digits, a purely relative error (<= 5e-6), so rtol=1e-5 and atol=0."""
    diff = np.abs(csv - exact)
    nonzero = exact != 0
    return {"rtol": RTOL, "atol": 0,
            "allclose": bool(np.allclose(csv, exact, rtol=RTOL, atol=0)),
            "max_diff": float(diff.max()),
            "max_rel_diff": float((diff[nonzero] / np.abs(exact[nonzero])).max())}


def compare_ratio(csv_ratio, ref_ratio, n_null):
    """Variance ratio from the Components CSV vs the reference, two rows:
    - Non-null PCs: %g rounding, as in compare_csv (rtol=1e-5, atol=0).
    - Null-space PCs: a ratio of ~1e-16 is numerical noise that can differ between
      BLAS builds, so the null-space score rule applies (rtol=0, atol=1e-8)."""
    k = len(ref_ratio) - n_null
    rows = [{"pc": f"PC1-{k}", **compare_csv(csv_ratio[:k], ref_ratio[:k])}]
    if n_null:
        a, b = csv_ratio[k:], ref_ratio[k:]
        rows.append({"pc": f"PC{k + 1}-{len(ref_ratio)}", "rtol": 0, "atol": ATOL,
                     "allclose": bool(np.allclose(a, b, rtol=0, atol=ATOL)),
                     "max_diff": float(np.max(np.abs(a - b))), "max_rel_diff": None})
    return rows
