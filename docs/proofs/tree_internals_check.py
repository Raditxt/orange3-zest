"""Proof of 7 claims about how Orange 3.40.0 builds Tree (the reference for ExtDT).

Run with Orange's bundled Python:
    python docs/proofs/tree_internals_check.py

Each claim has one check_claimN() function that prints numbers and uses assert,
so exit code 0 means all seven claims hold. The specification is in
docs/orange-tree-internals.md. Data: iris (classification, purely numeric) and
heart_disease (classification with mixed discrete/numeric attributes and NaN; also
used for regression with the target "max HR").
"""

from collections import Counter

import numpy as np

import Orange
from Orange.data import Table, Domain, DiscreteVariable
from Orange.modelling.tree import TreeLearner
from Orange.classification.tree import TreeLearner as ClsTreeLearner
from Orange.regression.tree import TreeLearner as RegTreeLearner
from Orange.tree import DiscreteNode, MappedDiscreteNode, NumericNode, TreeModel
from Orange.widgets.model.owtree import OWTreeLearner

IRIS = Table("iris")
HD = Table("heart_disease")


def _widget_kwargs(**overrides):
    """The Tree widget's learner_kwargs() without opening the GUI.

    learner_kwargs() only reads the Setting attributes and self.preprocessors,
    so a mock object holding the Setting defaults is enough (they can be changed).
    """
    class FakeWidget:
        preprocessors = None          # no Preprocessor signal connected
    for name in ("binary_trees", "limit_min_leaf", "min_leaf",
                 "limit_min_internal", "min_internal", "limit_depth",
                 "max_depth", "limit_majority", "sufficient_majority"):
        setattr(FakeWidget, name, getattr(OWTreeLearner, name).default)
    for name, value in overrides.items():
        setattr(FakeWidget, name, value)
    return OWTreeLearner.learner_kwargs(FakeWidget())


def _hd_regression():
    """heart_disease with the numeric target "max HR" (other attributes unchanged)."""
    t = HD.domain["max HR"]
    dom = Domain([a for a in HD.domain.attributes if a is not t], t)
    return HD.transform(dom)


def _nodes(node):
    """All nodes (not None) in pre-order."""
    if node is None:
        return
    yield node
    for c in node.children:
        yield from _nodes(c)


# ---------- brute-force NumPy scores (independent reference) ----------

def _entropy(y, n_cls):
    p = np.bincount(y.astype(int), minlength=n_cls) / len(y)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def _gain_cls(y, groups, n_cls):
    """Information gain (bits) of splitting y by the labels in groups."""
    h = _entropy(y, n_cls)
    for g in np.unique(groups):
        m = groups == g
        h -= m.mean() * _entropy(y[m], n_cls)
    return h


def _gain_reg(y, groups):
    """MSE reduction: var(y) - weighted mean of the children's var (ddof=0)."""
    v = np.var(y)
    for g in np.unique(groups):
        m = groups == g
        v -= m.mean() * np.var(y[m])
    return v


def _brute_root(data, binarize, min_leaf, regression=False):
    """The best score of each attribute at the root, recomputed with NumPy.

    Returns a list of (score, split description) per attribute, in domain order.
    """
    y_all = data.Y
    n_cls = 0 if regression else len(data.domain.class_var.values)
    gain = (lambda y, g: _gain_reg(y, g)) if regression else \
        (lambda y, g: _gain_cls(y, g, n_cls))
    result = []
    for j, attr in enumerate(data.domain.attributes):
        x = data.X[:, j]
        known = ~np.isnan(x)
        xk, yk, frac = x[known], y_all[known], known.mean()
        best = (0.0, None)
        if attr.is_continuous:
            for t in np.unique(xk)[:-1]:          # candidates = data values
                left = xk <= t
                if left.sum() < min_leaf or (~left).sum() < min_leaf:
                    continue
                s = gain(yk, left.astype(int)) * frac
                if s > best[0] + 1e-12:
                    best = (s, t)
        elif binarize and len(attr.values) > 2:
            nv = len(attr.values)
            for mask in range(1, 2 ** (nv - 1)):  # all nontrivial 2-groupings
                side = (mask >> xk.astype(int)) & 1
                if side.sum() < min_leaf or (1 - side).sum() < min_leaf:
                    continue
                s = gain(yk, side) * frac
                if s > best[0] + 1e-12:
                    best = (s, mask)
        else:                                     # multiway, one branch per value
            counts = np.bincount(xk.astype(int), minlength=len(attr.values))
            ok = counts >= min_leaf                # small branches are dropped
            if ok.sum() >= 2:
                m = ok[xk.astype(int)]
                s = gain(yk[m], xk[m]) * m.sum() / len(x)
                best = (s, "multiway")
        result.append(best)
    return result


# ------------------------------- claims -------------------------------

def check_claim1():
    print("=== Claim 1: the Tree widget uses Orange's TreeLearner, not sklearn ===")
    print("Orange version:", Orange.version.version)
    assert Orange.version.version.startswith("3.40.0")

    fitter_cls = OWTreeLearner.LEARNER
    print("OWTreeLearner.LEARNER :", fitter_cls.__module__ + "." + fitter_cls.__name__)
    assert fitter_cls is TreeLearner
    print("__fits__              :", {k: v.__module__ + "." + v.__name__
                                       for k, v in fitter_cls.__fits__.items()})
    assert fitter_cls.__fits__["classification"] is ClsTreeLearner
    assert fitter_cls.__fits__["regression"] is RegTreeLearner

    kw = _widget_kwargs()
    print("learner_kwargs default:", kw)
    assert kw == dict(max_depth=100, min_samples_split=5, min_samples_leaf=2,
                      binarize=True, preprocessors=None, sufficient_majority=0.95)

    f = fitter_cls(**kw)
    cls_l, reg_l = f.get_learner("classification"), f.get_learner("regression")
    print("classification params:", cls_l.params)
    print("regression params    :", reg_l.params)
    assert type(cls_l) is ClsTreeLearner and type(reg_l) is RegTreeLearner
    assert "sufficient_majority" not in reg_l.params
    print("default preprocessors: classification", cls_l.preprocessors,
          "| regression", reg_l.preprocessors)
    assert tuple(cls_l.preprocessors) == () and tuple(reg_l.preprocessors) == ()

    m_iris = f(IRIS)
    m_reg = f(_hd_regression())
    print("model iris / regression:", type(m_iris).__name__, "/", type(m_reg).__name__)
    assert type(m_iris) is TreeModel and type(m_reg) is TreeModel

    # Preprocessors from the widget signal only reach the classification learner:
    # the Fitter filters kwargs by the learner's __init__ co_varnames, and the
    # regression __init__ has no "preprocessors" name.
    f2 = fitter_cls(**{**kw, "preprocessors": ["MARKER"]})
    pc = f2.get_learner("classification").preprocessors
    pr = f2.get_learner("regression").preprocessors
    print("signal preprocessors : classification", pc, "| regression", pr)
    assert tuple(pc) == ("MARKER",) and tuple(pr) == ()


def check_claim2():
    print("=== Claim 2: split criterion = information gain (classification), "
          "MSE reduction (regression) ===")
    kw = _widget_kwargs()
    for name, data, regression in (("iris", IRIS, False),
                                   ("heart_disease", HD, False),
                                   ("heart_disease reg (max HR)", _hd_regression(), True)):
        model = TreeLearner(**kw)(data)
        scores = _brute_root(data, True, kw["min_samples_leaf"], regression)
        s = np.array([b[0] for b in scores])
        winner = int(np.flatnonzero(s >= s.max() - 1e-12)[0])  # tie -> first index
        print(f"{name}: Orange root = {model.root.attr.name!r}, "
              f"brute-force = {data.domain.attributes[winner].name!r}, "
              f"score = {s[winner]:.10f}")
        assert model.root.attr_idx == winner
        if not regression and name == "iris":
            tied = [data.domain.attributes[i].name
                    for i in np.flatnonzero(np.isclose(s, s.max(), rtol=0, atol=1e-12))]
            print("  tied scores at the iris root:", tied, "-> the first index is chosen")
            assert tied == ["petal length", "petal width"]

    # The Cython scorer's score = the NumPy formula (not Gini, not gain ratio)
    from Orange.classification import _tree_scorers as ts
    x = np.ascontiguousarray(IRIS.X[:, 0])
    sc, cut = ts.find_threshold_entropy(x, IRIS.Y, np.argsort(x), 3, 2)
    ig = _gain_cls(IRIS.Y, (x > cut).astype(int), 3)
    print(f"iris sepal length: Cython {sc:.12f} vs IG NumPy {ig:.12f} "
          f"(diff {abs(sc - ig):.1e})")
    assert np.isclose(sc, ig, rtol=0, atol=1e-10)
    r = _hd_regression()
    j = [a.name for a in r.domain.attributes].index("age")
    x = np.ascontiguousarray(r.X[:, j])
    sc, cut = ts.find_threshold_MSE(x, r.Y, np.argsort(x), 2)
    dm = _gain_reg(r.Y, (x > cut).astype(int))
    print(f"regression age   : Cython {sc:.10f} vs dMSE NumPy {dm:.10f} "
          f"(diff {abs(sc - dm):.1e})")
    assert np.isclose(sc, dm, rtol=0, atol=1e-8)


def check_claim3():
    print("=== Claim 3: discrete attribute = multiway (binarize=False) or "
          "optimal 2-grouping (binarize=True) ===")
    base = _widget_kwargs()

    m_multi = TreeLearner(**{**base, "binarize": False})(HD)
    m_bin = TreeLearner(**base)(HD)
    r = m_multi.root
    print(f"binarize=False: root {type(r).__name__} {r.attr.name!r}, "
          f"{len(r.children)} branches, values = {r.attr.values}")
    assert type(r) is DiscreteNode and len(r.children) == len(r.attr.values)
    r = m_bin.root
    print(f"binarize=True : root {type(r).__name__} {r.attr.name!r}, "
          f"{len(r.children)} branches, value->branch mapping = {r.mapping.tolist()}")
    assert type(r) is MappedDiscreteNode and len(r.children) == 2

    # mapping = the best grouping from brute force over all 2^(k-1)-1 groupings
    scores = _brute_root(HD, True, base["min_samples_leaf"])
    _, mask = scores[r.attr_idx]
    mapping_bf = [(mask >> v) & 1 for v in range(len(r.attr.values))]
    print("  brute-force mapping:", mapping_bf)
    assert r.mapping.tolist() == mapping_bf

    # Binary attributes stay DiscreteNode even with binarize=True
    node_types = {(type(n).__name__, len(n.attr.values))
                  for n in _nodes(m_bin.root) if n.attr is not None and n.attr.is_discrete}
    print("  discrete (node type, number of values) in the binarize=True tree:", sorted(node_types))
    assert all(t == "DiscreteNode" for t, k in node_types if k == 2)
    assert all(t == "MappedDiscreteNode" for t, k in node_types if k > 2)

    # Limit of exhaustive binarization: > 16 values is rejected
    print("  MAX_BINARIZATION =", ClsTreeLearner.MAX_BINARIZATION)
    many_values = DiscreteVariable("v17", values=tuple(f"n{i}" for i in range(17)))
    dom = Domain([many_values], IRIS.domain.class_var)
    data = Table.from_numpy(dom, (np.arange(150) % 17)[:, None].astype(float), IRIS.Y)
    try:
        TreeLearner(**base)(data)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        print("  17 values + binarize=True -> ValueError:", e)
    TreeLearner(**{**base, "binarize": False})(data)   # multiway still runs


def check_claim4():
    print("=== Claim 4: numeric threshold = a data value (max of the left side), "
          "not the midpoint ===")
    kw = _widget_kwargs()
    total = 0
    for name, data in (("iris", IRIS), ("heart_disease", HD),
                       ("heart_disease reg", _hd_regression())):
        model = TreeLearner(**kw)(data)
        for n in _nodes(model.root):
            if not isinstance(n, NumericNode):
                continue
            col = data.X[n.subset, n.attr_idx]
            col = col[~np.isnan(col)]
            left = col[col <= n.threshold]
            assert n.threshold in col                  # a value present in the data
            assert n.threshold == left.max()           # = max of the left side
            total += 1
    print(f"{total} NumericNode (iris + heart_disease class./reg.): "
          "threshold is always a data value = max of the left side")

    # Direction: x <= t goes to branch 0, x > t to branch 1
    model = TreeLearner(**kw)(IRIS)
    r = model.root
    branches = [r.descend(np.array([0, 0, v, 0])) for v in (1.9, 1.9001)]
    print(f"iris root: {r.attr.name} threshold {r.threshold}; "
          f"x=1.9 -> branch {branches[0]}, x=1.9001 -> branch {branches[1]}")
    assert branches == [0, 1]
    assert [c.description for c in r.children] == ["≤ 1.9", "> 1.9"]

    # sklearn on all four columns: petal length and petal width tie at the iris root
    # (Claim 2), and sklearn breaks the tie by random_state.
    from Orange.classification import SklTreeLearner
    roots = Counter()
    for seed in range(200):
        tree = SklTreeLearner(criterion="entropy", random_state=seed)(IRIS).skl_model.tree_
        roots[IRIS.domain.attributes[tree.feature[0]].name,
              round(float(tree.threshold[0]), 4)] += 1
    print("sklearn (entropy, all columns) root over random_state 0-199:")
    for (name, threshold), count in sorted(roots.items()):
        print(f"  {name} threshold {threshold:.2f}: {count} seeds")
    assert set(roots) == {("petal length", 2.45), ("petal width", 0.8)}

    # sklearn reference: same partition, midpoint threshold. Fitted on petal length only,
    # so that the tie cannot change the root.
    petal_length = IRIS.transform(
        Domain([IRIS.domain["petal length"]], IRIS.domain.class_var))
    skl = SklTreeLearner(criterion="entropy", random_state=0)(petal_length).skl_model
    root_name = petal_length.domain.attributes[skl.tree_.feature[0]].name
    print(f"sklearn (entropy, petal length only) root: {root_name} "
          f"threshold {skl.tree_.threshold[0]:.2f} = (1.9 + 3.0) / 2")
    assert np.isclose(skl.tree_.threshold[0], (1.9 + 3.0) / 2)


def check_claim5():
    print("=== Claim 5: missing values ===")
    kw = _widget_kwargs()

    # (a) Rows with a NaN target are not used at all
    d = IRIS.copy()
    with d.unlocked():
        d.Y[[0, 60, 120]] = np.nan
    m = TreeLearner(**kw)(d)
    print("(a) NaN target in 3 rows -> root.subset:", len(m.root.subset), "of", len(d))
    assert len(m.root.subset) == 147 and not {0, 60, 120} & set(m.root.subset)

    # (b) No imputation: rows with NaN in the split attribute go to no child
    m = TreeLearner(**kw)(HD)
    r = m.root
    n_nan = int(np.isnan(HD.X[r.subset, r.attr_idx]).sum())
    in_children = sum(len(c.subset) for c in r.children if c is not None)
    print(f"(b) heart_disease root {r.attr.name!r}: {len(r.subset)} rows, "
          f"{n_nan} NaN, children hold {in_children}")
    assert n_nan > 0 and in_children == len(r.subset) - n_nan

    # (c) The score is multiplied by the fraction of known rows: 60% NaN in petal
    #     length (score tied with petal width) moves the root to petal width
    d = IRIS.copy()
    rng = np.random.default_rng(0)
    with d.unlocked():
        d.X[rng.choice(150, 90, replace=False), 2] = np.nan
    m = TreeLearner(**kw)(d)
    print("(c) 60% NaN in petal length -> root moves to", repr(m.root.attr.name))
    assert m.root.attr.name == "petal width"

    # (d) Prediction: NaN in the split attribute -> stops at that node,
    #     and the result is the class distribution of that internal node
    m = TreeLearner(**kw)(IRIS)
    x = IRIS[:1].copy()
    with x.unlocked():
        x.X[0, m.root.attr_idx] = np.nan
    p = m(x, ret=m.Probs)[0]
    print("(d) iris row 0, petal length NaN -> prob", p.round(4),
          "= root", m.root.value)
    assert np.allclose(p, m.root.value / m.root.value.sum(), rtol=0, atol=1e-12)


def check_claim6():
    print("=== Claim 6: stopping parameters ===")
    kw = _widget_kwargs()
    for name, data, regression in (("iris", IRIS, False), ("heart_disease", HD, False),
                                   ("heart_disease reg", _hd_regression(), True)):
        m = TreeLearner(**kw)(data)
        all_nodes = list(_nodes(m.root))
        internal = [n for n in all_nodes if n.children]
        min_node = min(len(n.subset) for n in all_nodes)
        min_int = min(len(n.subset) for n in internal)
        print(f"{name}: {len(all_nodes)} nodes, depth {m.depth()}, "
              f"min |node| = {min_node} (>= min_samples_leaf 2), "
              f"min |internal| = {min_int} (>= min_samples_split 5)")
        assert min_node >= kw["min_samples_leaf"]
        assert min_int >= kw["min_samples_split"]
        if not regression:
            maj = max(np.max(np.asarray(n.value)) / np.sum(n.value) for n in internal)
            print(f"  max majority at an internal node = {maj:.4f} (< 0.95)")
            assert maj < kw["sufficient_majority"]

    # max_depth = number of split levels; the model's depth() <= max_depth
    for md in (1, 2, 3):
        m = TreeLearner(**{**kw, "max_depth": md})(HD)
        print(f"max_depth={md} -> depth {m.depth()}")
        assert m.depth() == md

    # Checkbox off in the widget -> "no limit" value
    off = _widget_kwargs(limit_min_leaf=False, limit_min_internal=False,
                         limit_depth=False, limit_majority=False)
    print("all checkboxes off:", {k: off[k] for k in
          ("max_depth", "min_samples_split", "min_samples_leaf", "sufficient_majority")})
    assert (off["max_depth"], off["min_samples_split"], off["min_samples_leaf"],
            off["sufficient_majority"]) == (None, 2, 1, 1)
    # sufficient_majority=1: only pure nodes stop because of the majority
    m = TreeLearner(**off)(IRIS)
    pure = all(np.max(np.asarray(n.value)) == np.sum(n.value) for n in _nodes(m.root) if not n.children)
    print("  iris without limits: all leaves pure =", pure, "| depth", m.depth())
    assert pure


def check_claim7():
    print("=== Claim 7: model form and output ===")
    kw = _widget_kwargs()
    m = TreeLearner(**kw)(IRIS)
    node_types = sorted({type(n).__name__ for n in _nodes(m.root)})
    print("iris: node types =", node_types, "| nodes", m.node_count(),
          "| leaves", m.leaf_count(), "| depth", m.depth())
    assert set(node_types) <= {"Node", "DiscreteNode", "MappedDiscreteNode", "NumericNode"}
    print("  root.value (count per class, not proportions):", m.root.value)
    assert np.array_equal(m.root.value, [50, 50, 50])

    # Probability = relative frequency in the leaf, no smoothing; class = argmax
    for name, data in (("iris", IRIS), ("heart_disease (with NaN)", HD)):
        m = TreeLearner(**kw)(data)
        counts = m.get_values_by_nodes(data.X)        # pure Python traversal
        p_ref = counts / counts.sum(axis=1, keepdims=True)
        p = m(data, ret=m.Probs)
        y = m(data)
        d = np.abs(p - p_ref).max()
        print(f"{name}: model prob vs leaf value/sum, max diff {d:.1e}; "
              f"class = argmax: {np.array_equal(y, p.argmax(axis=1))}")
        assert np.allclose(p, p_ref, rtol=0, atol=1e-12)
        assert np.array_equal(y, p.argmax(axis=1))
        assert np.array_equal(m.get_values(data.X), counts)   # compiled code

    # Regression: value = [mean, var ddof=0], prediction = leaf mean
    r = _hd_regression()
    m = TreeLearner(**kw)(r)
    v = m.root.value
    print(f"regression root.value = {v.round(4)} vs mean {r.Y.mean():.4f}, "
          f"var(ddof=0) {np.var(r.Y):.4f}")
    assert np.allclose(v, [r.Y.mean(), np.var(r.Y)], rtol=0, atol=1e-9)
    pred = m(r)
    ref = m.get_values_by_nodes(r.X)[:, 0]
    print(f"  prediction = leaf mean, max diff {np.abs(pred - ref).max():.1e}")
    assert np.allclose(pred, ref, rtol=0, atol=1e-12)


if __name__ == "__main__":
    for f in (check_claim1, check_claim2, check_claim3, check_claim4,
              check_claim5, check_claim6, check_claim7):
        f()
        print()
    print("ALL CLAIMS HOLD")
