"""GUI evidence for claim 3c (ADR 0004): Zest Extra Trees vs Tree vs Random Forest in Test and Score.

The GUI saves the "Evaluation Results" output of Test and Score to
evidence/extra_trees/<data>_et_3c_results.pkl through Python Script. This module loads
that .pkl, reruns the same cross-validation from a script, and computes CA/AUC as the
Test and Score table does. Reference settings: evidence/extra_trees/README.md.
"""
import pickle
from pathlib import Path

import numpy as np
from Orange.evaluation import AUC, CA, CrossValidation
from Orange.modelling import RandomForestLearner, TreeLearner

from orangecontrib.zest.extra_trees import ZestExtraTreesLearner

EVIDENCE = Path(__file__).resolve().parent.parent / "evidence" / "extra_trees"

# Evidence file name -> dataset name for datasets.load_table.
DATASETS = {"iris": "iris", "wine": "wine", "heart": "heart_disease"}

# Orange 3.40.0 Test and Score: CrossValidation with random_state=42 (hard-coded in
# the widget, cannot be changed from the GUI). In the GUI: 10 folds, Stratified ON.
CV = dict(k=10, stratified=True, random_state=42)


def gui_learners():
    """Learners with the widget settings in the .ows, in the order of the names in Test
    and Score.

    Zest Extra Trees: widget defaults (100 trees, K = √p rounded, n_min 2, paper
    score, seed 0). Tree: OWTree widget defaults. Random Forest: OWRandomForest widget
    defaults, plus "Replicable training" ON (random_state=0). Random Forest 100: the
    same, with 100 trees (the node is renamed in the canvas). Tree and Random Forest
    come from Orange.modelling (fitter), the same classes the widgets create."""
    return {
        "Zest Extra Trees": ZestExtraTreesLearner(),
        "Tree": TreeLearner(max_depth=100, min_samples_split=5, min_samples_leaf=2,
                            binarize=True, sufficient_majority=0.95),
        "Random Forest": RandomForestLearner(n_estimators=10, min_samples_split=5,
                                             random_state=0),
        "Random Forest 100": RandomForestLearner(n_estimators=100, min_samples_split=5,
                                                 random_state=0),
    }


def load_gui_results(data):
    """Results pickled from the GUI. Test and Score builds the merged Results with a
    new Results(), so its score_by_folds is True; the widget table computes scores
    from per-learner Results with score_by_folds=False (AUC over all test rows at
    once). It is set to False here so CA/AUC match the table."""
    with open(EVIDENCE / f"{data}_et_3c_results.pkl", "rb") as f:
        res = pickle.load(f)
    res.score_by_folds = False
    return res


def rerun(table):
    """The same cross-validation from a script. Returned with learner_names like the
    Results from the GUI."""
    learners = gui_learners()
    res = CrossValidation(**CV, store_data=True)(table, list(learners.values()))
    res.learner_names = list(learners)
    return res


def scores(res):
    """{learner name: (CA, AUC)}; multiclass AUC = weighted one-vs-rest average, the
    Test and Score default ("Average over classes")."""
    ca, auc = CA(res), AUC(res)
    return {name: (ca[i], auc[i]) for i, name in enumerate(res.learner_names)}


def compare(gui, ref):
    """Compare the GUI Results with the script results, per learner (matched by name).

    Test rows (row_indices), folds, and actual classes must be exactly equal.
    Probabilities are compared with np.allclose (rtol=1e-5, atol=1e-8) and predictions
    must be equal. Returns a list of dicts, one per learner."""
    assert np.array_equal(gui.row_indices, ref.row_indices), "test rows differ"
    assert np.array_equal(gui.actual, ref.actual), "actual classes differ"
    assert all(np.array_equal(a, b) for a, b in zip(gui.folds, ref.folds)), "folds differ"
    rows = []
    for j, name in enumerate(ref.learner_names):
        i = list(gui.learner_names).index(name)
        p_gui, p_ref = gui.probabilities[i], ref.probabilities[j]
        rows.append({
            "learner": name,
            "allclose": bool(np.allclose(p_gui, p_ref, rtol=1e-5, atol=1e-8)),
            "max_diff": float(np.max(np.abs(p_gui - p_ref))),
            "same_predictions": bool(np.array_equal(gui.predicted[i], ref.predicted[j])),
        })
    return rows
