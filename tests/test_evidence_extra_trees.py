"""GUI evidence for claim 3c (evidence/extra_trees/) vs the same cross-validation from a script.

Reference: tests/extra_trees_evidence.py (widget settings, stratified 10-fold CV,
random_state 42). A test is skipped while the .pkl for its dataset does not exist.
"""
import numpy as np
import pytest
from Orange.evaluation import AUC, CA, CrossValidation
from Orange.widgets.evaluate.owtestandscore import results_merge
from Orange.widgets.model.owrandomforest import OWRandomForest
from Orange.widgets.model.owtree import OWTreeLearner
from orangewidget.tests.base import WidgetTest

import extra_trees_evidence as ev
from datasets import load_table
from orangecontrib.zest.widgets.owzestextratrees import OWZestExtraTrees


@pytest.mark.parametrize("data", list(ev.DATASETS))
def test_gui_results_identical_to_script(data):
    if not (ev.EVIDENCE / f"{data}_et_3c_results.pkl").exists():
        pytest.skip(f"GUI evidence for {data} does not exist yet")
    gui = ev.load_gui_results(data)
    ref = ev.rerun(load_table(ev.DATASETS[data]))
    assert sorted(gui.learner_names) == sorted(ref.learner_names)
    rows = ev.compare(gui, ref)
    assert [r for r in rows if not (r["allclose"] and r["same_predictions"])] == []


def test_merged_results_scores_equal_per_learner_scores():
    # Test and Score merges per-learner Results with results_merge; the scores in the
    # widget table are computed per learner (score_by_folds=False). load_gui_results
    # sets score_by_folds=False on the merged Results; check that the results match.
    table = load_table("heart_disease")
    learners = ev.gui_learners()
    del learners["Zest Extra Trees"]  # two fast learners are enough for this check
    parts = []
    for learner in learners.values():
        cv = CrossValidation(**ev.CV, store_data=True)
        parts.append(cv(table, [learner]))
    merged = results_merge(parts)
    merged.learner_names = list(learners)
    assert merged.score_by_folds  # Results() default: AUC averaged over folds
    merged.score_by_folds = False
    got = ev.scores(merged)
    for name, part in zip(learners, parts):
        assert not part.score_by_folds
        np.testing.assert_allclose(got[name], (CA(part)[0], AUC(part)[0]))


class TestLearnersMatchWidgets(WidgetTest):
    """gui_learners() must equal the learners the widgets create with the settings in
    the README (defaults, except Replicable training ON in Random Forest and 100 trees
    in Random Forest 100)."""

    def test_zest_extra_trees(self):
        got = self.create_widget(OWZestExtraTrees).create_learner()
        ref = ev.gui_learners()["Zest Extra Trees"]
        for attr in ("n_trees", "K", "n_min", "score", "random_state"):
            assert getattr(got, attr) == getattr(ref, attr), attr

    def test_tree(self):
        got = self.create_widget(OWTreeLearner).create_learner()
        ref = ev.gui_learners()["Tree"]
        assert type(got) is type(ref)
        assert _params(got) == _params(ref)

    def test_random_forest_replicable(self):
        widget = self.create_widget(OWRandomForest)
        widget.use_random_state = True
        got = widget.create_learner()
        ref = ev.gui_learners()["Random Forest"]
        assert type(got) is type(ref)
        assert _params(got) == _params(ref)

    def test_random_forest_100(self):
        widget = self.create_widget(OWRandomForest)
        widget.use_random_state = True
        widget.n_estimators = 100
        got = widget.create_learner()
        ref = ev.gui_learners()["Random Forest 100"]
        assert _params(got) == _params(ref)


def _params(fitter):
    """Parameters of the classification learner the fitter uses for a discrete class."""
    return fitter.get_learner(fitter.CLASSIFICATION).params
