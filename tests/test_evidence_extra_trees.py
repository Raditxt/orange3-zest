"""Bukti GUI 3c (evidence/extra_trees/) vs cross-validation yang sama dari skrip.

Acuan: tests/extra_trees_evidence.py (setting widget, CV 10 fold stratified, random_state 42).
Tes di-skip selama .pkl dataset itu belum ada.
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
def test_gui_results_identik_dengan_skrip(data):
    if not (ev.EVIDENCE / f"{data}_et_3c_results.pkl").exists():
        pytest.skip(f"bukti GUI {data} belum ada")
    gui = ev.load_gui_results(data)
    ref = ev.rerun(load_table(ev.DATASETS[data]))
    assert sorted(gui.learner_names) == sorted(ref.learner_names)
    rows = ev.compare(gui, ref)
    assert [r for r in rows if not (r["allclose"] and r["prediksi_sama"])] == []


def test_skor_results_gabungan_sama_dengan_per_learner():
    # Test and Score menggabung Results per learner dengan results_merge; skor di
    # tabel widget dihitung per learner (score_by_folds=False). load_gui_results
    # menyetel score_by_folds=False pada Results gabungan; cek bahwa hasilnya sama.
    table = load_table("heart_disease")
    learners = ev.gui_learners()
    del learners["Zest Extra Trees"]  # cukup dua learner cepat untuk cek ini
    parts = []
    for learner in learners.values():
        cv = CrossValidation(**ev.CV, store_data=True)
        parts.append(cv(table, [learner]))
    merged = results_merge(parts)
    merged.learner_names = list(learners)
    assert merged.score_by_folds  # default Results(): AUC rata-rata per fold
    merged.score_by_folds = False
    got = ev.scores(merged)
    for name, part in zip(learners, parts):
        assert not part.score_by_folds
        np.testing.assert_allclose(got[name], (CA(part)[0], AUC(part)[0]))


class TestLearnerSamaDenganWidget(WidgetTest):
    """gui_learners() harus sama dengan learner yang dibuat widget dengan setting
    di README (default, kecuali Replicable training ON di Random Forest dan 100 pohon
    di Random Forest 100)."""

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
    """Parameter learner klasifikasi yang dipakai fitter untuk data berkelas diskret."""
    return fitter.get_learner(fitter.CLASSIFICATION).params
