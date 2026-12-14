"""Bukti GUI 3c (ADR 0004): Zest Extra Trees vs Tree vs Random Forest di Test and Score.

GUI menyimpan output "Evaluation Results" Test and Score ke
evidence/extra_trees/<data>_et_3c_results.pkl lewat Python Script. Modul ini memuat
.pkl itu, mengulang cross-validation yang sama dari skrip, dan menghitung CA/AUC
seperti tabel Test and Score. Setting acuan: evidence/extra_trees/README.md.
"""
import pickle
from pathlib import Path

import numpy as np
from Orange.evaluation import AUC, CA, CrossValidation
from Orange.modelling import RandomForestLearner, TreeLearner

from orangecontrib.zest.extra_trees import ZestExtraTreesLearner

EVIDENCE = Path(__file__).resolve().parent.parent / "evidence" / "extra_trees"

# Nama file bukti -> nama dataset untuk datasets.load_table.
DATASETS = {"iris": "iris", "wine": "wine", "heart": "heart_disease"}

# Test and Score Orange 3.40.0: CrossValidation dengan random_state=42 (tertulis di
# kode widget, tidak bisa diubah dari GUI). Di GUI: 10 folds, Stratified ON.
CV = dict(k=10, stratified=True, random_state=42)


def gui_learners():
    """Learner dengan setting widget di .ows, urut seperti nama di Test and Score.

    Zest Extra Trees: default widget (100 pohon, K = √p dibulatkan, n_min 2, skor
    paper, seed 0). Tree: default widget OWTree. Random Forest: default widget
    OWRandomForest, plus "Replicable training" ON (random_state=0). Random Forest 100:
    sama, dengan 100 pohon (node diganti nama di canvas). Tree dan Random
    Forest dari Orange.modelling (fitter), kelas yang sama dengan yang dibuat widget."""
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
    """Results yang di-pickle dari GUI. Results gabungan Test and Score dibuat
    dengan Results() baru, jadi score_by_folds-nya True; tabel widget menghitung
    skor dari Results per learner yang score_by_folds=False (AUC dari semua baris
    uji sekaligus). Di sini disetel False supaya CA/AUC sama dengan tabel."""
    with open(EVIDENCE / f"{data}_et_3c_results.pkl", "rb") as f:
        res = pickle.load(f)
    res.score_by_folds = False
    return res


def rerun(table):
    """Cross-validation yang sama dari skrip. Dikembalikan dengan learner_names
    seperti Results dari GUI."""
    learners = gui_learners()
    res = CrossValidation(**CV, store_data=True)(table, list(learners.values()))
    res.learner_names = list(learners)
    return res


def scores(res):
    """{nama learner: (CA, AUC)}; AUC multikelas = rata-rata berbobot one-vs-rest,
    sama dengan default Test and Score ("Average over classes")."""
    ca, auc = CA(res), AUC(res)
    return {name: (ca[i], auc[i]) for i, name in enumerate(res.learner_names)}


def compare(gui, ref):
    """Bandingkan Results GUI dengan hasil skrip, per learner (dicocokkan lewat nama).

    Baris uji (row_indices), fold, dan kelas asli harus sama persis. Probabilitas
    dibandingkan dengan np.allclose (rtol=1e-5, atol=1e-8) dan prediksi harus sama.
    Mengembalikan list dict per learner."""
    assert np.array_equal(gui.row_indices, ref.row_indices), "baris uji beda"
    assert np.array_equal(gui.actual, ref.actual), "kelas asli beda"
    assert all(np.array_equal(a, b) for a, b in zip(gui.folds, ref.folds)), "fold beda"
    rows = []
    for j, name in enumerate(ref.learner_names):
        i = list(gui.learner_names).index(name)
        p_gui, p_ref = gui.probabilities[i], ref.probabilities[j]
        rows.append({
            "learner": name,
            "allclose": bool(np.allclose(p_gui, p_ref, rtol=1e-5, atol=1e-8)),
            "maks": float(np.max(np.abs(p_gui - p_ref))),
            "prediksi_sama": bool(np.array_equal(gui.predicted[i], ref.predicted[j])),
        })
    return rows
