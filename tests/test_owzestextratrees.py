"""Widget OWZestExtraTrees: pembungkus tipis ZestExtraTreesLearner (ADR 0004).

Widget tidak menambah algoritma. Yang dicek: setting sampai ke learner, model di output
sama dengan memanggil adaptor langsung, tiap exception adaptor tampil sebagai Error
sendiri dan output Model dikosongkan, serta ikon dan kategori ditemukan lewat entry
point seperti di canvas Orange.
"""
import inspect
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import patch

import numpy as np
from Orange.data import Table
from Orange.preprocess import Continuize, RemoveNaNColumns
from Orange.preprocess.preprocess import PreprocessorList
from Orange.widgets.model.owrandomforest import OWRandomForest
from orangecanvas.registry import WidgetRegistry
from orangecanvas.resources import icon_loader
from orangewidget.tests.base import WidgetTest
from orangewidget.workflow.discovery import WidgetDiscovery

from datasets import load_table, sparse_flagged
from orangecontrib.zest.extra_trees import (DiscreteAttributesError, InvalidWeightsError,
                                            MissingClassError, MissingValuesError,
                                            NoUsableAttributesError, SparseDataError,
                                            ZestExtraTreesLearner)
from orangecontrib.zest.widgets.owzestextratrees import OWZestExtraTrees

IRIS = Table("iris")
# Seperti test adaptor: prediksi dibandingkan pada baris yang tidak ikut dilatih.
TRAIN, TEST = IRIS[::2], IRIS[1::2]
# Preprocessor kosong dari widget Preprocess: menggantikan default learner.
NO_PREPROCESSING = PreprocessorList([])


def _with(table, *, X=None, Y=None, W=None):
    """Salinan table dengan X, Y, atau W diganti."""
    return Table.from_numpy(table.domain, table.X if X is None else X,
                            table.Y if Y is None else Y,
                            W=table.W if W is None else W)


class TestOWZestExtraTrees(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWZestExtraTrees)

    def learner(self):
        return self.get_output(self.widget.Outputs.learner)

    def model(self):
        return self.get_output(self.widget.Outputs.model)

    # --- Setting -> learner ---------------------------------------------------------

    def test_default_sama_dengan_default_learner(self):
        """Tanpa setting diubah, learner dari widget = ZestExtraTreesLearner()."""
        got, ref = self.learner(), ZestExtraTreesLearner()
        self.assertIsInstance(got, ZestExtraTreesLearner)
        for attr in ("n_trees", "K", "n_min", "score", "random_state"):
            with self.subTest(attr=attr):
                self.assertEqual(getattr(got, attr), getattr(ref, attr))
        self.assertEqual(got.name, "Zest Extra Trees")

    def test_kontrol_mengubah_parameter_learner(self):
        w = self.widget
        w.controls.n_trees.setValue(7)
        w.controls.use_K.setChecked(True)
        w.controls.K.setValue(3)
        w.controls.n_min.setValue(5)
        w.controls.score_index.setCurrentIndex(1)
        w.controls.score_index.activated.emit(1)
        learner = self.learner()
        self.assertEqual((learner.n_trees, learner.K, learner.n_min, learner.score),
                         (7, 3, 5, "entropy"))

        self.assertEqual(w.score, "entropy")

        w.controls.use_K.setChecked(False)
        self.assertIsNone(self.learner().K)

    def test_setting_score_disimpan_sebagai_kunci(self):
        """Workflow tersimpan memuat "entropy", bukan posisi combo."""
        w = self.create_widget(OWZestExtraTrees, stored_settings={"score": "entropy"})
        self.assertEqual(w.controls.score_index.currentIndex(), 1)
        self.assertEqual(self.get_output(w.Outputs.learner, widget=w).score, "entropy")
        self.assertEqual(w.settingsHandler.pack_data(w)["score"], "entropy")

    def test_preprocessor_input_diteruskan_ke_learner(self):
        self.send_signal(self.widget.Inputs.preprocessor, NO_PREPROCESSING)
        self.assertEqual(self.learner().preprocessors, (NO_PREPROCESSING,))
        self.assertTrue(self.widget.Information.ignored_preprocessors.is_shown())

    # --- Model --------------------------------------------------------------------

    def test_model_sama_dengan_adaptor_langsung(self):
        settings = {"n_trees": 10, "use_K": True, "K": 3, "n_min": 4, "score": "entropy"}
        w = self.create_widget(OWZestExtraTrees, stored_settings=settings)
        self.send_signal(w.Inputs.data, TRAIN, widget=w)
        model = self.get_output(w.Outputs.model, widget=w)

        ref = ZestExtraTreesLearner(n_trees=10, K=3, n_min=4, score="entropy")(TRAIN)
        got_p, ref_p = model(TEST, model.Probs), ref(TEST, ref.Probs)
        np.testing.assert_array_equal(got_p, ref_p)
        self.assertEqual(model.name, "Zest Extra Trees")

    def test_data_none_mengosongkan_model(self):
        self.send_signal(self.widget.Inputs.data, IRIS)
        self.assertIsNotNone(self.model())
        self.send_signal(self.widget.Inputs.data, None)
        self.assertIsNone(self.model())
        self.assertIsNotNone(self.learner())

    def test_kelas_kontinu_ditolak_sebelum_fit(self):
        """Pesan dari incompatibility_reason adaptor, ditampilkan OWBaseLearner."""
        self.send_signal(self.widget.Inputs.data, Table("housing"))
        self.assertTrue(self.widget.Error.data_error.is_shown())
        self.assertIn("kelas diskret", str(self.widget.Error.data_error))
        self.assertIsNone(self.model())

    # --- Exception adaptor -> Error widget -----------------------------------------

    def assert_only_error(self, data, name, text, preprocessor=None):
        """Hanya Error `name` yang aktif dengan teks persis dan Model None; lalu iris
        menghapusnya. [:] membuat Msg tanpa placeholder jadi str biasa."""
        w = self.create_widget(OWZestExtraTrees, stored_settings={"n_trees": 3})
        if preprocessor is not None:
            self.send_signal(w.Inputs.preprocessor, preprocessor, widget=w)
        self.send_signal(w.Inputs.data, IRIS, widget=w)
        self.assertIsNotNone(self.get_output(w.Outputs.model, widget=w))

        self.send_signal(w.Inputs.data, data, widget=w)
        self.assertEqual([str(m)[:] for m in w.Error.active], [text])
        self.assertTrue(getattr(w.Error, name).is_shown())
        self.assertIsNone(self.get_output(w.Outputs.model, widget=w))

        self.send_signal(w.Inputs.data, IRIS, widget=w)
        self.assertEqual(list(w.Error.active), [])
        self.assertIsNotNone(self.get_output(w.Outputs.model, widget=w))

    def test_atribut_diskret_tampil_sebagai_error(self):
        self.assert_only_error(
            load_table("heart_disease"), "discrete_attributes",
            "Masih ada atribut diskret setelah preprocessing. Zest Extra Trees "
            "hanya menerima atribut kontinu; tambahkan Continuize.",
            preprocessor=PreprocessorList([RemoveNaNColumns()]))

    def test_nilai_hilang_tampil_sebagai_error(self):
        self.assert_only_error(
            load_table("heart_disease"), "missing_values",
            "Masih ada nilai hilang setelah preprocessing; tambahkan Impute.",
            preprocessor=PreprocessorList([Continuize()]))

    def test_kelas_hilang_tampil_sebagai_error(self):
        Y = IRIS.Y.copy()
        Y[0] = np.nan
        self.assert_only_error(
            _with(IRIS, Y=Y), "missing_class",
            "Ada baris tanpa nilai kelas setelah preprocessing.",
            preprocessor=NO_PREPROCESSING)

    def test_bobot_tidak_valid_tampil_sebagai_error(self):
        W = np.ones(len(IRIS))
        W[0] = -1
        self.assert_only_error(
            _with(IRIS, W=W), "invalid_weights",
            "Bobot baris harus >= 0 dan hingga, dan tidak boleh nol semua.")

    def test_tanpa_atribut_terpakai_tampil_sebagai_error(self):
        """Semua kolom NaN: RemoveNaNColumns membuang semuanya."""
        X = np.full(IRIS.X.shape, np.nan)
        self.assert_only_error(
            _with(IRIS, X=X), "no_usable_attributes",
            "Tidak ada atribut yang bisa dipakai setelah preprocessing.")

    def test_data_sparse_tampil_sebagai_error(self):
        """X masuk dense, tetapi menjadi sparse di Continuize."""
        self.assert_only_error(
            sparse_flagged(IRIS), "sparse_data",
            "Data sparse belum didukung Zest Extra Trees. Ubah dulu ke data dense.")

    def test_x_sparse_ditolak_sebelum_fit(self):
        """X sudah sparse: OWBaseLearner menolak karena supports_sparse = False."""
        self.send_signal(self.widget.Inputs.data, IRIS.to_sparse())
        self.assertTrue(self.widget.Error.sparse_not_supported.is_shown())
        self.assertIsNone(self.model())

    def test_tiap_exception_adaptor_punya_error_sendiri(self):
        """Pemetaan kelas exception -> Msg, termasuk urutan: kelas khusus dulu."""
        cases = [(DiscreteAttributesError, "discrete_attributes"),
                 (MissingValuesError, "missing_values"),
                 (MissingClassError, "missing_class"),
                 (InvalidWeightsError, "invalid_weights"),
                 (NoUsableAttributesError, "no_usable_attributes"),
                 (SparseDataError, "sparse_data")]
        w = self.widget
        for exc, name in cases:
            with self.subTest(exc=exc.__name__):
                with patch.object(ZestExtraTreesLearner, "fit_storage",
                                  side_effect=exc("x")):
                    self.send_signal(w.Inputs.data, IRIS)
                self.assertEqual([m for m in w.Error.active],
                                 [getattr(w.Error, name)])
                self.assertIsNone(self.model())

    def test_value_error_lain_tampil_sebagai_fitting_failed(self):
        """Exception lain tetap ditangani OWBaseLearner seperti widget learner Orange:
        pesan "Fitting failed" dengan teks aslinya."""
        w = self.widget
        for exc in (ValueError("nilai aneh"), KeyError("bug")):
            with self.subTest(exc=repr(exc)):
                with patch.object(ZestExtraTreesLearner, "fit_storage",
                                  side_effect=exc):
                    self.send_signal(w.Inputs.data, IRIS)
                self.assertEqual(list(w.Error.active), [w.Error.fitting_failed])
                self.assertIn(str(exc), str(w.Error.fitting_failed))
                self.assertIsNone(self.model())

    def test_laporan_memuat_parameter(self):
        self.send_signal(self.widget.Inputs.data, IRIS)
        params = dict(self.widget.get_learner_parameters())
        self.assertEqual(params["Number of trees"], 100)
        self.assertEqual(params["Attributes per split (K)"], "√p, rounded")
        self.widget.send_report()


def test_ikon_dan_kategori_dari_entry_point():
    """Jalur yang sama dengan canvas Orange (lihat test_owzestpca.py)."""
    eps = [ep for ep in entry_points(group="orange.widgets") if ep.name == "Zest"]
    registry = WidgetRegistry()
    WidgetDiscovery(registry).run(eps)

    widget = registry.widget(
        "orangecontrib.zest.widgets.owzestextratrees.OWZestExtraTrees")
    assert widget.name == "Zest Extra Trees"
    assert widget.category == "Zest"

    found = icon_loader.from_description(widget).find(widget.icon)
    assert found and Path(found).name == "ZestExtraTrees.svg"
    pca = registry.widget("orangecontrib.zest.widgets.owzestpca.OWZestPCA")
    assert Path(found).read_bytes() != Path(
        icon_loader.from_description(pca).find(pca.icon)).read_bytes()
    orange_rf_svg = Path(inspect.getfile(OWRandomForest)).parent / "icons" / "RandomForest.svg"
    assert Path(found).read_bytes() != orange_rf_svg.read_bytes()
