"""Widget Zest Extra Trees: membungkus ZestExtraTreesLearner
(orangecontrib/zest/extra_trees.py) di atas OWBaseLearner Orange, seperti widget
Random Forest (Orange/widgets/model/owrandomforest.py). Rancangan: ADR 0004."""
from AnyQt.QtCore import Qt
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.owlearnerwidget import OWBaseLearner
from Orange.widgets.widget import Msg

from orangecontrib.zest.extra_trees import (DiscreteAttributesError, InvalidWeightsError,
                                            MissingClassError, MissingValuesError,
                                            NoUsableAttributesError, SparseDataError,
                                            ZestExtraTreesLearner)

# Nilai score di learner -> label di GUI. Setting menyimpan kuncinya, bukan posisi di
# combo, supaya workflow tersimpan tidak berganti skor kalau urutan di sini berubah.
SCORES = {"paper": "Paper: 2I / (Hs + Hc)",
          "entropy": "Entropy (information gain)"}


class OWZestExtraTrees(OWBaseLearner):
    name = "Zest Extra Trees"
    description = (
        "Extra Trees (Geurts, Ernst, Wehenkel 2006) dengan pohon NumPy murni "
        "(zestcore). Hanya klasifikasi."
    )
    keywords = "extra trees, extremely randomized trees, zest"
    icon = "icons/ZestExtraTrees.svg"

    LEARNER = ZestExtraTreesLearner
    supports_sparse = False  # X sparse ditolak sebelum fit (Error.sparse_not_supported)

    # Default = default ZestExtraTreesLearner (Geurts 2006)
    n_trees = Setting(100)
    use_K = Setting(False)  # False: K = √p dibulatkan, dihitung learner
    K = Setting(2)
    n_min = Setting(2)
    score = Setting("paper")

    class Error(OWBaseLearner.Error):
        discrete_attributes = Msg(
            "Masih ada atribut diskret setelah preprocessing. Zest Extra Trees "
            "hanya menerima atribut kontinu; tambahkan Continuize.")
        missing_values = Msg(
            "Masih ada nilai hilang setelah preprocessing; tambahkan Impute.")
        missing_class = Msg("Ada baris tanpa nilai kelas setelah preprocessing.")
        invalid_weights = Msg(
            "Bobot baris harus >= 0 dan hingga, dan tidak boleh nol semua.")
        no_usable_attributes = Msg(
            "Tidak ada atribut yang bisa dipakai setelah preprocessing.")
        sparse_data = Msg(
            "Data sparse belum didukung Zest Extra Trees. Ubah dulu ke data dense.")

    def add_main_layout(self):
        box = gui.vBox(self.controlArea, "Parameters")
        gui.spin(box, self, "n_trees", 1, 10000, label="Number of trees:",
                 controlWidth=80, alignment=Qt.AlignRight,
                 callback=self.settings_changed)
        gui.spin(box, self, "K", 1, 1000, label="Attributes per split (K):",
                 controlWidth=80, alignment=Qt.AlignRight,
                 checked="use_K", checkCallback=self.settings_changed,
                 callback=self.settings_changed,
                 tooltip="Unchecked: K = √p, rounded to the nearest integer.")
        gui.spin(box, self, "n_min", 2, 1000, label="Do not split subsets smaller than:",
                 controlWidth=80, alignment=Qt.AlignRight,
                 callback=self.settings_changed)
        # Combo bekerja dengan indeks; score_index bukan Setting, hanya cermin score.
        self.score_index = list(SCORES).index(self.score)
        gui.comboBox(box, self, "score_index", label="Split score:",
                     items=list(SCORES.values()),
                     orientation=Qt.Horizontal, callback=self._score_changed)

    def _score_changed(self):
        self.score = list(SCORES)[self.score_index]
        self.settings_changed()

    def _learner_K(self):
        """K untuk learner: None berarti learner menghitung √p dibulatkan."""
        return self.K if self.use_K else None

    def create_learner(self):
        return self.LEARNER(n_trees=self.n_trees, K=self._learner_K(),
                            n_min=self.n_min, score=self.score,
                            preprocessors=self.preprocessors)

    def get_learner_parameters(self):
        K = self._learner_K()
        return (("Number of trees", self.n_trees),
                ("Attributes per split (K)", "√p, rounded" if K is None else K),
                ("Do not split subsets smaller than", self.n_min),
                ("Split score", SCORES[self.score]))

    def show_fitting_failed(self, exc):
        """Exception bertipe dari adaptor jadi Error sendiri. Exception lain tetap ke
        Error.fitting_failed bawaan OWBaseLearner (update_model menangkap semua
        exception, seperti widget learner Orange lainnya)."""
        errors = {DiscreteAttributesError: self.Error.discrete_attributes,
                  MissingValuesError: self.Error.missing_values,
                  MissingClassError: self.Error.missing_class,
                  InvalidWeightsError: self.Error.invalid_weights,
                  NoUsableAttributesError: self.Error.no_usable_attributes,
                  SparseDataError: self.Error.sparse_data}
        for msg in errors.values():
            msg.clear()
        for cls, msg in errors.items():
            if isinstance(exc, cls):
                self.Error.fitting_failed.clear()
                msg()
                return
        super().show_fitting_failed(exc)


if __name__ == "__main__":  # pragma: no cover
    from Orange.data import Table
    from Orange.widgets.utils.widgetpreview import WidgetPreview
    WidgetPreview(OWZestExtraTrees).run(Table("iris"))
