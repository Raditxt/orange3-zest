"""Zest Extra Trees widget: wraps ZestExtraTreesLearner
(orangecontrib/zest/extra_trees.py) on top of Orange's OWBaseLearner, like the Random
Forest widget (Orange/widgets/model/owrandomforest.py). Design: ADR 0004."""
from AnyQt.QtCore import Qt
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.owlearnerwidget import OWBaseLearner
from Orange.widgets.widget import Msg

from orangecontrib.zest.extra_trees import (DiscreteAttributesError, InvalidWeightsError,
                                            MissingClassError, MissingValuesError,
                                            NoUsableAttributesError, SparseDataError,
                                            ZestExtraTreesLearner)

# Learner score value -> GUI label. The setting stores the key instead of the combo
# position, so a saved workflow keeps its score if the order here changes.
SCORES = {"paper": "Paper: 2I / (Hs + Hc)",
          "entropy": "Entropy (information gain)"}


class OWZestExtraTrees(OWBaseLearner):
    name = "Zest Extra Trees"
    description = (
        "Extra Trees (Geurts, Ernst, Wehenkel 2006) with pure NumPy trees "
        "(zestcore). Classification only."
    )
    keywords = "extra trees, extremely randomized trees, zest"
    icon = "icons/ZestExtraTrees.svg"

    LEARNER = ZestExtraTreesLearner
    supports_sparse = False  # sparse X is rejected before fit (Error.sparse_not_supported)

    # Defaults = ZestExtraTreesLearner defaults (Geurts 2006)
    n_trees = Setting(100)
    use_K = Setting(False)  # False: K = √p rounded, computed by the learner
    K = Setting(2)
    n_min = Setting(2)
    score = Setting("paper")

    class Error(OWBaseLearner.Error):
        discrete_attributes = Msg(
            "Discrete attributes remain after preprocessing. Zest Extra Trees "
            "accepts only continuous attributes; add Continuize.")
        missing_values = Msg(
            "Missing values remain after preprocessing; add Impute.")
        missing_class = Msg("Some rows have no class value after preprocessing.")
        invalid_weights = Msg(
            "Row weights must be >= 0 and finite, and not all zero.")
        no_usable_attributes = Msg(
            "No usable attributes after preprocessing.")
        sparse_data = Msg(
            "Zest Extra Trees does not support sparse data yet. Convert it to dense "
            "data first.")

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
        # The combo works with indices. score_index is not a Setting; it only mirrors score.
        self.score_index = list(SCORES).index(self.score)
        gui.comboBox(box, self, "score_index", label="Split score:",
                     items=list(SCORES.values()),
                     orientation=Qt.Horizontal, callback=self._score_changed)

    def _score_changed(self):
        self.score = list(SCORES)[self.score_index]
        self.settings_changed()

    def _learner_K(self):
        """K for the learner: None means the learner computes √p rounded."""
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
        """Each typed exception from the adapter gets its own Error. Other exceptions
        still go to OWBaseLearner's built-in Error.fitting_failed (update_model catches
        every exception, as in Orange's other learner widgets)."""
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
