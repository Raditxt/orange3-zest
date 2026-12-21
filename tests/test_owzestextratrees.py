"""OWZestExtraTrees widget: a thin wrapper around ZestExtraTreesLearner (ADR 0004).

The widget adds no algorithm. Checked: settings reach the learner, the output model
equals calling the adapter directly, each adapter exception shows as its own Error and
clears the Model output, and the icon and category are found through the entry point
as in the Orange canvas.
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
# As in the adapter tests: predictions are compared on rows not used for training.
TRAIN, TEST = IRIS[::2], IRIS[1::2]
# An empty preprocessor from the Preprocess widget: replaces the learner defaults.
NO_PREPROCESSING = PreprocessorList([])


def _with(table, *, X=None, Y=None, W=None):
    """A copy of table with X, Y, or W replaced."""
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

    def test_defaults_equal_learner_defaults(self):
        """With no settings changed, the widget's learner = ZestExtraTreesLearner()."""
        got, ref = self.learner(), ZestExtraTreesLearner()
        self.assertIsInstance(got, ZestExtraTreesLearner)
        for attr in ("n_trees", "K", "n_min", "score", "random_state"):
            with self.subTest(attr=attr):
                self.assertEqual(getattr(got, attr), getattr(ref, attr))
        self.assertEqual(got.name, "Zest Extra Trees")

    def test_controls_change_learner_parameters(self):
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

    def test_score_setting_stored_as_key(self):
        """A saved workflow holds "entropy" instead of the combo position."""
        w = self.create_widget(OWZestExtraTrees, stored_settings={"score": "entropy"})
        self.assertEqual(w.controls.score_index.currentIndex(), 1)
        self.assertEqual(self.get_output(w.Outputs.learner, widget=w).score, "entropy")
        self.assertEqual(w.settingsHandler.pack_data(w)["score"], "entropy")

    def test_preprocessor_input_passed_to_learner(self):
        self.send_signal(self.widget.Inputs.preprocessor, NO_PREPROCESSING)
        self.assertEqual(self.learner().preprocessors, (NO_PREPROCESSING,))
        self.assertTrue(self.widget.Information.ignored_preprocessors.is_shown())

    # --- Model --------------------------------------------------------------------

    def test_model_equals_direct_adapter(self):
        settings = {"n_trees": 10, "use_K": True, "K": 3, "n_min": 4, "score": "entropy"}
        w = self.create_widget(OWZestExtraTrees, stored_settings=settings)
        self.send_signal(w.Inputs.data, TRAIN, widget=w)
        model = self.get_output(w.Outputs.model, widget=w)

        ref = ZestExtraTreesLearner(n_trees=10, K=3, n_min=4, score="entropy")(TRAIN)
        got_p, ref_p = model(TEST, model.Probs), ref(TEST, ref.Probs)
        np.testing.assert_array_equal(got_p, ref_p)
        self.assertEqual(model.name, "Zest Extra Trees")

    def test_data_none_clears_model(self):
        self.send_signal(self.widget.Inputs.data, IRIS)
        self.assertIsNotNone(self.model())
        self.send_signal(self.widget.Inputs.data, None)
        self.assertIsNone(self.model())
        self.assertIsNotNone(self.learner())

    def test_continuous_class_rejected_before_fit(self):
        """The message comes from the adapter's incompatibility_reason, shown by
        OWBaseLearner."""
        self.send_signal(self.widget.Inputs.data, Table("housing"))
        self.assertTrue(self.widget.Error.data_error.is_shown())
        self.assertIn("discrete class", str(self.widget.Error.data_error))
        self.assertIsNone(self.model())

    # --- Adapter exception -> widget Error -----------------------------------------

    def assert_only_error(self, data, name, text, preprocessor=None):
        """Only Error `name` is active, with the exact text, and Model is None; then
        iris clears it. [:] turns a Msg without placeholders into a plain str."""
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

    def test_discrete_attributes_shown_as_error(self):
        self.assert_only_error(
            load_table("heart_disease"), "discrete_attributes",
            "Discrete attributes remain after preprocessing. Zest Extra Trees "
            "accepts only continuous attributes; add Continuize.",
            preprocessor=PreprocessorList([RemoveNaNColumns()]))

    def test_missing_values_shown_as_error(self):
        self.assert_only_error(
            load_table("heart_disease"), "missing_values",
            "Missing values remain after preprocessing; add Impute.",
            preprocessor=PreprocessorList([Continuize()]))

    def test_missing_class_shown_as_error(self):
        Y = IRIS.Y.copy()
        Y[0] = np.nan
        self.assert_only_error(
            _with(IRIS, Y=Y), "missing_class",
            "Some rows have no class value after preprocessing.",
            preprocessor=NO_PREPROCESSING)

    def test_invalid_weights_shown_as_error(self):
        W = np.ones(len(IRIS))
        W[0] = -1
        self.assert_only_error(
            _with(IRIS, W=W), "invalid_weights",
            "Row weights must be >= 0 and finite, and not all zero.")

    def test_no_usable_attributes_shown_as_error(self):
        """All columns NaN: RemoveNaNColumns drops all of them."""
        X = np.full(IRIS.X.shape, np.nan)
        self.assert_only_error(
            _with(IRIS, X=X), "no_usable_attributes",
            "No usable attributes after preprocessing.")

    def test_sparse_data_shown_as_error(self):
        """X comes in dense but becomes sparse in Continuize."""
        self.assert_only_error(
            sparse_flagged(IRIS), "sparse_data",
            "Zest Extra Trees does not support sparse data yet. Convert it to dense "
            "data first.")

    def test_sparse_x_rejected_before_fit(self):
        """X is already sparse: OWBaseLearner rejects it because supports_sparse = False."""
        self.send_signal(self.widget.Inputs.data, IRIS.to_sparse())
        self.assertTrue(self.widget.Error.sparse_not_supported.is_shown())
        self.assertIsNone(self.model())

    def test_each_adapter_exception_has_own_error(self):
        """Mapping of exception class -> Msg, including the order: specific classes first."""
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

    def test_other_value_error_shown_as_fitting_failed(self):
        """Other exceptions are still handled by OWBaseLearner as in Orange's learner
        widgets: the "Fitting failed" message with the original text."""
        w = self.widget
        for exc in (ValueError("odd value"), KeyError("bug")):
            with self.subTest(exc=repr(exc)):
                with patch.object(ZestExtraTreesLearner, "fit_storage",
                                  side_effect=exc):
                    self.send_signal(w.Inputs.data, IRIS)
                self.assertEqual(list(w.Error.active), [w.Error.fitting_failed])
                self.assertIn(str(exc), str(w.Error.fitting_failed))
                self.assertIsNone(self.model())

    def test_report_includes_parameters(self):
        self.send_signal(self.widget.Inputs.data, IRIS)
        params = dict(self.widget.get_learner_parameters())
        self.assertEqual(params["Number of trees"], 100)
        self.assertEqual(params["Attributes per split (K)"], "√p, rounded")
        self.widget.send_report()


def test_icon_and_category_from_entry_point():
    """The same path as the Orange canvas (see test_owzestpca.py)."""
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
