"""OWZestPCA widget vs OWPCA (design in docs/orange-pca-internals.md).

Reference: Orange 3.40.0's PCA widget with the same settings. Components and scores
are compared with compare() (tie/sign and null-space rules, spec tolerance rtol=1e-5
atol=1e-8); the variance ratio with compare_variance().
"""
import ast
from contextlib import nullcontext
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import patch

import numpy as np
from Orange.data import DiscreteVariable, Domain, Table
from Orange.widgets.unsupervised import owpca
from Orange.widgets.unsupervised.owpca import OWPCA
from orangecanvas.registry import WidgetRegistry
from orangecanvas.resources import icon_loader
from orangewidget.tests.base import WidgetTest
from orangewidget.workflow.discovery import WidgetDiscovery
from scipy.sparse import csr_matrix

from datasets import sparse_flagged
from pca_compare import compare, compare_variance, zero_variance_count
from orangecontrib.zest.pca import ZestPCA, ZestPCAModel
from orangecontrib.zest.widgets import owzestpca
from orangecontrib.zest.widgets.owzestpca import OWZestPCA


def names(domain):
    """(attributes, class, metas) as names."""
    return tuple([v.name for v in part]
                 for part in (domain.attributes, domain.class_vars, domain.metas))


def constant_table(value):
    """Constant 100x3: n >= 10p, so it stays in the claimed shape (ADR 0001)."""
    return Table.from_numpy(None, np.full((100, 3), value))


class TestOWZestPCA(WidgetTest):
    def setUp(self):
        # self.widget enables WidgetTest's built-in checks (minimum size, image
        # export, Msg base classes)
        self.widget = self.create_widget(OWZestPCA)

    def run_owpca(self, data, settings):
        ref = self.create_widget(OWPCA, stored_settings=settings)
        self.send_signal(ref.Inputs.data, data, widget=ref)
        self.wait_until_finished(widget=ref)
        return (self.get_output(ref.Outputs.transformed_data, widget=ref),
                self.get_output(ref.Outputs.components, widget=ref))

    def run_zest(self, data, settings):
        got = self.create_widget(OWZestPCA, stored_settings=settings)
        self.send_signal(got.Inputs.data, data, widget=got)
        return (self.get_output(got.Outputs.transformed_data, widget=got),
                self.get_output(got.Outputs.components, widget=got))

    def test_iris_output_equals_owpca(self):
        data = Table("iris")
        n_null = zero_variance_count(data)
        for settings in ({"ncomponents": 2, "normalize": True},
                         {"ncomponents": 4, "normalize": False}):
            with self.subTest(**settings):
                ref_t, ref_c = self.run_owpca(data, settings)
                got_t, got_c = self.run_zest(data, settings)

                # Structure: PC names, original class/metas, "variance" per PC, Components
                # columns (names only: Variable.__eq__ also compares compute_value)
                self.assertEqual(names(got_t.domain), names(ref_t.domain))
                self.assertEqual(
                    [a.attributes["variance"] for a in got_t.domain.attributes],
                    [a.attributes["variance"] for a in ref_t.domain.attributes])
                self.assertEqual(names(got_c.domain), names(ref_c.domain))
                self.assertEqual(list(got_c.metas[:, 0]), list(ref_c.metas[:, 0]))

                rows = compare(ref_c.X, ref_t.X, got_c.X, got_t.X, n_null)
                rows += compare_variance(ref_c.metas[:, 1].astype(float),
                                         got_c.metas[:, 1].astype(float), n_null)
                self.assertEqual([r for r in rows if not r["allclose"]], [])

    def test_component_limit_equals_owpca(self):
        """The spin's upper limit (what the user sees) = OWPCA's MAX_COMPONENTS."""
        self.assertEqual(self.widget.controls.ncomponents.maximum(), owpca.MAX_COMPONENTS)

    @staticmethod
    def count_fits():
        """Count ZestPCA.fit calls without changing the result. autospec=True so self is
        passed on; patch.object(..., wraps=...) alone does not bind self."""
        return patch.object(ZestPCA, "fit", autospec=True, wraps=ZestPCA.fit)

    def assert_outputs_match(self, got, ref, data):
        (got_t, got_c), (ref_t, ref_c) = got, ref
        self.assertEqual(names(got_t.domain), names(ref_t.domain))
        n_null = zero_variance_count(data)
        rows = compare(ref_c.X, ref_t.X, got_c.X, got_t.X, n_null)
        rows += compare_variance(ref_c.metas[:, 1].astype(float),
                                 got_c.metas[:, 1].astype(float), n_null)
        self.assertEqual([r for r in rows if not r["allclose"]], [])

    def test_changing_ncomponents_does_not_refit(self):
        w, data = self.widget, Table("iris")
        self.send_signal(w.Inputs.data, data)
        for k in (3, 1):
            with self.subTest(k=k):
                with self.count_fits() as fit:
                    w.controls.ncomponents.setValue(k)
                self.assertEqual(fit.call_count, 0)
                got = (self.get_output(w.Outputs.transformed_data),
                       self.get_output(w.Outputs.components))
                self.assertEqual(len(got[0].domain.attributes), k)
                ref = self.run_owpca(data, {"ncomponents": k, "normalize": True})
                self.assert_outputs_match(got, ref, data)

    def test_toggle_normalize_refits(self):
        w, data = self.widget, Table("iris")
        self.send_signal(w.Inputs.data, data)
        for normalize in (False, True):
            with self.subTest(normalize=normalize):
                with self.count_fits() as fit:
                    w.controls.normalize.click()
                self.assertEqual(w.normalize, normalize)
                self.assertEqual(fit.call_count, 1)
                got = (self.get_output(w.Outputs.transformed_data),
                       self.get_output(w.Outputs.components))
                ref = self.run_owpca(data, {"ncomponents": 2, "normalize": normalize})
                self.assert_outputs_match(got, ref, data)

    def assert_only_error(self, data, name, text, settings=None):
        """Only Error `name` is active, with the exact text, and the outputs are empty;
        then iris clears it. [:]: see test_constant_data_warning_text."""
        w = self.create_widget(OWZestPCA, stored_settings=settings)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.assertEqual([str(m)[:] for m in w.Error.active], [text])
        self.assertTrue(getattr(w.Error, name).is_shown())
        self.assertIsNone(self.get_output(w.Outputs.transformed_data, widget=w))
        self.assertIsNone(self.get_output(w.Outputs.components, widget=w))

        self.send_signal(w.Inputs.data, Table("iris"), widget=w)
        self.assertEqual(list(w.Error.active), [])
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data, widget=w))

    def assert_sequence_like_owpca(self, sequence):
        """Send a sequence of data to both widgets; the setting, the number of columns,
        and the spin's upper limit must match at every step (OWPCA on_done:
        components_spin.setRange). The lower limit differs on purpose: OWPCA 0 = "All",
        Zest 1."""
        settings = {"ncomponents": 10, "normalize": True}
        ref = self.create_widget(OWPCA, stored_settings=settings)
        got = self.create_widget(OWZestPCA, stored_settings=settings)
        for i, data in enumerate(sequence):
            with self.subTest(step=i):
                self.send_signal(ref.Inputs.data, data, widget=ref)
                self.wait_until_finished(widget=ref)
                self.send_signal(got.Inputs.data, data, widget=got)
                states = []
                for w in (ref, got):
                    out = self.get_output(w.Outputs.transformed_data, widget=w)
                    states.append((w.ncomponents, w.controls.ncomponents.value(),
                                   w.controls.ncomponents.maximum(),
                                   None if out is None else len(out.domain.attributes)))
                self.assertEqual(states[1], states[0])
                self.assertEqual(got.controls.ncomponents.minimum(), 1)

    def test_ncomponents_above_k_cut_like_owpca(self):
        """Setting 10: iris (k=4), heart (k=25) -> iris, then heart again. Once cut to
        4, the value 10 does not come back, as in OWPCA."""
        iris, heart = Table("iris"), Table("heart_disease")
        self.assert_sequence_like_owpca([iris])
        self.assert_sequence_like_owpca([heart, iris, heart])

    def test_spin_limit_unchanged_without_successful_fit(self):
        """None and a failed fit (n = 1) keep the last limit and setting."""
        iris, heart = Table("iris"), Table("heart_disease")
        for bad in (None, iris[:1]):
            self.assert_sequence_like_owpca([bad, iris, bad, heart])

    def test_constant_data_does_not_cut_setting(self):
        """Regression 2ee20db: a nan ratio (constant 3.0) must not lower the setting.
        OWPCA: 4, 4, 4."""
        self.assert_sequence_like_owpca(
            [Table("iris"), constant_table(3.0), Table("heart_disease")])

    def test_constant_data_shown_as_warning_like_owpca(self):
        """A nan ratio (0/0): OWPCA sends None and shows trivial_components. Then iris
        clears the warning and the outputs equal OWPCA's again."""
        iris = Table("iris")
        for value, normalize in ((3.0, False), (3.0, True), (0.1, True)):
            with self.subTest(value=value, normalize=normalize):
                settings = {"ncomponents": 2, "normalize": normalize}
                ref = self.create_widget(OWPCA, stored_settings=settings)
                got = self.create_widget(OWZestPCA, stored_settings=settings)
                for data, trivial in ((constant_table(value), True), (iris, False)):
                    self.send_signal(ref.Inputs.data, data, widget=ref)
                    self.wait_until_finished(widget=ref)
                    self.send_signal(got.Inputs.data, data, widget=got)
                    outputs = []
                    for w in (got, ref):
                        self.assertEqual(w.Warning.trivial_components.is_shown(), trivial)
                        out = (self.get_output(w.Outputs.transformed_data, widget=w),
                               self.get_output(w.Outputs.components, widget=w))
                        self.assertEqual([o is None for o in out], [trivial, trivial])
                        outputs.append(out)
                    self.assertEqual((got.ncomponents, got.controls.ncomponents.value()),
                                     (ref.ncomponents, ref.controls.ncomponents.value()))
                    self.assertEqual(got.controls.ncomponents.maximum(),
                                     ref.controls.ncomponents.maximum())
                self.assert_outputs_match(*outputs, iris)

    def test_constant_data_warning_text(self):
        self.send_signal(self.widget.Inputs.data, constant_table(3.0))
        # str() of a Msg without placeholders is still a Msg, and Msg.__eq__ = object
        # identity; the slice [:] gives a plain str so the text is compared
        self.assertEqual(
            str(self.widget.Warning.trivial_components)[:],
            "All components of the PCA are trivial (explain 0 variance). "
            "Input data is constant (or near constant).")

    def test_data_none_clears_constant_data_warning(self):
        w = self.widget
        self.send_signal(w.Inputs.data, constant_table(3.0))
        self.assertTrue(w.Warning.trivial_components.is_shown())
        self.send_signal(w.Inputs.data, None)
        self.assertFalse(w.Warning.trivial_components.is_shown())

    def test_cutting_ncomponents_sends_output_once(self):
        w = self.create_widget(OWZestPCA, stored_settings={"ncomponents": 10})
        with patch.object(w.Outputs.transformed_data, "send",
                          wraps=w.Outputs.transformed_data.send) as send:
            self.send_signal(w.Inputs.data, Table("iris"), widget=w)
        self.assertEqual(send.call_count, 1)

    def test_data_none_clears_outputs(self):
        w = self.widget
        self.send_signal(w.Inputs.data, Table("iris"))
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data))

        self.send_signal(w.Inputs.data, None)
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

    def test_shape_outside_spec_shown_as_warning(self):
        """heart_disease[:100]: 100x25 after Continuize, n < 10p (ADR 0001)."""
        w = self.widget
        self.send_signal(w.Inputs.data, Table("heart_disease")[:100])
        self.assertTrue(w.Warning.shape_outside_spec.is_shown())
        self.assertIn("100x25", str(w.Warning.shape_outside_spec))
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data))

        self.send_signal(w.Inputs.data, Table("iris"))
        self.assertFalse(w.Warning.shape_outside_spec.is_shown())

    def test_shape_outside_spec_hidden_without_result(self):
        """The text says the results are approximate, so it must not appear when there
        are none. Every table here has n < 10p; the two failures are simulated."""
        w = self.widget
        heart = Table("heart_disease")[:100]
        constant = Table.from_numpy(None, np.full((20, 3), 3.0))
        eigh_fails = patch("numpy.linalg.eigh", side_effect=np.linalg.LinAlgError("x"))
        projection_fails = patch.object(
            ZestPCAModel, "__call__", side_effect=ValueError("x"))
        for case, data, context, message in (
                ("eigh", heart, eigh_fails, w.Error.not_converged),
                ("projection", heart, projection_fails, w.Error.fit_failed),
                ("constant", constant, nullcontext(), w.Warning.trivial_components)):
            with self.subTest(case=case):
                with context:
                    self.send_signal(w.Inputs.data, data)
                self.assertTrue(message.is_shown())
                self.assertIsNone(self.get_output(w.Outputs.transformed_data))
                self.assertFalse(w.Warning.shape_outside_spec.is_shown())

    def test_fewer_than_two_rows_shown_as_error(self):
        for n in (0, 1):
            with self.subTest(n=n):
                self.assert_only_error(
                    Table("iris")[:n], "too_few_rows",
                    f"PCA needs at least 2 rows; this data has {n}.")

    def test_error_clears_previous_outputs(self):
        """iris[:1] after iris: the error is shown and the previous outputs are cleared."""
        w = self.widget
        iris = Table("iris")
        self.send_signal(w.Inputs.data, iris)
        self.send_signal(w.Inputs.data, iris[:1])
        self.assertTrue(w.Error.too_few_rows.is_shown())
        self.assertIn("at least 2 rows", str(w.Error.too_few_rows))
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

        self.send_signal(w.Inputs.data, iris)
        self.assertFalse(w.Error.too_few_rows.is_shown())
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data))

    def test_no_attributes_shown_as_error(self):
        """Only a class or only metas; n = 0 without attributes is still this case."""
        iris = Table("iris")
        for domain in (Domain([], iris.domain.class_var),
                       Domain([], metas=[iris.domain.class_var])):
            for rows in (150, 0):
                with self.subTest(domain=str(domain), rows=rows):
                    self.assert_only_error(
                        iris.transform(domain)[:rows], "no_attributes",
                        "Data has no attributes. PCA needs at least 1 attribute.")

    def test_sparse_data_shown_as_error(self):
        """OWPCA supports sparse data, Zest does not yet (README, Known limitations)."""
        for name in ("iris", "heart_disease"):
            with self.subTest(name=name):
                self.assert_only_error(
                    Table(name).to_sparse(), "sparse_data",
                    "Zest PCA does not support sparse data yet. Convert it to dense "
                    "data first.")

    def test_dense_flagged_sparse_shown_as_error(self):
        """X comes in dense but becomes sparse in Continuize."""
        for name in ("iris", "heart_disease"):
            for normalize in (True, False):
                with self.subTest(name=name, normalize=normalize):
                    self.assert_only_error(
                        sparse_flagged(Table(name)), "sparse_data",
                        "Zest PCA does not support sparse data yet. Convert it to dense "
                        "data first.",
                        {"normalize": normalize})

    def test_csr_without_sparse_flag_equals_owpca(self):
        """Continuize makes X dense because its attributes are not flagged sparse."""
        data = Table.from_numpy(None, csr_matrix(Table("iris").X))
        for normalize in (True, False):
            with self.subTest(normalize=normalize):
                settings = {"ncomponents": 4, "normalize": normalize}
                self.assert_outputs_match(self.run_zest(data, settings),
                                          self.run_owpca(data, settings), data)

    def test_sparse_single_row_shown_as_row_count_error(self):
        """Normalize raises a raw ValueError on a 1-row sparse table, before the sparse
        check in the adapter; the row count check before fit stops it."""
        self.assert_only_error(
            Table("iris").to_sparse()[:1], "too_few_rows",
            "PCA needs at least 2 rows; this data has 1.", {"normalize": True})

    def test_no_usable_columns_shown_as_error(self):
        one = DiscreteVariable("d", ("a",))
        none = DiscreteVariable("d", ())
        big = np.random.default_rng(0).normal(size=(100, 3)) * 1e308
        tables = {
            "discrete 1 value": Table.from_numpy(Domain([one]), np.zeros((100, 1))),
            "discrete 0 values": Table.from_numpy(Domain([none]), np.full((100, 1), np.nan)),
            "all NaN": Table.from_numpy(None, np.full((100, 3), np.nan)),
            "1e308": Table.from_numpy(None, big),
        }
        for name, data in tables.items():
            for normalize in (True, False):
                with self.subTest(name=name, normalize=normalize):
                    self.assert_only_error(
                        data, "no_usable_attributes",
                        "No usable attributes after preprocessing "
                        "(all columns empty, discrete with fewer than 2 values, or "
                        "values too large).", {"normalize": normalize})

    def test_eigen_not_converged_shown_as_error(self):
        """LinAlgError is simulated: whether real data triggers it depends on LAPACK."""
        w = self.widget
        with patch("numpy.linalg.eigh", side_effect=np.linalg.LinAlgError("x")):
            self.send_signal(w.Inputs.data, Table("iris"))
        self.assertEqual(
            [str(m)[:] for m in w.Error.active],
            ["PCA computation failed (eigenvalues did not converge). "
             "Check for very large values."])
        self.assertTrue(w.Error.not_converged.is_shown())
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

    def test_value_too_large_shown_as_error(self):
        """1e200 with Normalize ON: Normalize raises OverflowError (OWPCA too)."""
        big = np.random.default_rng(0).normal(size=(100, 3)) * 1e200
        self.assert_only_error(
            Table.from_numpy(None, big), "value_too_large",
            "Data values are too large to compute. Scale the data down.",
            {"normalize": True})

    def test_sparse_extreme_values_shown_as_value_too_large_error(self):
        """The overflow happens in preprocessing, before the sparse check in the adapter."""
        extreme = Table.from_numpy(None, np.array([[1e308] * 3, [-1e308] * 3]))
        for make_sparse in (Table.to_sparse, sparse_flagged):
            with self.subTest(make_sparse=make_sparse.__name__):
                self.assert_only_error(
                    make_sparse(extreme), "value_too_large",
                    "Data values are too large to compute. Scale the data down.",
                    {"normalize": True})

    def test_other_value_error_shown_with_original_text(self):
        """Text that looks like an sklearn message is still fit_failed: cases are not
        recognized by their text."""
        w = self.widget
        for text in ("Found array with 0 feature(s)", "value {odd}"):
            with self.subTest(text=text):
                with patch.object(ZestPCA, "fit", side_effect=ValueError(text)):
                    self.send_signal(w.Inputs.data, Table("iris"))
                self.assertEqual([str(m)[:] for m in w.Error.active],
                                 [f"PCA could not be computed. Details: {text}"])
                self.assertTrue(w.Error.fit_failed.is_shown())
                self.assertIsNone(self.get_output(w.Outputs.transformed_data))
                self.assertIsNone(self.get_output(w.Outputs.components))

    def test_other_exception_not_caught(self):
        """A program bug (as opposed to a data problem) must not be disguised as an
        Error."""
        with patch.object(ZestPCA, "fit", side_effect=KeyError("bug")):
            with self.assertRaises(KeyError):
                self.send_signal(self.widget.Inputs.data, Table("iris"))

    def test_failed_projection_clears_outputs(self):
        """Fit succeeds but model(data) fails: there must be no half-finished result."""
        w = self.widget
        self.send_signal(w.Inputs.data, Table("iris"))
        with patch.object(ZestPCAModel, "__call__", side_effect=ValueError("x")):
            self.send_signal(w.Inputs.data, Table("heart_disease"))
        self.assertTrue(w.Error.fit_failed.is_shown())
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))
        self.assertEqual(w.controls.ncomponents.maximum(), 4)

    def test_two_rows_accepted(self):
        """The too_few_rows limit: n = 2 is still computed."""
        self.send_signal(self.widget.Inputs.data, Table("iris")[:2])
        self.assertEqual(list(self.widget.Error.active), [])
        self.assertEqual(len(self.get_output(self.widget.Outputs.transformed_data)), 2)

    def test_spin_changed_before_data(self):
        """The commit() guard: with no fit result yet, the outputs stay None without a
        crash. commit() is called directly (= the spin callback): an exception inside a
        Qt callback aborts the pytest process instead of failing the test."""
        w = self.widget
        w.ncomponents = 3
        w.commit()
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

        self.send_signal(w.Inputs.data, Table("iris"))
        self.assertEqual(len(self.get_output(w.Outputs.transformed_data).domain.attributes), 3)

    def test_new_data_through_transformed_data_domain(self):
        """Apply Domain = data.transform(template.domain) (owtransform.py:27).
        Train on the even iris rows (75 >= 10p, covariance_eigh path), project the odd
        ones."""
        iris = Table("iris")
        train, test = iris[::2], iris[1::2]
        settings = {"ncomponents": 4, "normalize": True}
        ref_t, ref_c = self.run_owpca(train, settings)
        got_t, got_c = self.run_zest(train, settings)

        ref_new = test.transform(ref_t.domain).X
        got_new = test.transform(got_t.domain).X

        self.assertEqual(got_new.shape, (len(test), 4))
        rows = compare(ref_c.X, ref_new, got_c.X, got_new, zero_variance_count(train))
        self.assertEqual([r for r in rows if not r["allclose"]], [])


def test_widget_does_not_import_zestcore_directly():
    """The three-layer rule (ADR 0003): widget -> adapter -> zestcore."""
    for path in Path(owzestpca.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = [a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for a in node.names]
        modules += [node.module for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) and node.module]
        assert not [m for m in modules if m.split(".")[0] == "zestcore"], path.name


def test_icon_and_category_from_entry_point():
    """The same path as the Orange canvas: the orange.widgets entry point (installed
    package metadata, pyproject.toml) -> WidgetDiscovery -> icon_loader.find."""
    eps = [ep for ep in entry_points(group="orange.widgets") if ep.name == "Zest"]
    registry = WidgetRegistry()
    WidgetDiscovery(registry).run(eps)

    widget = registry.widget("orangecontrib.zest.widgets.owzestpca.OWZestPCA")
    category = registry.category("Zest")
    assert widget.name == "Zest PCA"
    assert widget.category == "Zest"

    widget_icon = icon_loader.from_description(widget).find(widget.icon)
    category_icon = icon_loader.from_description(category).find(category.icon)
    assert widget_icon and Path(widget_icon).suffix == ".svg"
    assert category_icon and Path(category_icon).suffix == ".svg"
    orange_pca_svg = Path(owpca.__file__).parent / "icons" / "PCA.svg"
    assert Path(widget_icon).read_bytes() != orange_pca_svg.read_bytes()
