"""Zest PCA widget: wraps ZestPCA (orangecontrib/zest/pca.py). Outputs are built as
in OWPCA (Orange/widgets/unsupervised/owpca.py:316-355). Design:
docs/orange-pca-internals.md, "OWZestPCA design"."""
import warnings

import numpy as np
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.data.util import get_unique_names
from Orange.preprocess import Normalize
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.unsupervised.owpca import MAX_COMPONENTS
from Orange.widgets.widget import Input, Msg, Output, OWWidget

from orangecontrib.zest.pca import (
    NoUsableAttributesError, ShapeWarning, SparseDataError, ZestPCA)


class OWZestPCA(OWWidget):
    name = "Zest PCA"
    description = (
        "Pure NumPy PCA (zestcore). Results are identical to Orange's PCA widget "
        "within the spec tolerance, for X processed by Orange preprocessors."
    )
    keywords = "pca, principal component analysis, zest"
    icon = "icons/ZestPCA.svg"

    class Inputs:
        data = Input("Data", Table)

    class Outputs:
        transformed_data = Output("Transformed Data", Table)
        components = Output("Components", Table, dynamic=False)

    ncomponents = Setting(2)
    normalize = Setting(True)

    want_main_area = False

    class Warning(OWWidget.Warning):
        shape_outside_spec = Msg("{}")  # ShapeWarning text from zestcore
        trivial_components = Msg(
            "All components of the PCA are trivial (explain 0 variance). "
            "Input data is constant (or near constant).")

    class Error(OWWidget.Error):
        no_attributes = Msg("Data has no attributes. PCA needs at least 1 attribute.")
        too_few_rows = Msg("PCA needs at least 2 rows; this data has {n}.")
        sparse_data = Msg(
            "Zest PCA does not support sparse data yet. Convert it to dense data first.")
        no_usable_attributes = Msg(
            "No usable attributes after preprocessing "
            "(all columns empty, discrete with fewer than 2 values, or "
            "values too large).")
        not_converged = Msg(
            "PCA computation failed (eigenvalues did not converge). "
            "Check for very large values.")
        value_too_large = Msg(
            "Data values are too large to compute. Scale the data down.")
        fit_failed = Msg("PCA could not be computed. Details: {}")

    def __init__(self):
        super().__init__()
        self.data = None
        self._model = None        # ZestPCAModel from the last fit
        self._transformed = None  # model(data), all components

        box = gui.widgetBox(self.controlArea, "Components Selection")
        gui.spin(box, self, "ncomponents", 1, MAX_COMPONENTS,
                 label="Components:", callback=self.commit)
        gui.checkBox(self.controlArea, self, "normalize", "Normalize variables",
                     callback=self.fit)

    @Inputs.data
    def set_data(self, data):
        self.data = data
        self.fit()

    def fit(self):
        """Refit (data or normalize changed), then send the outputs."""
        self._model = self._transformed = None
        self.Warning.shape_outside_spec.clear()
        self.Warning.trivial_components.clear()
        self.Error.clear()
        if self.data is None or not self._check_data():
            self.clear_outputs()
            return
        preprocessors = list(ZestPCA.preprocessors)
        if self.normalize:
            preprocessors.append(Normalize(center=False))  # owpca.py:281-282
        model = transformed = None
        # catch_warnings changes global state, which is why fit runs synchronously
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ShapeWarning)
            try:
                fitted = ZestPCA(n_components=MAX_COMPONENTS,
                                 preprocessors=preprocessors)(self.data)
                # Scores through compute_value, the same path as OWPCA (owpca.py:321)
                transformed = fitted(self.data)
                model = fitted  # last: set only if the projection also succeeded
            # ValueError last: NoUsableAttributesError, SparseDataError,
            # and LinAlgError are its subclasses
            except NoUsableAttributesError:
                self.Error.no_usable_attributes()
            except SparseDataError:
                self.Error.sparse_data()
            except np.linalg.LinAlgError:
                self.Error.not_converged()
            except OverflowError:
                self.Error.value_too_large()
            except ValueError as err:
                self.Error.fit_failed(str(err))
        self._show_warnings(caught)
        # Before _limit_components: constant data must not cut the setting
        if model is not None and not self._has_finite_ratio(model):
            self.Warning.trivial_components()
            model = transformed = None
        if model is None:  # no result, so nothing to call approximate
            self.Warning.shape_outside_spec.clear()
        self._model, self._transformed = model, transformed
        if model is not None:
            self._limit_components(len(model.components_))
        self.commit()

    def _check_data(self):
        """Data conditions that can be checked before fit; False if an Error is shown."""
        if not self.data.domain.attributes:
            self.Error.no_attributes()
        elif len(self.data) < 2:
            self.Error.too_few_rows(n=len(self.data))
        else:
            return True
        return False

    @staticmethod
    def _has_finite_ratio(model):
        """The same condition as OWPCA (on_done): the last cumulative ratio is finite.
        Constant data gives 0/0 = nan."""
        return np.isfinite(np.cumsum(model.explained_variance_ratio_)[-1])

    def _limit_components(self, k):
        """Limit the spin to 1..k as OWPCA does (on_done, components_spin.setRange);
        the setting is cut too. The setting is lowered first; otherwise setMaximum
        moves the spin value and triggers an extra commit."""
        self.ncomponents = min(self.ncomponents, k)
        self.controls.ncomponents.setMaximum(k)

    def _show_warnings(self, caught):
        """ShapeWarning becomes a widget Msg; other warnings are re-emitted as they are."""
        for w in caught:
            if issubclass(w.category, ShapeWarning):
                self.Warning.shape_outside_spec(str(w.message))
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

    def clear_outputs(self):
        self.Outputs.transformed_data.send(None)
        self.Outputs.components.send(None)

    def commit(self):
        """Slice the fit result to ncomponents, without refitting (owpca.py:316-355)."""
        if self._model is None:  # spin changed while there is no fit result
            self.clear_outputs()
            return
        k = self.ncomponents
        ratio = self._model.explained_variance_ratio_[:k]

        attrs = self._transformed.domain.attributes[:k]
        for var, r in zip(attrs, ratio):
            var.attributes["variance"] = round(r, 6)
        domain = Domain(attrs, self.data.domain.class_vars, self.data.domain.metas)
        transformed = self._transformed.from_table(domain, self._transformed)

        # compute_value=lambda: Components are not recomputed from other data
        proposed = [a.name for a in self._model.orig_domain.attributes]
        meta_vars = [StringVariable(get_unique_names(proposed, "components")),
                     ContinuousVariable(get_unique_names(proposed, "variance"))]
        metas = np.column_stack(
            [np.array([f"PC{i + 1}" for i in range(len(ratio))], dtype=object),
             ratio.astype(object)])
        dom = Domain([ContinuousVariable(name, compute_value=lambda _: None)
                      for name in proposed], metas=meta_vars)
        components = Table(dom, self._model.components_[:k], metas=metas)
        components.name = "components"

        self.Outputs.transformed_data.send(transformed)
        self.Outputs.components.send(components)
