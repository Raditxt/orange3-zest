"""Widget OWZestPCA vs OWPCA (T2a langkah 4b, rancangan di docs/orange-pca-internals.md).

Pembanding: widget PCA Orange 3.40.0 dengan setting yang sama. Komponen dan skor
dibandingkan dengan compare() (aturan seri/tanda dan ruang nol, toleransi spec
rtol=1e-5 atol=1e-8); rasio varians dengan compare_variance().
"""
import ast
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import patch

import numpy as np
from Orange.data import Domain, Table
from Orange.widgets.unsupervised import owpca
from Orange.widgets.unsupervised.owpca import OWPCA
from orangecanvas.registry import WidgetRegistry
from orangecanvas.resources import icon_loader
from orangewidget.tests.base import WidgetTest
from orangewidget.workflow.discovery import WidgetDiscovery

from pca_compare import compare, compare_variance, zero_variance_count
from orangecontrib.zest.pca import ZestPCA
from orangecontrib.zest.widgets import owzestpca
from orangecontrib.zest.widgets.owzestpca import OWZestPCA


def names(domain):
    """(atribut, kelas, meta) sebagai nama."""
    return tuple([v.name for v in part]
                 for part in (domain.attributes, domain.class_vars, domain.metas))


def constant_table(value):
    """100x3 konstan: n >= 10p, jadi tetap di bentuk yang diklaim (ADR 0001)."""
    return Table.from_numpy(None, np.full((100, 3), value))


class TestOWZestPCA(WidgetTest):
    def setUp(self):
        # self.widget mengaktifkan cek bawaan WidgetTest (ukuran minimum, ekspor
        # gambar, kelas dasar Msg)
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

    def test_output_iris_sama_dengan_owpca(self):
        data = Table("iris")
        n_null = zero_variance_count(data)
        for settings in ({"ncomponents": 2, "normalize": True},
                         {"ncomponents": 4, "normalize": False}):
            with self.subTest(**settings):
                ref_t, ref_c = self.run_owpca(data, settings)
                got_t, got_c = self.run_zest(data, settings)

                # Struktur: nama PC, kelas/meta asli, "variance" per PC, kolom Components
                # (nama saja: Variable.__eq__ ikut membandingkan compute_value)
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

    def test_batas_komponen_sama_dengan_owpca(self):
        """Batas atas spin (yang dilihat pengguna) = MAX_COMPONENTS milik OWPCA."""
        self.assertEqual(self.widget.controls.ncomponents.maximum(), owpca.MAX_COMPONENTS)

    @staticmethod
    def count_fits():
        """Hitung panggilan ZestPCA.fit tanpa mengubah hasilnya. autospec=True supaya
        self ikut diteruskan; patch.object(..., wraps=...) saja tidak mengikat self."""
        return patch.object(ZestPCA, "fit", autospec=True, wraps=ZestPCA.fit)

    def assert_outputs_match(self, got, ref, data):
        (got_t, got_c), (ref_t, ref_c) = got, ref
        self.assertEqual(names(got_t.domain), names(ref_t.domain))
        n_null = zero_variance_count(data)
        rows = compare(ref_c.X, ref_t.X, got_c.X, got_t.X, n_null)
        rows += compare_variance(ref_c.metas[:, 1].astype(float),
                                 got_c.metas[:, 1].astype(float), n_null)
        self.assertEqual([r for r in rows if not r["allclose"]], [])

    def test_ubah_jumlah_komponen_tidak_fit_ulang(self):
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

    def test_toggle_normalize_fit_ulang(self):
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

    def assert_sequence_like_owpca(self, sequence):
        """Kirim urutan data ke kedua widget; setting, jumlah kolom, dan batas atas
        spin harus sama di tiap langkah (OWPCA on_done: components_spin.setRange).
        Batas bawah sengaja beda: OWPCA 0 = "All", Zest 1."""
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

    def test_ncomponents_melebihi_k_dipotong_seperti_owpca(self):
        """Setting 10: iris (k=4), heart (k=25) -> iris, lalu heart lagi. Setelah
        dipotong ke 4, angka 10 tidak kembali, sama dengan OWPCA."""
        iris, heart = Table("iris"), Table("heart_disease")
        self.assert_sequence_like_owpca([iris])
        self.assert_sequence_like_owpca([heart, iris, heart])

    def test_batas_spin_tidak_berubah_tanpa_fit_berhasil(self):
        """None dan fit gagal (n = 1) membiarkan batas dan setting terakhir."""
        iris, heart = Table("iris"), Table("heart_disease")
        for bad in (None, iris[:1]):
            self.assert_sequence_like_owpca([bad, iris, bad, heart])

    def test_data_konstan_tidak_memotong_setting(self):
        """Regresi 2ee20db: rasio nan (konstan 3.0) tidak boleh menurunkan setting.
        OWPCA: 4, 4, 4."""
        self.assert_sequence_like_owpca(
            [Table("iris"), constant_table(3.0), Table("heart_disease")])

    def test_data_konstan_tampil_sebagai_warning_seperti_owpca(self):
        """Rasio nan (0/0): OWPCA mengirim None dan menampilkan trivial_components.
        Lalu iris menghapus warning dan output kembali sama dengan OWPCA."""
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

    def test_teks_warning_data_konstan(self):
        self.send_signal(self.widget.Inputs.data, constant_table(3.0))
        # str() atas Msg tanpa placeholder tetap Msg, dan Msg.__eq__ = identitas objek;
        # irisan [:] memberi str biasa supaya yang dibandingkan teksnya
        self.assertEqual(
            str(self.widget.Warning.trivial_components)[:],
            "Semua komponen PCA trivial (menjelaskan 0 varians). "
            "Data input konstan atau hampir konstan.")

    def test_data_none_menghapus_warning_data_konstan(self):
        w = self.widget
        self.send_signal(w.Inputs.data, constant_table(3.0))
        self.assertTrue(w.Warning.trivial_components.is_shown())
        self.send_signal(w.Inputs.data, None)
        self.assertFalse(w.Warning.trivial_components.is_shown())

    def test_pemotongan_ncomponents_mengirim_output_sekali(self):
        w = self.create_widget(OWZestPCA, stored_settings={"ncomponents": 10})
        with patch.object(w.Outputs.transformed_data, "send",
                          wraps=w.Outputs.transformed_data.send) as send:
            self.send_signal(w.Inputs.data, Table("iris"), widget=w)
        self.assertEqual(send.call_count, 1)

    def test_data_none_mengosongkan_output(self):
        w = self.widget
        self.send_signal(w.Inputs.data, Table("iris"))
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data))

        self.send_signal(w.Inputs.data, None)
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

    def test_bentuk_di_luar_spec_tampil_sebagai_warning(self):
        """heart_disease[:100]: 100x25 setelah Continuize, n < 10p (ADR 0001)."""
        w = self.widget
        self.send_signal(w.Inputs.data, Table("heart_disease")[:100])
        self.assertTrue(w.Warning.shape_outside_spec.is_shown())
        self.assertIn("100x25", str(w.Warning.shape_outside_spec))
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data))

        self.send_signal(w.Inputs.data, Table("iris"))
        self.assertFalse(w.Warning.shape_outside_spec.is_shown())

    def test_fit_gagal_tampil_sebagai_error(self):
        """iris[:1]: zestcore.pca menolak n < 2 dengan ValueError."""
        w = self.widget
        iris = Table("iris")
        self.send_signal(w.Inputs.data, iris)
        self.send_signal(w.Inputs.data, iris[:1])
        self.assertTrue(w.Error.fit_failed.is_shown())
        self.assertIn("minimal 2 baris", str(w.Error.fit_failed))
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

        self.send_signal(w.Inputs.data, iris)
        self.assertFalse(w.Error.fit_failed.is_shown())
        self.assertIsNotNone(self.get_output(w.Outputs.transformed_data))

    def test_tanpa_atribut_tampil_sebagai_error(self):
        """p = 0 (iris hanya kelas): SklImpute sklearn menolak X (150, 0) dengan
        ValueError, jadi tertangkap Error.fit_failed, bukan crash."""
        w = self.widget
        iris = Table("iris")
        self.send_signal(w.Inputs.data, iris.transform(Domain([], iris.domain.class_var)))
        self.assertTrue(w.Error.fit_failed.is_shown())
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

    def test_spin_diubah_sebelum_ada_data(self):
        """Penjaga commit(): belum ada hasil fit, output tetap None tanpa crash.
        commit() dipanggil langsung (= callback spin): exception di dalam callback Qt
        membuat proses pytest abort, bukan sekadar test merah."""
        w = self.widget
        w.ncomponents = 3
        w.commit()
        self.assertIsNone(self.get_output(w.Outputs.transformed_data))
        self.assertIsNone(self.get_output(w.Outputs.components))

        self.send_signal(w.Inputs.data, Table("iris"))
        self.assertEqual(len(self.get_output(w.Outputs.transformed_data).domain.attributes), 3)

    def test_data_baru_lewat_domain_transformed_data(self):
        """Apply Domain = data.transform(template.domain) (owtransform.py:27).
        Latih pada iris genap (75 >= 10p, jalur covariance_eigh), proyeksikan ganjil."""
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


def test_widget_tidak_mengimpor_zestcore_langsung():
    """Aturan tiga lapis (ADR 0003): widget -> adaptor -> zestcore."""
    for path in Path(owzestpca.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = [a.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for a in node.names]
        modules += [node.module for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom) and node.module]
        assert not [m for m in modules if m.split(".")[0] == "zestcore"], path.name


def test_ikon_dan_kategori_dari_entry_point():
    """Jalur yang sama dengan canvas Orange: entry point orange.widgets (metadata
    paket terpasang, pyproject.toml) -> WidgetDiscovery -> icon_loader.find."""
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
