"""OWZestCLAHE widget. Orange has no such widget, so outputs are compared with the adapter
called directly (docs/adding-an-algorithm.md, section 8)."""
import errno
import shutil
import tempfile
import threading
from importlib.metadata import entry_points
from pathlib import Path
from unittest.mock import patch

import numpy as np
from Orange.data import Table
from orangecanvas.registry import WidgetRegistry
from orangecanvas.resources import icon_loader
from orangewidget.tests.base import WidgetTest
from orangewidget.workflow.discovery import WidgetDiscovery
from PIL import Image

from clahe_images import image_table, save_image
from orangecontrib.zest import clahe as adapter
from orangecontrib.zest.widgets import owzestclahe
from orangecontrib.zest.widgets.owzestclahe import OWZestCLAHE


class TestOWZestCLAHE(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWZestCLAHE)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / "images"
        rng = np.random.default_rng(0)
        for name in ("cat/a.png", "cat/b.png", "dog/c.png"):
            save_image(self.source / name, rng.integers(0, 256, (45, 61, 3), dtype=np.uint8))
        self.data = image_table(self.source)

    def tearDown(self):
        self.widget.shutdown()  # before the folder is deleted
        super().tearDown()

    def send(self, data):
        self.send_signal(self.widget.Inputs.data, data)

    def click(self):
        self.widget.apply_button.click()

    def apply(self):
        self.click()
        self.wait_until_finished()
        return self.get_output(self.widget.Outputs.data)

    def folder(self, number=1):
        suffix = "" if number == 1 else f"_{number}"
        return self.source.with_name(f"images_zest_clahe{suffix}")

    def pngs(self, folder):
        return sorted(p.name for p in folder.rglob("*") if p.is_file())

    def button(self):
        return self.widget.apply_button.text(), self.widget.apply_button.isEnabled()

    def paused_run(self, at="a.png"):
        """Start a run that waits in the worker at the given image until release is set."""
        started, release = threading.Event(), threading.Event()
        read = adapter.read_rgb

        def slow_read(path):
            if path.name == at:
                started.set()
                self.assertTrue(release.wait(10))
            return read(path)

        patcher = patch.object(adapter, "read_rgb", slow_read)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(release.set)
        self.click()
        self.assertTrue(started.wait(10))
        return release

    def test_output_equals_adapter(self):
        self.widget.controls.clip_limit.setValue(3.5)
        self.widget.controls.grid_columns.setValue(4)
        self.widget.controls.grid_rows.setValue(5)
        self.send(self.data)
        got = self.apply()

        reference = self.source.with_name("reference")
        reference.mkdir()
        table = adapter.process_images(self.data, reference, 3.5, (4, 5)).table
        np.testing.assert_array_equal(got.metas, table.metas)
        for name in got.get_column("image"):
            np.testing.assert_array_equal(np.asarray(Image.open(self.folder() / name)),
                                          np.asarray(Image.open(reference / name)))
        self.assertEqual(self.widget.folder_label.text(), str(self.folder()))
        self.assertFalse(self.widget.Warning.active or self.widget.Error.active)

    def test_defaults_and_limits(self):
        controls = self.widget.controls
        self.assertEqual(
            [(c.value(), c.minimum(), c.maximum())
             for c in (controls.clip_limit, controls.grid_columns, controls.grid_rows)],
            [(2.0, 0, 40), (8, 1, 64), (8, 1, 64)])

    def test_runs_only_on_apply_and_always_in_a_new_folder(self):
        self.send(self.data)
        self.widget.controls.clip_limit.setValue(5)
        self.process_events()
        self.assertFalse(self.folder().exists())
        self.assertIsNone(self.get_output(self.widget.Outputs.data))
        self.apply()
        before = (self.folder() / "cat/a.png").read_bytes()
        self.widget.controls.clip_limit.setValue(1)
        out = self.apply()
        self.assertEqual(out.domain["image"].attributes["origin"], str(self.folder(2)))
        self.assertEqual((self.folder() / "cat/a.png").read_bytes(), before)

    def test_new_data_clears_the_output(self):
        self.send(self.data)
        self.assertIsNotNone(self.apply())
        self.send(self.data[:1])
        self.assertIsNone(self.get_output(self.widget.Outputs.data))
        self.assertEqual(self.widget.folder_label.text(), "")
        self.assertEqual(self.button(), ("Apply", True))
        self.send(None)
        self.assertEqual(self.button(), ("Apply", False))

    def test_input_errors(self):
        error = self.widget.Error
        gone = image_table(self.source)
        gone.domain["image"].attributes["origin"] = str(self.source / "gone")
        for data, message in ((Table("iris"), error.no_image_column),
                              (gone, error.no_source_folder),
                              (self.data[:0], error.no_images)):
            with self.subTest(message=message):
                self.send(data)
                self.assertEqual(list(error.active), [message])
                self.assertEqual(self.button(), ("Apply", False))
        self.send(self.data)
        self.assertEqual(list(error.active), [])
        self.assertEqual(self.button(), ("Apply", True))

    def test_source_folder_gone_before_apply(self):
        self.send(self.data)
        shutil.rmtree(self.source)
        self.click()
        self.assertTrue(self.widget.Error.no_source_folder.is_shown())
        self.assertFalse(self.folder().exists())

    def test_skipped_images_warning(self):
        names = ["cat/a.png", *(f"gone{i}.png" for i in range(5))]
        self.send(image_table(self.source, names))
        self.assertEqual(len(self.apply()), 1)
        self.assertEqual(
            str(self.widget.Warning.images_failed),
            "5 of 6 images were skipped: gone0.png (file not found), gone1.png (file not "
            "found), gone2.png (file not found), and 2 more.")
        self.send(self.data)  # cleared with new data
        self.assertFalse(self.widget.Warning.images_failed.is_shown())

    def test_all_images_failed(self):
        self.send(image_table(self.source, ["gone.png"]))
        self.assertIsNone(self.apply())
        self.assertEqual(str(self.widget.Error.all_failed),
                         "None of the 1 images could be used: gone.png (file not found).")
        self.assertFalse(self.folder().exists())

    def test_output_folder_error_does_not_start(self):
        self.send(self.data)
        with patch.object(Path, "mkdir", side_effect=PermissionError(errno.EACCES, "Denied")):
            self.click()
        self.assertIsNone(self.widget.task)
        self.assertIn("Denied", str(self.widget.Error.output_folder))
        self.assertIn(self.folder().name, str(self.widget.Error.output_folder))
        self.assertEqual(self.button(), ("Apply", True))

    def test_write_error_names_folder_and_reason(self):
        self.send(self.data)
        self.assertIsNotNone(self.apply())
        write = adapter.write_png

        def full_disk(folder, name, gray, created):
            if name == "cat/b.png":
                raise adapter.WriteError("b.png: No space left on device")
            return write(folder, name, gray, created)

        with patch.object(adapter, "write_png", full_disk):
            self.assertIsNone(self.apply())  # the earlier output is cleared as well
        text = str(self.widget.Error.write_failed)
        self.assertIn("No space left on device", text)
        self.assertIn(f"The finished images are in an incomplete folder: {self.folder(2)}", text)
        self.assertEqual(self.pngs(self.folder(2)), ["a.png"])
        self.assertEqual(self.button(), ("Apply", True))

    def test_write_error_at_the_first_image(self):
        self.send(self.data)
        error = adapter.WriteError("a.png: No space left on device")
        with patch.object(adapter, "write_png", side_effect=error):
            self.assertIsNone(self.apply())
        self.assertEqual(
            str(self.widget.Error.write_failed),
            "Stopped: an image could not be saved (a.png: No space left on device). "
            "No image was finished.")
        self.assertFalse(self.folder().exists())

    def test_out_of_memory(self):
        """While reading, where it used to be reported as a damaged image."""
        self.send(self.data)
        with patch.object(adapter.ImageOps, "exif_transpose", side_effect=MemoryError):
            self.assertIsNone(self.apply())
        self.assertEqual(list(self.widget.Error.active), [self.widget.Error.out_of_memory])
        self.assertIn("not enough memory", str(self.widget.Error.out_of_memory))
        self.assertIn("No image was finished.", str(self.widget.Error.out_of_memory))
        self.assertFalse(self.widget.Warning.active)
        self.assertEqual(self.button(), ("Apply", True))
        self.assertIsNotNone(self.apply())  # the widget still works

    def test_unexpected_error_does_not_leave_the_widget_busy(self):
        self.send(self.data)
        with patch.object(adapter, "clahe", side_effect=RuntimeError("odd")), \
                self.assertLogs(owzestclahe.__name__, "ERROR"):
            self.assertIsNone(self.apply())
        self.assertIn("RuntimeError odd", str(self.widget.Error.unexpected))
        self.assertEqual(self.button(), ("Apply", True))
        self.assertIsNotNone(self.apply())  # the widget still works

    def test_cancel(self):
        self.send(self.data)
        release = self.paused_run()
        self.assertEqual(self.button(), ("Cancel", True))
        self.click()
        self.assertEqual(self.button(), ("Apply", True))
        text = str(self.widget.Warning.cancelled)
        self.assertNotIn("finished images", text)  # there are none yet
        self.assertNotIn(str(self.folder()), text)  # it may still be removed
        release.set()
        out = self.apply()  # waits for the cancelled worker, then runs in a new folder
        self.assertEqual(self.pngs(self.folder()), ["a.png"])  # only the image in progress
        self.assertEqual(out.domain["image"].attributes["origin"], str(self.folder(2)))
        self.assertEqual(self.pngs(self.folder(2)), ["a.png", "b.png", "c.png"])
        self.assertFalse(self.widget.Warning.cancelled.is_shown())

    def test_cancel_after_a_finished_image(self):
        self.send(self.data)
        release = self.paused_run(at="b.png")
        self.click()
        release.set()
        self.assertEqual(
            str(self.widget.Warning.cancelled),
            f"Cancelled. The finished images are in an incomplete folder: {self.folder()}")

    def cancelled_text(self, release):
        """The message once the worker of a cancelled run has ended."""
        first = str(self.widget.Warning.cancelled)
        release.set()
        self.process_events(lambda: str(self.widget.Warning.cancelled) != first)
        return str(self.widget.Warning.cancelled)

    def test_cancel_during_the_first_image_that_is_saved(self):
        self.send(self.data)
        release = self.paused_run()
        self.click()
        self.assertEqual(
            self.cancelled_text(release),
            f"Cancelled. The finished images are in an incomplete folder: {self.folder()}")
        self.assertEqual(self.pngs(self.folder()), ["a.png"])

    def test_cancel_during_the_first_image_that_fails(self):
        self.send(self.data)
        release = self.paused_run()
        self.click()
        (self.source / "cat/a.png").write_text("damaged")
        self.assertEqual(self.cancelled_text(release), "Cancelled. No image was finished.")
        self.assertFalse(self.folder().exists())

    def test_cancel_before_the_worker_starts(self):
        """The first run still occupies the only worker thread, so the second never starts."""
        self.send(self.data)
        release = self.paused_run()
        self.click()
        self.click()
        self.assertTrue(self.folder(2).exists())
        self.click()
        text = "Cancelled. No image was finished."
        self.assertEqual(str(self.widget.Warning.cancelled), text)
        self.assertFalse(self.folder(2).exists())
        release.set()
        self.widget.shutdown()
        self.process_events()  # the end of the first run does not change the message
        self.assertEqual(self.pngs(self.folder()), ["a.png"])
        self.assertEqual(str(self.widget.Warning.cancelled), text)

    def test_deleting_the_widget_before_the_worker_starts(self):
        self.send(self.data)
        release = self.paused_run()
        self.click()
        self.click()
        threading.Timer(0.2, release.set).start()
        self.widget.onDeleteWidget()
        self.assertFalse(self.folder(2).exists())

    def test_new_data_cancels(self):
        self.send(self.data)
        release = self.paused_run()
        self.send(self.data[:1])
        self.assertIsNone(self.widget.task)
        self.assertTrue(self.widget.Warning.cancelled.is_shown())
        release.set()
        self.process_events()
        self.assertIsNone(self.get_output(self.widget.Outputs.data))
        self.assertEqual(len(self.apply()), 1)

    def test_deleting_the_widget_stops_the_worker(self):
        self.send(self.data)
        release = self.paused_run()
        threading.Timer(0.2, release.set).start()
        self.widget.onDeleteWidget()  # returns when the worker has ended
        self.assertEqual(self.pngs(self.folder()), ["a.png"])

    def test_registered_with_icon(self):
        registry = WidgetRegistry()
        points = [p for p in entry_points(group="orange.widgets") if p.name == "Zest"]
        WidgetDiscovery(registry).run(points)
        description = registry.widget(f"{OWZestCLAHE.__module__}.OWZestCLAHE")
        self.assertEqual((description.name, description.category), ("Zest CLAHE", "Zest"))
        icon = icon_loader.from_description(description).get(description.icon)
        self.assertFalse(icon.isNull())
        self.assertTrue((Path(owzestclahe.__file__).parent / OWZestCLAHE.icon).is_file())

    def test_widget_does_not_import_zestcore(self):
        source = Path(owzestclahe.__file__).read_text(encoding="utf-8")
        self.assertNotIn("zestcore", source)
