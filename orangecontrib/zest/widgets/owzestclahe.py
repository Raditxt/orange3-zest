"""Zest CLAHE widget: settings, messages, progress and cancel around
orangecontrib/zest/clahe.py. Design: docs/adr/0005. Threading follows Save Images
(orangecontrib/imageanalytics/widgets/owsaveimages.py)."""
import logging

from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.concurrent import ConcurrentWidgetMixin
from Orange.widgets.widget import Input, Msg, Output, OWWidget

from orangecontrib.zest.clahe import (
    NoImageColumnError, NoSourceFolderError, OutputFolderError, WriteError,
    create_output_folder, has_finished_images, image_column, process_images, remove_empty)

MAX_CLIP_LIMIT = 40
MAX_TILES = 64
NAMES_SHOWN = 3  # failed images named in a message


def _run(data, folder, clip_limit, grid, state):
    """Runs in the worker thread; state carries progress out and cancellation in."""
    return process_images(
        data, folder, clip_limit, grid,
        progress=lambda fraction: state.set_progress_value(100 * fraction),
        is_cancelled=state.is_interruption_requested)


def _describe(failures):
    text = ", ".join(f"{f.name or '(empty)'} ({f.reason})" for f in failures[:NAMES_SHOWN])
    more = len(failures) - NAMES_SHOWN
    return f"{text}, and {more} more" if more > 0 else text


def _describe_folder(folder):
    """What an ended run left behind. Without results its folder has been removed, so the
    folder is not named then."""
    if has_finished_images(folder):
        return f"The finished images are in an incomplete folder: {folder}"
    return "No image was finished."


class OWZestCLAHE(OWWidget, ConcurrentWidgetMixin):
    name = "Zest CLAHE"
    description = (
        "Improve the local contrast of images with CLAHE. The images are converted to "
        "grayscale and saved as PNG in a new folder."
    )
    keywords = "clahe, contrast, histogram equalization, image, zest"
    icon = "icons/ZestCLAHE.svg"

    class Inputs:
        data = Input("Data", Table)

    class Outputs:
        data = Output("Data", Table)

    clip_limit = Setting(2.0)
    grid_columns = Setting(8)
    grid_rows = Setting(8)

    want_main_area = False

    class Warning(OWWidget.Warning):
        images_failed = Msg("{} of {} images were skipped: {}.")
        cancelled = Msg("Cancelled. {}")

    class Error(OWWidget.Error):
        no_images = Msg("Data has no rows.")
        no_image_column = Msg("Data has no image column. Connect the Import Images widget.")
        no_source_folder = Msg("The folder with the images was not found: {}")
        output_folder = Msg("The output folder could not be created. {}")
        write_failed = Msg("Stopped: an image could not be saved ({}). {}")
        out_of_memory = Msg("Stopped: not enough memory to process an image. {}")
        all_failed = Msg("None of the {} images could be used: {}.")
        unexpected = Msg("Stopped by an unexpected error: {}. {}")

    def __init__(self):
        OWWidget.__init__(self)
        ConcurrentWidgetMixin.__init__(self)
        self.data = None
        self._folder = None  # output folder of the current or last run
        self._ending = None  # Future of a cancelled run whose worker has not ended yet

        box = gui.widgetBox(self.controlArea, "CLAHE")
        gui.doubleSpin(box, self, "clip_limit", 0, MAX_CLIP_LIMIT, step=0.1,
                       label="Clip limit (0 = no clipping):")
        gui.spin(box, self, "grid_columns", 1, MAX_TILES, label="Grid columns:")
        gui.spin(box, self, "grid_rows", 1, MAX_TILES, label="Grid rows:")
        self.folder_label = gui.widgetLabel(
            gui.widgetBox(self.controlArea, "Output folder"), "")
        self.folder_label.setWordWrap(True)
        self.apply_button = gui.button(self.buttonsArea, self, "Apply",
                                       callback=self.apply_or_cancel)
        self._show_idle()

    @Inputs.data
    def set_data(self, data):
        """New data only prepares the widget; processing starts with Apply."""
        self.Warning.clear()
        self.Error.clear()
        self._cancel_run()
        self.Outputs.data.send(None)  # the last result belongs to the old data
        self.folder_label.setText("")
        self.data = data if data is not None and self._check_data(data) else None
        self._show_idle()

    def _check_data(self, data):
        """False if an Error is shown."""
        try:
            image_column(data)
        except NoImageColumnError:
            self.Error.no_image_column()
        except NoSourceFolderError as err:
            self.Error.no_source_folder(str(err) or "(not set)")
        else:
            if len(data):
                return True
            self.Error.no_images()
        return False

    def apply_or_cancel(self):
        if self.task is not None:
            self._cancel_run()
        else:
            self._start_run()

    def _start_run(self):
        self.Warning.clear()
        self.Error.clear()
        self.Outputs.data.send(None)
        self.folder_label.setText("")
        if not self._check_data(self.data):  # the source folder may be gone by now
            return
        try:
            self._folder = create_output_folder(image_column(self.data)[1])
        except OutputFolderError as err:
            self.Error.output_folder(str(err))
            return
        self.apply_button.setText("Cancel")
        self.start(_run, self.data, self._folder, self.clip_limit,
                   (self.grid_columns, self.grid_rows))

    def _cancel_run(self):
        """The worker stops after the current image; its result is ignored."""
        if self.task is None:
            return
        task, folder = self.task, self._folder
        self.cancel()
        self._ending = None
        if task.future.cancelled():  # the worker had not started, so it removes nothing
            remove_empty([folder])
        if task.future.done() or has_finished_images(folder):
            self.Warning.cancelled(_describe_folder(folder))
        else:  # the folder stays only if the current image is saved, so do not name it yet
            self.Warning.cancelled("The image in progress is completed first.")
            self._ending = task.future
            task.watcher.done.connect(
                lambda future: self._on_cancelled_run_ended(future, folder))
        self._show_idle()

    def _on_cancelled_run_ended(self, future, folder):
        """Complete the message, unless it is gone or belongs to a later run."""
        if future is self._ending and self.Warning.cancelled.is_shown():
            self.Warning.cancelled(_describe_folder(folder))

    def on_done(self, result):
        self._show_idle()
        if result.table is None:
            self.Error.all_failed(len(result.failures), _describe(result.failures))
            return
        if result.failures:
            self.Warning.images_failed(
                len(result.failures), len(self.data), _describe(result.failures))
        self.folder_label.setText(str(self._folder))
        self.Outputs.data.send(result.table)

    def on_exception(self, ex):
        self._show_idle()
        folder = _describe_folder(self._folder)
        if isinstance(ex, WriteError):
            self.Error.write_failed(str(ex), folder)
        elif isinstance(ex, MemoryError):
            self.Error.out_of_memory(folder)
        else:  # raising here would leave the widget in its busy state
            logging.getLogger(__name__).error("Zest CLAHE failed", exc_info=ex)
            self.Error.unexpected(f"{type(ex).__name__} {ex}".strip(), folder)

    def _show_idle(self):
        self.apply_button.setText("Apply")
        self.apply_button.setEnabled(self.data is not None)

    def onDeleteWidget(self):
        """Also called when Orange closes: cancel and wait for the current image."""
        self._cancel_run()
        self._ending = None
        self.shutdown()
        super().onDeleteWidget()
