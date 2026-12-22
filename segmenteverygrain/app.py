"""
Desktop app for segmenting grains without writing Python.

A window around the functions of the package: open an image, segment it with
the U-Net and SAM 2.1, correct the grains by hand (with
:class:`segmenteverygrain.GrainPlot`), set the scale, export the measurements,
and teach the U-Net from corrected areas. It needs PySide6, which is installed
with ``pip install segmenteverygrain[app]``. Start it with
``segmenteverygrain-app`` or ``python -m segmenteverygrain.app``.

The models are downloaded the first time the app is started. They are kept,
with the fine-tuned models and the log file, in the folder ``.segmenteverygrain``
of the home directory; set ``SEGMENTEVERYGRAIN_HOME`` to use another folder.
"""

import ctypes
import os
import re
import sys
import threading
import traceback
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError as error:
    raise ImportError(
        "The desktop app needs PySide6: pip install segmenteverygrain[app]"
    ) from error

import segmenteverygrain as seg
import segmenteverygrain.interactions as si

HOME = Path(os.environ.get("SEGMENTEVERYGRAIN_HOME", Path.home() / ".segmenteverygrain"))
MODEL_DIR = HOME / "models"
USER_MODEL_DIR = HOME / "my_models"
LOG_FILE = HOME / "app.log"
UNET_FILE = "seg_model_smooth_labels.pt"
SAM_FILE = "sam2.1_hiera_large.pt"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
MODEL_URLS = {
    UNET_FILE: "https://github.com/zsylvester/segmenteverygrain/raw/main/models/" + UNET_FILE,
    SAM_FILE: "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/" + SAM_FILE,
}
BUILT_IN = "Built-in model"
UNITS = {"µm": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0}
COLORS = {
    "Random": None,
    "Major axis": "major_axis_length",
    "Area": "area",
    "Roundness": "roundness",
    "Major axis direction": "major_axis_bearing",
}
IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)"
LARGE_IMAGE = 6e6  # pixels; ask before segmenting a larger image without a GPU
HELP = """<b>Correcting grains</b><br>
• <b>Click</b> on an empty area: add a grain<br>
• <b>Click</b> on a grain: select it<br>
• <b>Alt + clicks</b> (left: grain, right: background), then release Alt: add a difficult grain<br>
• <b>D</b> delete, <b>M</b> merge, <b>Z</b> undo the last added grain
(keep the mouse over the image)<br>
• <b>Mouse wheel</b>: zoom; hold <b>Ctrl</b>: hide the grains<br>
• Hold <b>H</b>: show the areas without grains<br>
• <b>Shift + click</b> on a grain: its measurements<br><br>
<b>Scale</b><br>
Enter the length of the scale bar, then <b>Shift + drag</b> along the bar in the image.<br><br>
<b>Improving the model</b><br>
1. Zoom in on a part of the image and correct <b>every</b> grain in view.<br>
2. Click <b>Mark area as finished</b> (or press <b>A</b>). Two areas work better than one.<br>
3. Click <b>Improve model</b>, then segment again. Grains in finished areas are kept."""


# Functions without a window ---------------------------------------------------
def find_model(name, progress=None):
    """
    Path of a model file, which is downloaded if it is not on this computer.

    Parameters
    ----------
    name : str
        File name, one of the keys of ``MODEL_URLS``.
    progress : callable, optional
        Called with the downloaded percentage.

    Returns
    -------
    pathlib.Path
        The file, in the ``models`` folder of a clone of the repository if it
        is there, otherwise in ``MODEL_DIR``.
    """
    in_clone = Path(__file__).resolve().parents[1] / "models" / name
    if in_clone.exists():
        return in_clone
    path = MODEL_DIR / name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with urllib.request.urlopen(MODEL_URLS[name], timeout=60) as response, open(part, "wb") as f:
        size = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if size and progress:
                progress(100 * done // size)
    if size and done != size:
        raise OSError(f"The download of {name} was interrupted; try again.")
    part.replace(path)
    return path


def to_grains(polygons, image):
    """Grains from polygons; of a multipolygon, only the largest part is kept."""
    simple = []
    for p in polygons:
        if p is not None and hasattr(p, "geoms"):
            parts = [g for g in p.geoms if g.geom_type == "Polygon"]
            p = max(parts, key=lambda g: g.area) if parts else None
        if p is not None:
            simple.append(p)
    return si.polygons_to_grains(simple, image=image)


def keep_finished(old, new, areas):
    """
    Combine corrected grains with a new segmentation.

    Inside the finished areas the old grains are kept; elsewhere the new ones
    are used, except those that overlap a grain that was kept.

    Parameters
    ----------
    old, new : list of shapely.Polygon
        Grains before and after segmenting again.
    areas : list of (xmin, ymin, xmax, ymax)
        The finished areas.

    Returns
    -------
    list of shapely.Polygon
    """
    def inside(p):
        c = p.representative_point()
        return any(x0 <= c.x <= x1 and y0 <= c.y <= y1 for x0, y0, x1, y1 in areas)

    kept = [p for p in old if inside(p)]
    valid = [p.buffer(0) for p in kept]

    def is_free(p):
        q = p.buffer(0)
        return not inside(p) and all(
            q.intersection(k).area <= 0.3 * min(q.area, k.area) for k in valid)

    return kept + [p for p in new if is_free(p)]


def annotated_image(image, grains):
    """
    Draw the outlines and the numbers of the grains on the full-size image.

    The numbers are those of the rows of the table written by ``save_summary``.

    Parameters
    ----------
    image : numpy.ndarray
        RGB image, uint8.
    grains : list of Grain

    Returns
    -------
    PIL.Image.Image
    """
    base = Image.fromarray(image).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = max(2, round(max(base.size) / 900))
    font = ImageFont.load_default(size=max(12, max(base.size) // 90))
    cmap = plt.get_cmap("tab20")
    for i, g in enumerate(grains):
        color = tuple(int(255 * v) for v in cmap(i % 20)[:3])
        points = [tuple(p) for p in np.asarray(g.xy).T]
        draw.polygon(points, fill=color + (90,))
        draw.line(points + [points[0]], fill=(0, 0, 0, 255), width=width)
    for i, g in enumerate(grains):
        p = g.polygon.representative_point()
        draw.text((p.x, p.y), str(i), font=font, fill="white", stroke_width=2,
                  stroke_fill="black", anchor="mm")
    return Image.alpha_composite(base, layer).convert("RGB")


# Background work --------------------------------------------------------------
class Stopped(Exception):
    """Raised in the worker thread when the user stops the work."""


class LogStream:
    """
    Stand-in for stdout and stderr, which do not exist in an app without a
    console. It writes to the log file and passes on what the worker thread
    prints, from which the progress is read.
    """

    encoding = "utf-8"

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8", errors="replace")
        self.worker = None    # identifier of the worker thread
        self.callback = None

    def write(self, text):
        self.file.write(text)
        if threading.get_ident() == self.worker and self.callback and text.strip():
            self.callback(text.strip())
        return len(text)

    def flush(self):
        self.file.flush()

    def isatty(self):
        return False


class Worker(QtCore.QThread):
    """Runs a function in the background."""

    message = QtCore.Signal(str)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    stopped = QtCore.Signal()

    def __init__(self, function, log):
        super().__init__()
        self.function = function
        self.log = log

    def run(self):
        self.log.callback = self.message.emit
        self.log.worker = threading.get_ident()
        try:
            result = self.function()
        except Stopped:
            self.log.worker = None
            self.stopped.emit()
        except Exception as error:
            self.log.worker = None
            traceback.print_exc()
            self.failed.emit(f"{type(error).__name__}: {error}")
        else:
            self.log.worker = None
            self.succeeded.emit(result)

    def stop(self):
        """Raise Stopped in the thread at its next Python instruction."""
        if self.log.worker is not None:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(
                ctypes.c_ulong(self.log.worker), ctypes.py_object(Stopped))


# Window -----------------------------------------------------------------------
class MainWindow(QtWidgets.QMainWindow):
    """Main window of the app: the image on the left, the settings on the right."""

    def __init__(self, log):
        super().__init__()
        self.log = log
        self.setWindowTitle("Segment Every Grain")
        self.resize(1280, 800)
        self.setAcceptDrops(True)
        self.unet = self.sam = self.predictor = None
        self.path = self.image = self.plot = self.worker = None
        self.saved = []  # identities of the grains when they were last exported

        area = QtWidgets.QWidget()
        self.image_layout = QtWidgets.QVBoxLayout(area)
        self.image_layout.setContentsMargins(0, 0, 0, 0)
        self.welcome = QtWidgets.QLabel("Open an image or drop it here")
        self.welcome.setAlignment(QtCore.Qt.AlignCenter)
        self.image_layout.addWidget(self.welcome)
        self.setCentralWidget(area)
        self._build_panel()

        self.progress = QtWidgets.QProgressBar(maximumWidth=220)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.stop_button)

        self.timer = QtCore.QTimer(self, interval=400)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()
        self.start(self._load_models, self._models_loaded, "Loading models…", stoppable=False)

    def _build_panel(self):
        panel = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(panel)
        self.open_button = self._button("Open image…", self.open_image, column)

        box = QtWidgets.QGroupBox("Segmentation")
        form = QtWidgets.QFormLayout(box)
        self.min_area = QtWidgets.QSpinBox(minimum=10, maximum=1000000, value=400, singleStep=50)
        self.min_area.setSuffix(" px²")
        self.min_area.setToolTip("Smaller objects are ignored.")
        self.spacing = QtWidgets.QSpinBox(minimum=2, maximum=500, value=20, singleStep=5)
        self.spacing.setSuffix(" px")
        self.spacing.setToolTip(
            "Lower it if grains are missed, raise it if segmentation takes too long.")
        self.no_edges = QtWidgets.QCheckBox("Exclude grains cut by the image edge")
        self.fast = QtWidgets.QCheckBox("Fast mode (U-Net only, less precise outlines)")
        self.segment_button = QtWidgets.QPushButton("Segment")
        self.segment_button.clicked.connect(lambda: self.segment())
        form.addRow("Minimum area", self.min_area)
        form.addRow("Prompt spacing", self.spacing)
        form.addRow(self.no_edges)
        form.addRow(self.fast)
        form.addRow(self.segment_button)
        column.addWidget(box)

        box = QtWidgets.QGroupBox("Scale")
        form = QtWidgets.QFormLayout(box)
        self.bar_length = QtWidgets.QDoubleSpinBox(minimum=0.001, maximum=1e6, value=100, decimals=3)
        self.unit = QtWidgets.QComboBox()
        self.unit.addItems(UNITS)
        self.unit.setCurrentText("mm")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.bar_length, 1)
        row.addWidget(self.unit)
        form.addRow("Scale bar length", row)
        self.pixel_button = QtWidgets.QPushButton("Enter pixel size…")
        self.pixel_button.clicked.connect(self.enter_pixel_size)
        form.addRow(self.pixel_button)
        self.scale_label = QtWidgets.QLabel()
        form.addRow(self.scale_label)
        column.addWidget(box)
        self.bar_length.valueChanged.connect(self.scale_bar_changed)
        self.unit.currentTextChanged.connect(self.scale_bar_changed)

        box = QtWidgets.QGroupBox("Model")
        form = QtWidgets.QFormLayout(box)
        self.model_list = QtWidgets.QComboBox()
        self.model_list.currentTextChanged.connect(self.choose_model)
        form.addRow("Use", self.model_list)
        row = QtWidgets.QHBoxLayout()
        self.mark_button = self._button(
            "Mark area as finished", lambda: self.edit("mark_finished_area"), row)
        self.mark_button.setToolTip(
            "Marks the part of the image in view. Every grain in it must be outlined.")
        self.unmark_button = self._button(
            "Remove last area", lambda: self.edit("remove_finished_area"), row)
        form.addRow(row)
        self.improve_button = QtWidgets.QPushButton("Improve model")
        self.improve_button.clicked.connect(self.improve_model)
        form.addRow(self.improve_button)
        column.addWidget(box)
        self.list_models(BUILT_IN)

        row = QtWidgets.QHBoxLayout()
        self.edit_buttons = [
            self._button("Delete", lambda: self.edit("delete_grains"), row),
            self._button("Merge", lambda: self.edit("merge_grains"), row),
            self._button("Undo add", lambda: self.edit("undo_grain"), row)]
        column.addLayout(row)
        self.color_list = QtWidgets.QComboBox()
        self.color_list.addItems(COLORS)
        self.color_list.currentTextChanged.connect(self.color_grains)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Colors"))
        row.addWidget(self.color_list, 1)
        column.addLayout(row)

        self.summary_label = QtWidgets.QLabel(wordWrap=True)
        column.addWidget(self.summary_label)
        self.export_button = self._button("Export (CSV, outlines, image)…", self.export, column)
        self.load_button = self._button("Load outlines (.geojson)…", self.load_outlines, column)
        column.addWidget(QtWidgets.QLabel(HELP, wordWrap=True))
        column.addStretch()

        scroll = QtWidgets.QScrollArea(widgetResizable=True)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        dock = QtWidgets.QDockWidget("Settings")
        dock.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
        dock.setWidget(scroll)
        dock.setMinimumWidth(340)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

    @staticmethod
    def _button(text, action, layout):
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(lambda: action())
        layout.addWidget(button)
        return button

    # Background work ----------------------------------------------------------
    def start(self, function, then, text, stoppable=True):
        """Run a function in the background, then call ``then`` with its result."""
        self.worker = Worker(function, self.log)
        self.worker.message.connect(self._show_progress)
        self.worker.succeeded.connect(lambda result: (self._finish(), then(result)))
        self.worker.failed.connect(self._show_error)
        self.worker.stopped.connect(
            lambda: (self._finish(), self.statusBar().showMessage("Stopped.")))
        self.progress.setRange(0, 0)
        self.progress.show()
        self.stop_button.setVisible(stoppable)
        self.stop_button.setEnabled(True)
        self.statusBar().showMessage(text)
        self.worker.start()
        self.update_buttons()

    def _report(self, percent, text=None):
        """Show progress from the worker thread."""
        if self.log.callback:
            self.log.callback(f"{percent}%|{text or ''}")

    def _show_progress(self, text):
        if match := re.search(r"(\d+)%\|(Downloading.*)?", text):
            self.progress.setRange(0, 100)
            self.progress.setValue(int(match[1]))
            if match[2]:
                self.statusBar().showMessage(match[2])
        if match := re.search(r"processed patch #(\d+) out of (\d+)", text):
            self.statusBar().showMessage(f"Segmentation: part {match[1]} of {match[2]} done")

    def _finish(self):
        self.worker.wait()
        self.worker = None
        self.progress.hide()
        self.stop_button.hide()
        self.statusBar().clearMessage()
        self.update_buttons()

    def _show_error(self, text):
        self._finish()
        self.log.flush()
        QtWidgets.QMessageBox.critical(self, "Error", f"{text}\n\nDetails: {LOG_FILE}")

    def stop(self):
        self.worker.stop()
        self.stop_button.setEnabled(False)
        self.statusBar().showMessage("Stopping…")

    def _load_models(self):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        def path(name, text):
            return str(find_model(name, lambda percent: self._report(percent, text)))

        unet = seg.load_unet(path(UNET_FILE, "Downloading the U-Net model…"))
        sam = build_sam2(
            SAM_CONFIG, path(SAM_FILE, "Downloading SAM 2.1 (about 860 MB, only once)…"),
            device=str(seg.get_device()))
        return unet, sam, SAM2ImagePredictor(sam)

    def _models_loaded(self, models):
        self.unet, self.sam, self.predictor = models
        if self.image is not None:
            self.show_grains(self.grains(), areas=self.plot.finished_areas)
        self.statusBar().showMessage("Ready.")
        self.update_buttons()

    # State --------------------------------------------------------------------
    def grains(self):
        return self.plot.get_grains() if self.plot else []

    def is_changed(self):
        return [id(g) for g in self.grains()] != self.saved

    def px_per_m(self):
        """Scale of the image, or None if it is not set."""
        return self.plot.px_per_m if self.plot and self.plot.px_per_m != 1.0 else None

    def bar_length_m(self):
        return self.bar_length.value() * UNITS[self.unit.currentText()]

    def update_buttons(self):
        idle = self.worker is None
        ready = idle and self.image is not None
        areas = ready and bool(self.plot.finished_areas)
        self.open_button.setEnabled(idle)
        self.segment_button.setEnabled(ready and self.sam is not None)
        for widget in (*self.edit_buttons, self.color_list, self.pixel_button,
                       self.load_button, self.mark_button):
            widget.setEnabled(ready)
        self.export_button.setEnabled(ready and bool(self.grains()))
        self.model_list.setEnabled(idle and self.unet is not None)
        self.unmark_button.setEnabled(areas)
        self.improve_button.setEnabled(areas and self.unet is not None)
        if self.plot:
            self.plot.canvas.setEnabled(idle)

    def refresh(self):
        """Update the scale, the grain sizes and the buttons."""
        scale, unit = self.px_per_m(), self.unit.currentText()
        self.scale_label.setText(
            "Scale not set: measurements in pixels" if scale is None
            else f"1 pixel = {1 / scale / UNITS[unit]:.4g} {unit}")
        if self.worker is None:
            self.update_buttons()
        grains = self.grains()
        if not grains:
            self.summary_label.setText("No grains")
            return
        sizes = np.array([g.data["major_axis_length"] for g in grains], float)
        factor, unit = (1, "px") if scale is None else (scale * UNITS[unit], unit)
        d16, d50, d84 = np.percentile(sizes, [16, 50, 84]) / factor
        self.summary_label.setText(
            f"<b>{len(grains)} grain{'s' * (len(grains) > 1)}</b><br>Major axis (by number): "
            f"D16 {d16:.4g}, D50 {d50:.4g}, D84 {d84:.4g} {unit}")

    def confirm_discard(self):
        if not self.grains() or not self.is_changed():
            return True
        return self.ask("Grains not exported",
                        "The current grains have not been exported. Discard them?")

    def ask(self, title, text):
        return QtWidgets.QMessageBox.question(self, title, text) == QtWidgets.QMessageBox.Yes

    # Image --------------------------------------------------------------------
    def dragEnterEvent(self, event):
        if self.worker is None and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.load(event.mimeData().urls()[0].toLocalFile())

    def open_image(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open image", "", IMAGE_FILTER)
        if path:
            self.load(path)

    def load(self, path):
        if not self.confirm_discard():
            return
        try:
            image = si.load_image(path)
        except Exception as error:
            QtWidgets.QMessageBox.warning(self, "Cannot read image", f"{path}\n\n{error}")
            return
        self.path, self.image = Path(path), image
        height, width = image.shape[:2]
        self.setWindowTitle(f"{self.path.name} ({width} × {height} px) - Segment Every Grain")
        self.show_grains([], keep_scale=False)
        self.saved = []

    def show_grains(self, grains, keep_scale=True, areas=()):
        """Replace the interactive plot by a new one with these grains."""
        old = self.plot
        self.setCursor(QtCore.Qt.WaitCursor)
        try:
            plot = si.GrainPlot(
                grains, image=self.image, predictor=self.predictor,
                px_per_m=old.px_per_m if old and keep_scale else 1.0,
                scale_m=self.bar_length_m(),
                color_by=COLORS[self.color_list.currentText()])
        finally:
            self.unsetCursor()
        self._adapt(plot)
        if old:
            old.deactivate()
            for widget in (old.canvas.toolbar, old.canvas):
                self.image_layout.removeWidget(widget)
                widget.hide()
            plt.close(old.fig)
        self.welcome.hide()
        toolbar = plot.canvas.toolbar
        for action in toolbar.actions():
            if action.text() in ("Subplots", "Customize", "Save"):
                action.setVisible(False)
        self.plot = plot
        self.image_layout.addWidget(toolbar)
        self.image_layout.addWidget(plot.canvas, 1)
        toolbar.show()
        plot.canvas.show()
        plot.activate()
        plot.canvas.mpl_connect("scroll_event", self.zoom)
        # Keyboard shortcuts only reach the canvas when it has the focus
        plot.canvas.mpl_connect("figure_enter_event", lambda event: plot.canvas.setFocus())
        plot.canvas.draw()
        for area in areas:
            plot.mark_finished_area(area)
        plot.canvas.setFocus()
        self.refresh()

    def _adapt(self, plot):
        """Add messages and checks to the editing functions of a GrainPlot."""
        create, delete, mark = plot.create_grain, plot.delete_grains, plot.mark_finished_area

        def create_grain():
            if self.predictor is None:
                plot.clear_all()
                self.statusBar().showMessage("The models are still loading, try again in a moment.", 4000)
                return None
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                return create()
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()

        def delete_grains():
            delete()
            # Otherwise a click in the place of the deleted grain is ignored
            plot.last_pick = (None, None)

        def mark_finished_area(area=None):
            height, width = plot.display_image.shape[:2]
            view = abs(np.diff(plot.ax.get_xlim())[0] * np.diff(plot.ax.get_ylim())[0])
            if area is None and view > 0.9 * height * width and not self.ask(
                    "Whole image", "This marks the whole image as finished. Is every grain in it "
                    "outlined?\n\nIf not, answer No and zoom in on a corrected part first."):
                return None
            marked = mark(area)
            if marked is None:
                self.statusBar().showMessage("Area too small: it must be at least 48 pixels across.", 6000)
            else:
                plot.finished_area_patches[-1].set_edgecolor("red")
                plot.update()
            return marked

        plot.create_grain = create_grain
        plot.delete_grains = delete_grains
        plot.mark_finished_area = mark_finished_area

    def zoom(self, event):
        plot = self.plot
        if event.inaxes != plot.ax:
            return
        toolbar = plot.canvas.toolbar
        if toolbar._nav_stack() is None:
            toolbar.push_current()  # so that Home goes back to the whole image
        factor = 0.8 if event.button == "up" else 1.25
        height, width = plot.display_image.shape[:2]
        x0, x1 = plot.ax.get_xlim()
        y0, y1 = plot.ax.get_ylim()
        if abs(x1 - x0) * factor >= width * 1.02 and abs(y1 - y0) * factor >= height * 1.02:
            x0, x1, y0, y1 = -0.5, width - 0.5, height - 0.5, -0.5
        else:
            x0, x1 = (event.xdata + (x - event.xdata) * factor for x in (x0, x1))
            y0, y1 = (event.ydata + (y - event.ydata) * factor for y in (y0, y1))
        plot.ax.set_xlim(x0, x1)
        plot.ax.set_ylim(y0, y1)
        plot.canvas.draw()
        plot.update()

    # Segmentation -------------------------------------------------------------
    def segment(self, confirmed=False):
        if not confirmed and not self.confirm_discard():
            return
        size = self.image.shape[0] * self.image.shape[1]
        if size > LARGE_IMAGE and str(seg.get_device()) == "cpu" and not self.ask(
                "Large image", f"This image has {size / 1e6:.0f} megapixels. Without a GPU the "
                "segmentation can take a very long time. Continue?"):
            return
        path, unet, sam, use_sam = str(self.path), self.unet, self.sam, not self.fast.isChecked()
        settings = dict(
            min_area=float(self.min_area.value()), dbs_max_dist=float(self.spacing.value()),
            remove_edge_grains=self.no_edges.isChecked(), use_sam=use_sam,
            dilation=0 if use_sam else 3, patch_size=2000, overlap=600)
        self.start(lambda: seg.predict_large_image(path, unet, sam, **settings)[0],
                   self._segmented, "Segmenting…")

    def _segmented(self, polygons):
        areas = list(self.plot.finished_areas)
        grains = to_grains(polygons, self.image)
        if areas:
            grains = to_grains(keep_finished(
                [g.polygon for g in self.grains()], [g.polygon for g in grains], areas), self.image)
        self.show_grains(grains, areas=areas)
        self.saved = []
        self.statusBar().showMessage(
            f"{len(grains)} grains found." if grains else
            "No grains found: try a smaller minimum area or prompt spacing.")

    # Models -------------------------------------------------------------------
    def list_models(self, current):
        self.model_list.blockSignals(True)
        self.model_list.clear()
        self.model_list.addItems([BUILT_IN] + sorted(f.stem for f in USER_MODEL_DIR.glob("*.pt")))
        self.model_list.setCurrentText(current)
        self.model_list.blockSignals(False)

    def choose_model(self, name):
        path = find_model(UNET_FILE) if name == BUILT_IN else USER_MODEL_DIR / f"{name}.pt"
        try:
            self.unet = seg.load_unet(str(path))
            self.statusBar().showMessage(f"Model in use: {name}", 5000)
        except Exception as error:
            traceback.print_exc()
            QtWidgets.QMessageBox.warning(self, "Cannot read model", f"{path}\n\n{error}")
            self.list_models(BUILT_IN)
            self.unet = seg.load_unet(str(find_model(UNET_FILE)))

    def improve_model(self):
        """Fine-tune the U-Net on the finished areas of the image."""
        if min(self.image.shape[:2]) < 256:
            QtWidgets.QMessageBox.warning(
                self, "Image too small", "The image must be at least 256 pixels in each direction.")
            return
        unet, image, areas = self.unet, self.image, list(self.plot.finished_areas)
        polygons = [g.polygon for g in self.grains()]
        self.start(
            lambda: seg.fine_tune_on_areas(
                unet, image, polygons, areas,
                progress=lambda step, steps, loss: self._report(100 * step // steps)),
            self._improved, "Improving the model… this can take a few minutes")

    def _improved(self, result):
        self.unet, summary = result
        base = f"{self.path.stem} model"
        name, i = base, 2
        USER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        while (USER_MODEL_DIR / f"{name}.pt").exists():
            name, i = f"{base} {i}", i + 1
        seg.save_unet(self.unet, str(USER_MODEL_DIR / f"{name}.pt"))
        self.list_models(name)
        self.statusBar().showMessage(f"Saved as: {name}")
        if self.ask("Model improved",
                    f'The new model is saved as "{name}" and is now in use.\n'
                    f"Training loss: {summary['start_loss']:.3f} before, "
                    f"{summary['end_loss']:.3f} after.\n\n"
                    "Segment the image again now? Grains in finished areas are kept; "
                    "the others are replaced."):
            self.segment(confirmed=True)

    # Editing ------------------------------------------------------------------
    def edit(self, method):
        getattr(self.plot, method)()
        self.plot.update()
        self.plot.canvas.setFocus()
        self.refresh()

    def color_grains(self, name):
        if self.plot:
            self.plot.set_color_by(COLORS[name])
            self.plot.canvas.draw()

    def scale_bar_changed(self, *_):
        """Update a scale that comes from a bar drawn on the image."""
        plot = self.plot
        if plot:
            length = self.bar_length_m()
            if plot.scale_line is not None and plot.px_per_m != 1.0:
                plot.px_per_m *= plot.scale_m / length
            plot.scale_m = length
        self.refresh()

    def enter_pixel_size(self):
        unit = self.unit.currentText()
        size, ok = QtWidgets.QInputDialog.getDouble(
            self, "Pixel size", f"1 pixel = ? {unit}", 1.0, 1e-6, 1e6, 6)
        if ok:
            if self.plot.scale_line is not None:
                self.plot.scale_line.remove()
                self.plot.scale_line = None
            self.plot.px_per_m = 1 / (size * UNITS[unit])
            self.plot.canvas.draw()
            self.refresh()

    # Files --------------------------------------------------------------------
    def load_outlines(self):
        if not self.confirm_discard():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load outlines", str(self.path.parent), "Outlines (*.geojson)")
        if not path:
            return
        try:
            size = (self.image.shape[1], self.image.shape[0])
            self.show_grains(to_grains(seg.read_polygons(path, image_size=size), self.image))
            self.saved = [id(g) for g in self.grains()]
        except Exception as error:
            traceback.print_exc()
            QtWidgets.QMessageBox.warning(self, "Cannot read file", f"{path}\n\n{error}")

    def export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export measurements",
            str(self.path.with_name(self.path.stem + "_grains.csv")), "CSV (*.csv)")
        if path:
            self.write_files(Path(path).with_suffix(".csv"))

    def write_files(self, table):
        """Write the table, and the outlines and the annotated image next to it."""
        outlines = table.with_suffix(".geojson")
        picture = table.with_name(table.stem + "_annotated.png")
        existing = [f.name for f in (outlines, picture) if f.exists()]
        if existing and not self.ask(
                "Replace files?", "These files already exist:\n" + "\n".join(existing)
                + "\n\nReplace them?"):
            return
        grains = self.grains()
        try:
            si.save_summary(str(table), grains, self.px_per_m() or 1.0)
            si.save_grains(str(outlines), grains)
            annotated_image(self.image, grains).save(picture)
        except Exception as error:
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self, "Export failed", f"{error}\n\nThe table may be open in another program.")
            return
        self.saved = [id(g) for g in grains]
        self.statusBar().showMessage(f"{len(grains)} grains exported to {table.parent}")

    def closeEvent(self, event):
        if not self.confirm_discard():
            event.ignore()
            return
        if self.worker is not None:
            self.worker.stop()
            self.hide()
            self.worker.wait(15000)
        event.accept()


def main():
    """Start the app; an image can be given on the command line."""
    log = LogStream(LOG_FILE)
    sys.stdout = sys.stderr = log
    sys.excepthook = lambda *error: (traceback.print_exception(*error), log.flush())
    matplotlib.use("qtagg")
    for key in [k for k in matplotlib.rcParams if k.startswith("keymap.")]:
        matplotlib.rcParams[key] = []  # they would clash with the keys of GrainPlot
    Image.MAX_IMAGE_PIXELS = None
    if sys.platform == "win32":  # own icon in the taskbar instead of that of Python
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("segmenteverygrain.app")
    locale = QtCore.QLocale(QtCore.QLocale.English, QtCore.QLocale.UnitedStates)
    locale.setNumberOptions(QtCore.QLocale.OmitGroupSeparator)
    QtCore.QLocale.setDefault(locale)
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow(log)
    window.show()
    if len(sys.argv) > 1:
        window.load(sys.argv[1])
    code = app.exec()
    log.flush()
    os._exit(code)  # do not wait for work that could not be stopped


if __name__ == "__main__":
    main()
