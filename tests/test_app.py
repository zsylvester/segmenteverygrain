import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from shapely import MultiPolygon, box

import segmenteverygrain  # noqa: F401  (before torch, see test_unet.py)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

import matplotlib  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from segmenteverygrain import app  # noqa: E402


class TestFunctions(unittest.TestCase):

    def test_multipolygon_keeps_largest_part(self):
        parts = MultiPolygon([box(0, 0, 5, 5), box(20, 20, 60, 60)])
        grains = app.to_grains([parts, None], np.zeros((80, 80, 3), np.uint8))
        self.assertEqual(len(grains), 1)
        self.assertAlmostEqual(grains[0].polygon.area, 1600)

    def test_keep_finished(self):
        area = (0, 0, 50, 50)
        corrected, elsewhere = box(5, 5, 45, 45), box(60, 60, 80, 80)
        inside, overlapping, new = box(10, 10, 20, 20), box(30, 30, 75, 46), box(60, 5, 90, 25)
        result = app.keep_finished([corrected, elsewhere], [inside, overlapping, new], [area])
        self.assertEqual(result, [corrected, new])

    def test_interrupted_download_is_not_kept(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.headers = {"Content-Length": "10"}
        response.read.side_effect = [b"1234", b""]
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(app, "MODEL_DIR", Path(folder)), \
                mock.patch.dict(app.MODEL_URLS, {"none.pt": "https://example.org"}), \
                mock.patch("urllib.request.urlopen", return_value=response):
            with self.assertRaises(OSError):
                app.find_model("none.pt")
            self.assertFalse((Path(folder) / "none.pt").exists())
            response.read.side_effect = [b"1234567890", b""]
            self.assertEqual(app.find_model("none.pt").read_bytes(), b"1234567890")


class TestWindow(unittest.TestCase):

    def setUp(self):
        self.addCleanup(matplotlib.use, matplotlib.get_backend())
        matplotlib.use("qtagg")
        self.qt = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.log = app.LogStream(self.folder / "app.log")
        self.addCleanup(self.log.file.close)
        patches = [
            mock.patch.object(app.MainWindow, "_load_models", lambda window: ("unet", "sam", None)),
            mock.patch.object(app.MainWindow, "ask", return_value=True),
            mock.patch.object(app, "USER_MODEL_DIR", self.folder / "my_models")]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.window = app.MainWindow(self.log)
        self.addCleanup(self.window.close)
        self.window.show()
        self.wait()
        image = np.full((300, 300, 3), 120, np.uint8)
        Image.fromarray(image).save(self.folder / "photo.png")
        self.window.load(str(self.folder / "photo.png"))

    def wait(self):
        end = time.time() + 30
        while self.window.worker is not None and time.time() < end:
            self.qt.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.window.worker)

    def segment(self, polygons):
        with mock.patch("segmenteverygrain.predict_large_image", return_value=(polygons, None, None)):
            self.window.segment()
            self.wait()

    def test_segment_edit_and_export(self):
        window = self.window
        self.assertFalse(window.export_button.isEnabled())
        self.segment([box(10, 10, 60, 40), box(100, 100, 180, 160), box(180, 100, 250, 160)])
        self.assertEqual(len(window.grains()), 3)
        for grain in window.grains()[1:]:
            grain.select()
            window.plot.selected_grains.append(grain)
        window.edit("merge_grains")
        self.assertEqual(len(window.grains()), 2)

        window.unit.setCurrentText("mm")
        window.bar_length.setValue(10)
        window.plot.draw_scale_line((0, 200), (100, 200))
        self.assertAlmostEqual(window.px_per_m(), 10000)
        window.bar_length.setValue(20)
        self.assertAlmostEqual(window.px_per_m(), 5000)

        window.write_files(self.folder / "result.csv")
        self.assertFalse(window.is_changed())
        table = pd.read_csv(self.folder / "result.csv", index_col=0)
        areas = [g.polygon.area / 5000 ** 2 for g in window.grains()]
        np.testing.assert_allclose(table["area"], areas, rtol=1e-6)
        self.assertEqual(len(app.seg.read_polygons(str(self.folder / "result.geojson"))), 2)
        with Image.open(self.folder / "result_annotated.png") as picture:
            self.assertEqual(picture.size, (300, 300))

    def test_finished_area_survives_segmentation(self):
        self.segment([box(10, 10, 60, 40), box(200, 200, 250, 250)])
        corrected = self.window.grains()[0].polygon
        self.window.plot.mark_finished_area((0, 0, 100, 100))
        self.segment([box(15, 15, 30, 30), box(150, 150, 190, 190)])
        polygons = [g.polygon for g in self.window.grains()]
        self.assertEqual(len(polygons), 2)
        self.assertTrue(polygons[0].equals(corrected))
        self.assertEqual(len(self.window.plot.finished_areas), 1)

    def test_stop(self):
        def endless():
            while True:
                time.sleep(0.01)
        self.window.start(endless, self.fail, "Working")
        QtCore.QTimer.singleShot(200, self.window.stop)
        self.wait()
        self.assertEqual(self.window.statusBar().currentMessage(), "Stopped.")


if __name__ == "__main__":
    unittest.main()
