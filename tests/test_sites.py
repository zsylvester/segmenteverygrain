"""Tests for site collections."""
import json
import os
import zipfile

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point
from shapely.affinity import rotate, scale

import segmenteverygrain as seg
import segmenteverygrain.interactions as si
from segmenteverygrain import sites


def _photo(path, gps=True, time=True):
    """A gray JPEG with a position near Austin, Texas, in its metadata."""
    image = Image.fromarray(np.full((300, 400, 3), 120, np.uint8))
    exif = Image.Exif()
    if gps:
        exif[0x8825] = {
            1: "N", 2: (30.0, 16.0, 1.74), 3: "W", 4: (97.0, 44.0, 35.016),
            5: b"\x00", 6: 149.26,
        }
    if time:
        exif[0x8769] = {0x9003: "2026:05:17 10:22:31", 0x9011: "-05:00"}
    image.save(path, exif=exif)
    return path


def _ellipses(n=12, angle=30.0):
    """Ellipses 40 by 20 pixels, all turned the same way."""
    polygons = []
    for i in range(n):
        circle = Point(50 + 60 * (i % 6), 80 + 120 * (i // 6)).buffer(10)
        polygons.append(rotate(scale(circle, 2.0, 1.0), angle))
    return polygons


def test_location_is_read_from_the_photo(tmp_path):
    location = seg.read_photo_location(_photo(tmp_path / "a.jpg"))
    assert location["latitude"] == pytest.approx(30.26715, abs=1e-5)
    assert location["longitude"] == pytest.approx(-97.74306, abs=1e-5)
    assert location["altitude"] == pytest.approx(149.26)
    assert location["time"] == "2026-05-17T10:22:31-05:00"
    assert seg.read_photo_location(_photo(tmp_path / "b.jpg", gps=False)) is None


def test_position_zero_zero_is_no_location(tmp_path):
    image = Image.fromarray(np.zeros((8, 8, 3), np.uint8))
    exif = Image.Exif()
    exif[0x8825] = {1: "N", 2: (0.0, 0.0, 0.0), 3: "E", 4: (0.0, 0.0, 0.0)}
    image.save(tmp_path / "zero.jpg", exif=exif)
    assert seg.read_photo_location(tmp_path / "zero.jpg") is None


def test_site_is_added_and_read_back(tmp_path):
    photo = _photo(tmp_path / "bar one.jpg")
    folder = tmp_path / "collection"
    count, replaced = seg.add_site(folder, _ellipses(), photo, px_per_m=2000.0)
    assert (count, replaced) == (1, False)

    with open(folder / "sites.geojson") as stream:
        document = json.load(stream)
    assert document["type"] == "FeatureCollection"
    feature = document["features"][0]
    assert feature["geometry"]["type"] == "Point"
    assert feature["geometry"]["coordinates"] == pytest.approx(
        [-97.74306, 30.26715, 149.3], abs=1e-5)
    properties = feature["properties"]
    assert properties["name"] == "bar one"
    assert properties["grains"] == 12
    assert properties["unit"] == "mm"
    assert properties["pixels_per_mm"] == 2
    assert properties["time"] == "2026-05-17T10:22:31-05:00"
    # 40 by 20 pixels at 2 pixels per millimeter
    assert properties["d50_major"] == pytest.approx(20, rel=0.02)
    assert properties["d50_minor_weighted"] == pytest.approx(10, rel=0.02)
    assert properties["grains_with_direction"] == 12
    assert properties["alignment"] == pytest.approx(1, abs=0.01)
    assert properties["rayleigh_p"] < 0.05
    assert properties["thumbnail"] == "thumbnails/bar one.jpg"
    with Image.open(folder / "thumbnails" / "bar one.jpg") as picture:
        assert picture.size == (400, 300)

    with zipfile.ZipFile(folder / "sites.kmz") as archive:
        assert archive.namelist() == ["doc.kml", "thumbnails/bar one.jpg"]
        kml = archive.read("doc.kml").decode("utf-8")
    assert "<name>bar one</name>" in kml
    assert "12 grains" in kml
    assert "-97.74306" in kml and "mean direction" in kml

    table = seg.read_sites(folder)
    assert list(table["name"]) == ["bar one"]
    assert table["latitude"][0] == pytest.approx(30.26715, abs=1e-5)
    assert os.path.exists(table["thumbnail"][0])


def test_same_name_replaces_and_grain_objects_work(tmp_path):
    photo = _photo(tmp_path / "a.jpg", time=False)
    folder = tmp_path / "collection"
    seg.add_site(folder, _ellipses(), photo)
    image = np.asarray(Image.open(photo))
    grains = si.polygons_to_grains(_ellipses(6), image=image)
    count, replaced = seg.add_site(folder, grains, photo)
    assert (count, replaced) == (1, True)
    table = seg.read_sites(folder)
    assert table["grains"][0] == 6
    assert table["unit"][0] == "px"
    assert table["pixels_per_mm"][0] is None
    assert table["d50_major"][0] == pytest.approx(40, rel=0.02)
    count, replaced = seg.add_site(
        folder, grains, image, name="b/2", location=(46.5, 8.25))
    assert (count, replaced) == (2, False)
    assert os.path.exists(folder / "thumbnails" / "b_2.jpg")
    table = seg.read_sites(folder)
    assert table["altitude"][1] is None or np.isnan(table["altitude"][1])
    assert seg.remove_site(folder, "a") == 1
    assert not os.path.exists(folder / "thumbnails" / "a.jpg")
    with zipfile.ZipFile(folder / "sites.kmz") as archive:
        assert archive.namelist() == ["doc.kml", "thumbnails/b_2.jpg"]
    with pytest.raises(KeyError):
        seg.remove_site(folder, "a")


def test_refusals(tmp_path):
    folder = tmp_path / "collection"
    with pytest.raises(ValueError, match="no location"):
        seg.add_site(folder, _ellipses(), _photo(tmp_path / "a.jpg", gps=False))
    image = np.zeros((300, 400, 3), np.uint8)
    with pytest.raises(ValueError):
        seg.add_site(folder, _ellipses(), image, location=(30.0, -97.0))
    with pytest.raises(ValueError):
        seg.add_site(folder, _ellipses(), image, name="a")
    with pytest.raises(ValueError):
        seg.add_site(folder, [], image, name="a", location=(30.0, -97.0))
    with pytest.raises(ValueError):
        seg.add_site(folder, _ellipses(), image, name="a", location=(95.0, 0.0))
    # A file that is not a site file is left alone
    os.makedirs(folder, exist_ok=True)
    (folder / "sites.geojson").write_text('{"something": "else"}')
    with pytest.raises(ValueError, match="not a site file"):
        seg.add_site(folder, _ellipses(), image, name="a", location=(30.0, -97.0))
    assert (folder / "sites.geojson").read_text() == '{"something": "else"}'
    assert seg.read_sites(tmp_path / "nowhere").empty


def test_numbers_and_names():
    assert sites._significant(54.8449) == 54.84
    assert sites._significant(0.00123456) == 0.001235
    assert sites._significant(123456.0) == 123500
    assert sites._significant(0) == 0
    assert sites._safe_file_name("a/b:c") == "a_b_c"
    assert sites._safe_file_name(".hidden") == "photo.hidden"
    assert sites._format_size(123.4) == "123"
    assert sites._format_size(12.34) == "12.3"
    assert sites._format_size(None) == "–"
