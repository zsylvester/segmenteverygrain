"""Tests for grain shape and orientation measurements (grain_shape.py), the
shape columns of the grain summary, and the image size in grain files."""

import json
import math

import matplotlib
matplotlib.use('Agg')
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import shapely  # noqa: E402

import segmenteverygrain as seg  # noqa: E402
import segmenteverygrain.interactions as si  # noqa: E402
from segmenteverygrain import grain_shape  # noqa: E402
from segmenteverygrain.segmenteverygrain import _patch_origins  # noqa: E402

GRAINS_FILE = 'examples/interactive_edit/torrey_pines_grains.geojson'


def regular(sides: int, stretch: float = 1.0) -> np.ndarray:
    angles = 2 * np.pi * np.arange(sides) / sides
    return np.column_stack((np.cos(angles) * stretch, np.sin(angles)))


def inradius(polygon: np.ndarray) -> float:
    """Radius of the largest circle inside a convex polygon."""
    return shapely.maximum_inscribed_circle(shapely.Polygon(polygon), 1e-7).length


def rounded(polygon: np.ndarray, radii: list) -> np.ndarray:
    """A convex polygon (counterclockwise) with each corner rounded to a radius."""
    points = []
    n = len(polygon)
    for i in range(n):
        a, b, c, r = polygon[i - 1], polygon[i], polygon[(i + 1) % n], radii[i]
        u = (b - a) / np.hypot(*(b - a))
        v = (c - b) / np.hypot(*(c - b))
        turn = math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
        start = b - u * r * math.tan(turn / 2)
        center = start + r * np.array([-u[1], u[0]])
        start_angle = math.atan2(start[1] - center[1], start[0] - center[0])
        steps = max(int(turn * r / 0.2), 8)
        for step in range(steps + 1):
            angle = start_angle + turn * step / steps
            points.append(center + r * np.array([math.cos(angle), math.sin(angle)]))
    return np.array(points)


def rounded_case(polygon: np.ndarray, parts: list, diameter: float = 400.0):
    """A rounded polygon scaled to a diameter in pixels, and its roundness."""
    inner = inradius(polygon)
    radii = [parts[i % len(parts)] * inner for i in range(len(polygon))]
    outline = rounded(polygon, radii)
    center = outline.mean(axis=0)
    reach = np.hypot(*(outline - center).T).max()
    outline = (outline - center) * diameter / (2 * reach) + diameter / 2 + 20
    return outline, sum(radii) / len(radii) / inner


class TestShape:

    @pytest.mark.parametrize('sides,stretch', [(4, 1.0), (4, 2.0), (3, 1.0), (5, 1.0)])
    @pytest.mark.parametrize('part', [0.3, 0.5, 0.7])
    def test_roundness_of_rounded_polygons(self, sides, stretch, part):
        outline, truth = rounded_case(regular(sides, stretch), [part])
        shape = grain_shape.measure_shape(outline)
        assert shape.corner_roundness == pytest.approx(truth, abs=0.05)
        assert len(shape.corners) == sides
        assert shape.roundness == grain_shape.chart_roundness(shape.corner_roundness)

    def test_mixed_corners(self):
        outline, truth = rounded_case(regular(4), [0.2, 0.6, 0.2, 0.6])
        shape = grain_shape.measure_shape(outline)
        assert shape.corner_roundness == pytest.approx(truth, abs=0.05)

    def test_circle(self):
        angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        outline = 500 + 150 * np.column_stack((np.cos(angles), np.sin(angles)))
        shape = grain_shape.measure_shape(outline)
        assert shape.sphericity == pytest.approx(1, abs=0.01)
        assert shape.solidity == pytest.approx(1, abs=0.01)
        assert shape.roundness == pytest.approx(1, abs=0.02)
        assert shape.circumscribed_radius == pytest.approx(150, abs=0.1)
        assert shape.inscribed_center == pytest.approx((500, 500), abs=1)

    def test_rectangle_sphericity(self):
        outline = np.array([[0, 0], [400, 0], [400, 200], [0, 200]], dtype=float)
        shape = grain_shape.measure_shape(outline)
        # Inscribed diameter 200, circumscribed diameter the diagonal
        assert shape.sphericity == pytest.approx(math.sqrt(200 / math.hypot(400, 200)), abs=0.01)
        assert shape.solidity == pytest.approx(1, abs=1e-9)

    def test_solidity_of_concave_shape(self):
        outline = np.array(
            [[0, 0], [200, 0], [200, 100], [100, 100], [100, 200], [0, 200]], dtype=float)
        shape = grain_shape.measure_shape(outline)
        assert shape.solidity == pytest.approx(3 / 3.5, abs=1e-9)

    def test_outline_direction_and_closing_point(self):
        outline, _ = rounded_case(regular(5), [0.5])
        a = grain_shape.measure_shape(outline)
        b = grain_shape.measure_shape(np.vstack((outline, outline[:1]))[::-1])
        c = grain_shape.measure_shape(shapely.Polygon(outline))
        for other in (b, c):
            assert other.sphericity == pytest.approx(a.sphericity, abs=1e-3)
            assert other.roundness == pytest.approx(a.roundness, abs=0.02)

    def test_small_grain_has_no_roundness(self):
        outline, _ = rounded_case(regular(4), [0.5], diameter=60)
        shape = grain_shape.measure_shape(outline)
        assert shape.roundness is None and shape.corner_roundness is None
        assert 0 < shape.sphericity <= 1
        assert grain_shape.measure_shape(outline, min_roundness_diameter=50).roundness is not None

    def test_degenerate_outline(self):
        assert grain_shape.measure_shape(np.array([[0, 0], [1, 1], [2, 2]], dtype=float)) is None
        assert grain_shape.measure_shape(np.array([[0, 0], [1, 1]], dtype=float)) is None

    def test_chart_roundness(self):
        assert grain_shape.chart_roundness(1) == 1
        assert grain_shape.chart_roundness(0) == 0
        # Increasing, apart from the lowest values, which are all 0
        values = [grain_shape.chart_roundness(x) for x in np.linspace(0.15, 1, 18)]
        assert all(b > a for a, b in zip(values, values[1:]))
        # The chart's classes 0.1 and 0.9 are measured as 0.24 and 0.77
        assert grain_shape.chart_roundness(0.24) == pytest.approx(0.1, abs=0.15)
        assert grain_shape.chart_roundness(0.77) == pytest.approx(0.9, abs=0.15)

    def test_matches_app(self):
        # Roundness, sphericity, solidity and number of corners reported for
        # these grains by the shape-test tool of the SegmentEveryGrain apps.
        # The inscribed circle of the package (from shapely) can be slightly
        # larger than that of the apps, which moves the roundness and the
        # sphericity a little; the solidity and the corners are the same.
        reference = {
            68: (0.537, 0.803, 0.986, 3),
            83: (0.375, 0.668, 0.838, 3),
            88: (0.539, 0.671, 0.984, 3),
            94: (0.339, 0.831, 0.959, 5),
            96: (0.936, 0.902, 0.990, 4),
            100: (0.479, 0.761, 0.978, 4),
        }
        polygons = seg.read_polygons(GRAINS_FILE)
        for index, (roundness, sphericity, solidity, corners) in reference.items():
            shape = grain_shape.measure_shape(polygons[index])
            assert shape.roundness == pytest.approx(roundness, abs=5e-3)
            assert shape.sphericity == pytest.approx(sphericity, abs=5e-3)
            assert shape.solidity == pytest.approx(solidity, abs=6e-4)
            assert len(shape.corners) == corners

    def test_inscribed_circle_is_the_largest(self):
        # An L-shaped outline: the largest circle sits in the corner of the
        # L, with a radius of (2 - sqrt(2)) times the width of the arms.
        outline = np.array([(0, 0), (300, 0), (300, 100), (100, 100),
                            (100, 300), (0, 300)], dtype=float)
        circle = grain_shape._inscribed_circle(outline)
        assert circle[2] == pytest.approx(100 * (2 - math.sqrt(2)), abs=0.02)
        assert circle[0] == pytest.approx(circle[2], abs=0.05)
        assert circle[1] == pytest.approx(circle[2], abs=0.05)

    def test_outline_that_crosses_itself(self):
        # A bow tie: the larger of its two triangles is measured
        bow_tie = np.array([(0, 0), (200, 100), (200, 0), (0, 60)], dtype=float)
        circle = grain_shape._inscribed_circle(bow_tie)
        assert circle is not None and circle[2] > 0
        assert circle[0] > 75       # in the right-hand, larger triangle
        assert grain_shape._inscribed_circle(np.zeros((3, 2))) is None


class TestOrientation:

    def test_bearing(self):
        assert grain_shape.major_axis_bearing(0.0) == 0
        assert grain_shape.major_axis_bearing(np.pi / 4) == pytest.approx(135)
        assert grain_shape.major_axis_bearing(-np.pi / 4) == pytest.approx(45)
        assert grain_shape.major_axis_bearing(np.pi / 2) == pytest.approx(90)
        assert grain_shape.major_axis_bearing(-np.pi / 2) == pytest.approx(90)
        bearings = grain_shape.major_axis_bearing(np.linspace(-np.pi, np.pi, 101))
        assert np.all((bearings >= 0) & (bearings < 180))

    @pytest.mark.parametrize('bearing', [0, 30, 45, 90, 120, 170])
    def test_bearing_of_measured_grain(self, bearing):
        # A 4:1 rectangle whose long axis points `bearing` degrees clockwise
        # from the top of the image (x to the right, y down).
        angle = np.radians(bearing)
        along = np.array([np.sin(angle), -np.cos(angle)])
        across = np.array([np.cos(angle), np.sin(angle)])
        corners = [200 * along + 50 * across, 200 * along - 50 * across,
                   -200 * along - 50 * across, -200 * along + 50 * across]
        grain = si.Grain((np.array(corners) + 500).T)
        for raster in (False, True):
            if raster:
                grain.image = np.zeros((1000, 1000, 3), dtype=np.uint8)
            data = grain.measure(raster=raster)
            difference = (data['major_axis_bearing'] - bearing + 90) % 180 - 90
            assert abs(difference) < 0.5
            assert data['axis_ratio'] == pytest.approx(0.25, abs=0.01)

    def test_parallel_axes(self):
        n = 50
        stats = grain_shape.orientation_statistics(
            np.full(n, -np.radians(35)), np.full(n, 2.0), np.full(n, 1.0))
        assert stats.count == stats.total == n
        assert stats.mean_direction == pytest.approx(35)
        assert stats.alignment == pytest.approx(1)
        assert stats.p_value < 0.001 and stats.has_preferred_direction
        assert stats.bins.sum() == pytest.approx(1)
        assert stats.bins[3] == pytest.approx(1)

    def test_mean_across_the_top(self):
        # 170 and 10 degrees average to 0 (or 180), not 90
        stats = grain_shape.orientation_statistics(
            -np.radians([170, 10]), [2, 2], [1, 1])
        assert min(stats.mean_direction, 180 - stats.mean_direction) == pytest.approx(0, abs=1e-6)

    def test_uniform_axes(self):
        bearings = np.arange(1, 180, 2.0)
        stats = grain_shape.orientation_statistics(
            -np.radians(bearings), np.full(len(bearings), 2.0), np.ones(len(bearings)))
        assert stats.alignment == pytest.approx(0, abs=1e-9)
        assert stats.p_value == pytest.approx(1, abs=1e-6)
        assert not stats.has_preferred_direction
        assert stats.bins == pytest.approx(np.full(18, 1 / 18))

    def test_equant_grains_are_left_out(self):
        stats = grain_shape.orientation_statistics(
            [0.1, 0.2, 0.3], [2.0, 1.1, 1.0], [1.0, 1.0, 0.0])
        assert stats.total == 3 and stats.count == 1
        assert grain_shape.orientation_statistics([0.1], [1.0], [1.0]) is None

    def test_weights(self):
        rng = np.random.default_rng(0)
        orientation = rng.uniform(-np.pi / 2, np.pi / 2, 200)
        major, minor = np.full(200, 2.0), np.ones(200)
        weights = np.ones(200)
        weights[0] = 1e6
        stats = grain_shape.orientation_statistics(orientation, major, minor, weights=weights)
        # One grain carries the weight: its direction, but no significance
        assert stats.mean_direction == pytest.approx(
            grain_shape.major_axis_bearing(orientation[0]), abs=0.1)
        assert stats.alignment > 0.99
        assert stats.p_value > 0.05
        equal = grain_shape.orientation_statistics(orientation, major, minor)
        same = grain_shape.orientation_statistics(orientation, major, minor, weights=np.full(200, 3.0))
        assert same.p_value == pytest.approx(equal.p_value)

    def test_rose_diagram(self):
        import matplotlib.pyplot as plt
        stats = grain_shape.orientation_statistics(
            -np.radians([20, 25, 30, 35, 28, 31, 150]), np.full(7, 2.0), np.ones(7))
        ax = grain_shape.plot_rose_diagram(stats)
        assert ax.name == 'polar'
        assert len(ax.patches) == 2 * len(stats.bins)
        plt.close(ax.figure)


class TestSummaryAndFiles:

    @classmethod
    def setup_class(cls):
        cls.image = si.load_image('examples/torrey_pines.jpg')
        cls.grains = si.load_grains(GRAINS_FILE, image=cls.image)[60:100]
        for grain in cls.grains:
            grain.measure()

    def test_summary_columns(self):
        assert 'sphericity' not in self.grains[0].data
        plain = si.get_summary(self.grains, shape=False)
        assert list(plain.columns[-2:]) == ['major_axis_bearing', 'axis_ratio']
        summary = si.get_summary(self.grains)
        assert list(summary.columns[-5:]) == [
            'major_axis_bearing', 'axis_ratio', 'sphericity', 'solidity', 'roundness']
        assert summary['sphericity'].between(0, 1).all()
        assert summary['solidity'].between(0, 1).all()
        assert summary['axis_ratio'].between(0, 1).all()
        assert summary['major_axis_bearing'].between(0, 180, inclusive='left').all()
        # Roundness only for grains that are large enough
        assert summary['roundness'].isna().any() and summary['roundness'].notna().any()
        assert summary['roundness'].dropna().between(0, 1).all()
        # Shape measures do not depend on the units
        scaled = si.get_summary(self.grains, px_per_m=1000.)
        for column in summary.columns[-5:]:
            np.testing.assert_allclose(
                scaled[column].astype(float), summary[column].astype(float), equal_nan=True)
        assert scaled['area'].iloc[0] == pytest.approx(summary['area'].iloc[0] / 1e6)

    def test_image_size_round_trip(self, tmp_path):
        fn = str(tmp_path / 'grains.geojson')
        si.save_grains(fn, self.grains)
        height, width = self.image.shape[:2]
        with open(fn) as f:
            assert json.load(f)['image_size'] == [width, height]
        same = si.load_grains(fn, image=self.image)
        np.testing.assert_allclose(same[0].xy, self.grains[0].xy)
        # A copy of the image at half the size: the grains are fitted to it
        half = self.image[::2, ::2]
        fitted = si.load_grains(fn, image=half)
        np.testing.assert_allclose(fitted[0].xy[0], self.grains[0].xy[0] * half.shape[1] / width)
        np.testing.assert_allclose(fitted[0].xy[1], self.grains[0].xy[1] * half.shape[0] / height)
        # Another picture (different proportions): left as they are
        other = si.load_grains(fn, image=self.image[:, :width // 2])
        np.testing.assert_allclose(other[0].xy, self.grains[0].xy)
        # No image: left as they are
        np.testing.assert_allclose(si.load_grains(fn)[0].xy, self.grains[0].xy)

    def test_file_without_image_size(self, tmp_path):
        fn = str(tmp_path / 'grains.geojson')
        polygons = [g.polygon for g in self.grains]
        seg.save_polygons(polygons, fn)
        with open(fn) as f:
            assert 'image_size' not in json.load(f)
        read = seg.read_polygons(fn, image_size=(10, 10))
        assert read[0].equals(polygons[0])


@pytest.mark.parametrize('length', [500, 1500, 2000, 2001, 3699, 3700, 3701, 5400, 9000])
def test_patch_origins(length):
    patch_size, step_size = 2000, 1700
    origins = list(_patch_origins(length, patch_size, step_size))
    assert origins[0] == 0
    # The image is covered, and no patch lies within the previous one
    assert origins[-1] + patch_size >= length
    if len(origins) > 1:
        assert origins[-2] + patch_size < length


def test_patch_origins_exact_fit():
    assert list(_patch_origins(2000, 2000, 1700)) == [0]
    assert list(_patch_origins(3700, 2000, 1700)) == [0, 1700]
