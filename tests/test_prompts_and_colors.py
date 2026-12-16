"""Tests for windowed prompts and for coloring grains by a property."""
import matplotlib
import numpy as np
import pytest

import segmenteverygrain.interactions as si

matplotlib.use("Agg")


class FakePredictor:
    """Stands in for SAM: answers a prompt with a disk around it."""

    def __init__(self, radius: int = 20, speck: bool = False):
        self.radius = radius
        self.speck = speck
        self.set_calls = 0
        self.prompts = []
        self._features = None
        self._is_image_set = False
        self._orig_hw = None

    def set_image(self, image: np.ndarray):
        self.set_calls += 1
        self.shape = image.shape[:2]
        self._features = {"call": self.set_calls}
        self._is_image_set = True
        self._orig_hw = [self.shape]

    def predict(self, point_coords=None, point_labels=None, box=None,
                multimask_output=False):
        self.prompts.append((point_coords, point_labels, box))
        if point_coords is not None:
            x, y = point_coords[0]
        else:
            x, y = (box[0, 0] + box[0, 2]) / 2, (box[0, 1] + box[0, 3]) / 2
        rows, cols = np.mgrid[:self.shape[0], :self.shape[1]]
        mask = (cols - x) ** 2 + (rows - y) ** 2 <= self.radius ** 2
        if self.speck:
            mask[:3, :3] = True     # found before the disk by find_contours
            mask[1, 1] = False
        return mask[None].astype(np.float32), None, None


def _ellipse(cx: float, cy: float, a: float, b: float, angle: float = 0.,
             n: int = 120) -> si.Grain:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = a * np.cos(t), b * np.sin(t)
    c, s = np.cos(angle), np.sin(angle)
    return si.Grain(np.array([cx + c * x - s * y, cy + s * x + c * y]))


# Windowed prompts -----------------------------------------------------------

def test_small_image_is_embedded_whole():
    predictor = FakePredictor()
    prompter = si.ClickPrompter(predictor, np.zeros((300, 400, 3), np.uint8))
    assert predictor.set_calls == 1
    assert prompter.window == (0, 0, 400, 300)
    sx, sy = prompter.predict(points=[(100, 150)], point_labels=[True])
    assert predictor.set_calls == 1
    assert sx.mean() == pytest.approx(100, abs=1)
    assert sy.mean() == pytest.approx(150, abs=1)


def test_image_already_set_is_kept():
    image = np.zeros((300, 400, 3), np.uint8)
    predictor = FakePredictor()
    predictor.set_image(image)
    prompter = si.ClickPrompter(predictor, image)
    prompter.predict(points=[(100, 150)], point_labels=[True])
    assert predictor.set_calls == 1


def test_window_follows_clicks_on_large_image():
    image = np.zeros((3000, 5000, 3), np.uint8)
    predictor = FakePredictor()
    prompter = si.ClickPrompter(predictor, image, window_size=1000)
    # Nothing is embedded until the first click
    assert predictor.set_calls == 0 and prompter.window is None
    sx, sy = prompter.predict(points=[(2500, 1500)], point_labels=[True])
    assert prompter.window == (2000, 1000, 1000, 1000)
    assert predictor.shape == (1000, 1000)
    # The outline comes back in the coordinates of the whole image
    assert sx.mean() == pytest.approx(2500, abs=1)
    assert sy.mean() == pytest.approx(1500, abs=1)
    # SAM was given the point in the coordinates of the window
    np.testing.assert_allclose(predictor.prompts[-1][0], [[500, 500]])
    # A click well inside the window uses the same embedding
    sx, sy = prompter.predict(points=[(2700, 1300)], point_labels=[True])
    assert predictor.set_calls == 1
    assert sx.mean() == pytest.approx(2700, abs=1)
    # A click near the edge of the window moves it
    prompter.predict(points=[(2900, 1500)], point_labels=[True])
    assert predictor.set_calls == 2
    assert prompter.window == (2400, 1000, 1000, 1000)


def test_window_stays_inside_image():
    image = np.zeros((3000, 5000, 3), np.uint8)
    predictor = FakePredictor()
    prompter = si.ClickPrompter(predictor, image, window_size=1000)
    sx, sy = prompter.predict(points=[(30, 40)], point_labels=[True])
    assert prompter.window == (0, 0, 1000, 1000)
    assert sx.mean() == pytest.approx(30, abs=2)
    # Next to an edge of the image, a click near the window edge is fine
    prompter.predict(points=[(10, 700)], point_labels=[True])
    assert predictor.set_calls == 1
    prompter.predict(points=[(4990, 2990)], point_labels=[True])
    assert prompter.window == (4000, 2000, 1000, 1000)


def test_narrow_image_uses_full_width():
    image = np.zeros((6000, 500, 3), np.uint8)
    predictor = FakePredictor()
    prompter = si.ClickPrompter(predictor, image, window_size=1000)
    prompter.predict(points=[(250, 3000)], point_labels=[True])
    assert prompter.window == (0, 2500, 500, 1000)


def test_stale_embedding_is_replaced():
    image = np.zeros((3000, 5000, 3), np.uint8)
    predictor = FakePredictor()
    prompter = si.ClickPrompter(predictor, image, window_size=1000)
    prompter.predict(points=[(2500, 1500)], point_labels=[True])
    predictor.set_image(np.zeros((200, 200, 3), np.uint8))  # someone else
    sx, _ = prompter.predict(points=[(2500, 1500)], point_labels=[True])
    assert predictor.set_calls == 3
    assert predictor.shape == (1000, 1000)
    assert sx.mean() == pytest.approx(2500, abs=1)


def test_box_and_background_prompts():
    image = np.zeros((3000, 5000, 3), np.uint8)
    predictor = FakePredictor()
    prompter = si.ClickPrompter(predictor, image, window_size=1000)
    # A box larger than half the window gets a larger window
    box = np.array([2000, 1000, 2800, 1600])
    sx, sy = prompter.predict(box=box)
    assert prompter.window == (1600, 500, 1600, 1600)
    np.testing.assert_allclose(predictor.prompts[-1][2], [[400, 500, 1200, 1100]])
    assert sx.mean() == pytest.approx(2400, abs=1)
    assert sy.mean() == pytest.approx(1300, abs=1)
    # A background point far away is moved to the edge of the window
    prompter.predict(points=[(2500, 1500), (4900, 100)],
                     point_labels=[True, False])
    wx, wy, ww, wh = prompter.window
    np.testing.assert_allclose(
        predictor.prompts[-1][0], [[2500 - wx, 1500 - wy], [ww - 1, 0]])
    assert prompter.predict() == (None, None)


def test_longest_outline_is_kept():
    predictor = FakePredictor(speck=True)
    predictor.set_image(np.zeros((200, 200, 3), np.uint8))
    sx, sy = si.predict_from_prompts(
        predictor, points=[(100, 100)], point_labels=[True])
    assert sx.mean() == pytest.approx(100, abs=1)
    assert sx.max() - sx.min() == pytest.approx(40, abs=2)


# Colors ---------------------------------------------------------------------

def test_size_scale_is_logarithmic_and_clipped():
    values = np.concatenate([[1.], np.geomspace(10, 1000, 99), [1e5]])
    scale = si.GrainColorScale(values, 'major_axis_length')
    assert scale.log and scale.clipped and not scale.cyclic
    assert scale.low == pytest.approx(values[2])
    assert scale.high == pytest.approx(values[98])
    places = scale.place([1., scale.low, np.sqrt(scale.low * scale.high),
                          scale.high, 1e5, np.nan])
    np.testing.assert_allclose(places[:5], [0, 0, 0.5, 1, 1], atol=1e-9)
    assert np.isnan(places[5])
    colors = scale.colors([scale.low, np.nan])
    assert colors[0] == matplotlib.colormaps['viridis'](0.)
    assert colors[1] == si.UNMEASURED_COLOR


def test_linear_scale_and_fallbacks():
    scale = si.GrainColorScale(np.linspace(0.2, 0.8, 101), 'sphericity')
    assert not scale.log
    assert scale.place(0.5) == pytest.approx(0.5)
    # All values equal: the middle of the colors
    flat = si.GrainColorScale([3., 3., 3.], 'area')
    assert flat.place(3.) == pytest.approx(0.5)
    assert not flat.clipped
    # Few values: the percentiles are the extremes
    few = si.GrainColorScale([2., 8.], 'solidity')
    assert (few.low, few.high) == (2., 8.)
    # Unknown colormap and no values at all do not fail
    empty = si.GrainColorScale([], 'roundness', cmap='no_such_colormap')
    assert empty.colors([np.nan]) == [si.UNMEASURED_COLOR]


def test_direction_scale_is_cyclic():
    scale = si.GrainColorScale([10., 20.], 'major_axis_bearing')
    assert scale.cyclic and (scale.low, scale.high) == (0., 180.)
    np.testing.assert_allclose(scale.place([0., 90., 180., 270.]),
                               [0, 0.5, 0, 0.5])
    radians = si.GrainColorScale([0.1], 'orientation')
    np.testing.assert_allclose(
        radians.place([-np.pi / 2, 0., np.pi / 2]), [0, 0.5, 0], atol=1e-12)
    assert scale.cmap.name == si.DEFAULT_CYCLIC_COLORMAP


def test_property_values():
    grains = [_ellipse(100, 100, 40, 20), _ellipse(300, 100, 30, 29),
              _ellipse(500, 100, 90, 60, angle=0.5)]
    bearings = si.grain_property_values(grains, 'major_axis_bearing')
    assert bearings[0] == pytest.approx(90, abs=1)
    assert np.isnan(bearings[1])        # too round to have a direction
    assert np.isfinite(bearings[2])
    # Shape is measured when it is asked for
    assert 'roundness' not in grains[0].data
    roundness = si.grain_property_values(grains, 'roundness')
    assert np.isnan(roundness[0])       # less than 100 pixels across
    assert 0.8 < roundness[2] <= 1.
    assert np.isnan(si.grain_property_values(grains, 'no_such_thing')).all()


@pytest.fixture
def plot():
    image = np.full((1200, 1600, 3), 128, np.uint8)
    grains = [_ellipse(200 + 150 * i, 300, 20 + 10 * i, 15 + 5 * i)
              for i in range(8)]
    predictor = FakePredictor(radius=30)
    plot = si.GrainPlot(grains, image, predictor=predictor,
                        color_by='major_axis_length', prompt_window=500,
                        image_max_size=(600, 800))
    plot.activate()
    plot.canvas.draw()
    yield plot
    matplotlib.pyplot.close(plot.fig)


def test_plot_colors_by_property(plot):
    scale = plot.color_scale
    assert scale.name == 'major_axis_length' and scale.log
    assert plot.legend_ax is not None
    faces = [g.patch.get_facecolor() for g in plot.grains]
    assert faces[0][:3] == pytest.approx(scale.cmap(0.)[:3])
    assert faces[-1][:3] == pytest.approx(scale.cmap(1.)[:3])
    assert faces[0][3] == pytest.approx(0.6)
    # Selected grains keep the selection color until they are unselected
    grain = plot.grains[0]
    grain.select()
    plot.set_color_by('sphericity')
    assert plot.color_scale.name == 'sphericity'
    assert grain.patch.get_facecolor()[:3] == pytest.approx(matplotlib.colors.to_rgb('gold'))
    grain.select()
    expected = plot.color_scale.colors([grain.data['sphericity']])[0]
    assert grain.patch.get_facecolor()[:3] == pytest.approx(expected[:3])
    # Back to a color for each grain
    plot.set_color_by(None)
    assert plot.color_scale is None and plot.legend_ax is None
    # A property that no grain has
    plot.set_color_by('no_such_thing')
    assert plot.color_scale is None and plot.legend_ax is None


def test_plot_creates_grain_in_window(plot):
    assert plot.scale == pytest.approx(0.5)
    assert plot.prompter is not None and plot.prompter.window is None
    # A click at (1000, 800) in the image, in the display's coordinates
    plot.set_point((500, 400), True)
    grain = plot.create_grain()
    assert plot.prompter.window == (750, 550, 500, 500)
    assert grain.data['centroid-1'] == pytest.approx(1000, abs=1)
    assert grain.data['centroid-0'] == pytest.approx(800, abs=1)
    assert grain in plot.grains
    # The new grain is colored on the scale of the others
    expected = plot.color_scale.colors([grain.data['major_axis_length']])[0]
    assert grain.patch.get_facecolor()[:3] == pytest.approx(expected[:3])


def test_plot_without_window_uses_predictor_as_is():
    image = np.full((600, 800, 3), 128, np.uint8)
    predictor = FakePredictor()
    predictor.set_image(image)
    plot = si.GrainPlot([], image, predictor=predictor, prompt_window=None)
    assert plot.prompter is None
    plot.activate()
    plot.canvas.draw()
    plot.set_point((400, 300), True)
    grain = plot.create_grain()
    assert predictor.set_calls == 1
    assert grain.data['centroid-1'] == pytest.approx(400, abs=1)
    matplotlib.pyplot.close(plot.fig)


def _press(plot, key):
    """Press a key with the pointer in the middle of the axes."""
    x, y = plot.ax.transAxes.transform((0.5, 0.5))
    plot.onkey(matplotlib.backend_bases.KeyEvent(
        'key_press_event', plot.canvas, key, x, y))


def test_view_is_marked_as_finished_area(plot):
    # The image is shown at half size: this view is x 200-600, y 100-500
    plot.ax.set_xlim(99.5, 299.5)
    plot.ax.set_ylim(249.5, 49.5)
    plot.canvas.draw()
    _press(plot, 'a')
    assert len(plot.finished_areas) == 1
    assert plot.finished_areas[0] == pytest.approx((200, 100, 600, 500))
    patch = plot.finished_area_patches[0]
    assert patch in plot.ax.patches
    assert patch.get_bbox().bounds == pytest.approx((99.5, 49.5, 200, 200))
    # A given area is clipped to the image; a tiny one is refused
    assert plot.mark_finished_area((1500, 1000, 1700, 1300)) == (
        1500, 1000, 1600, 1200)
    assert plot.mark_finished_area((10, 10, 40, 400)) is None
    assert len(plot.finished_areas) == 2
    _press(plot, 'A')
    assert len(plot.finished_areas) == 1
    assert len(plot.finished_area_patches) == 1
    plot.clear_finished_areas()
    assert plot.finished_areas == [] and plot.finished_area_patches == []
    _press(plot, 'A')  # nothing to remove


def test_plot_learns_from_finished_areas(plot):
    import torch
    from segmenteverygrain.unet import UNet

    torch.manual_seed(0)
    model = UNet(base_filters=4)
    with pytest.raises(ValueError):
        plot.learn_from_finished_areas(model)
    plot.mark_finished_area((100, 150, 700, 450))
    tuned, summary = plot.learn_from_finished_areas(
        model, steps=2, batch_size=2, device='cpu')
    assert summary['steps'] == 2
    assert summary['labeled_pixels'] == 600 * 300
    assert summary['grain_pixels'] > 0
    assert tuned is not model
