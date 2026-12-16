# Standard imports
import copy
# Pip imports
from PIL import Image
import logging
import matplotlib as mpl
import matplotlib.style as mplstyle
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.widgets as mwidgets
import numpy as np
import pandas as pd
import rasterio.features
import sam2.sam2_image_predictor
import shapely
import skimage
from tqdm import tqdm
# Local imports
import segmenteverygrain
from .segmenteverygrain import _REGIONPROPS_NEW_NAMES, _rename_regionprops_columns
from . import grain_shape

# Images larger than this will be downscaled
# 4k resolution is (2160, 4096)
IMAGE_MAX_SIZE = np.asarray((2160, 4096))

# Init logger
logger = logging.getLogger(__name__)

# Speed up rendering a little?
mplstyle.use('fast')

# Default colormap for grain visualization
DEFAULT_COLORMAP = 'tab20'
# Default colormaps when grains are colored by a property
DEFAULT_PROPERTY_COLORMAP = 'viridis'
DEFAULT_CYCLIC_COLORMAP = 'hsv'
# Color of grains for which the property is not available
UNMEASURED_COLOR = (0.5, 0.5, 0.5, 1.0)
# Properties that are directions of an axis: {name: period}
CYCLIC_PROPERTIES = {'orientation': np.pi, 'major_axis_bearing': 180.}
# Properties that are colored on a logarithmic scale: {name: dimensionality}
SIZE_PROPERTIES = {
    'area': 2,
    'major_axis_length': 1,
    'minor_axis_length': 1,
    'perimeter': 1}
# Properties that are measured from the outline by Grain.measure_shape()
SHAPE_PROPERTIES = ('sphericity', 'solidity', 'roundness')
# Grains less elongated than this have no direction to color
MIN_ELONGATION = 1.2
# Side of the window given to SAM around a prompt, in pixels
PROMPT_WINDOW_SIZE = 2000

# HACK: Bypass large image restriction
Image.MAX_IMAGE_PIXELS = None

# HACK: Don't reset zoom level when pressing 'c' to create a grain
if 'c' in mpl.rcParams['keymap.back']:
    mpl.rcParams['keymap.back'].remove('c')

# HACK: Attach parent grain reference to the mpatches.Polygon class
# Makes it easy to use matplotlib "pick" event when clicking on a grain
mpatches.Polygon.grain = None


class Grain(object):
    ''' Stores data and plot representation for a single grain. '''

    def __deepcopy__(self, memo: dict):
        ''' Custom deepcopy. Avoids copying the reference image. '''
        # Create a new Grain instance
        new_grain = self.__class__(self.xy.copy())
        # Copy all attributes except for the image
        for k, v in self.__dict__.items():
            if k != 'image':
                setattr(new_grain, k, copy.deepcopy(v, memo))
        return new_grain

    def __init__(self, xy: np.ndarray, image: np.ndarray = None):
        '''
        Parameters
        ----------
        xy : list of (x, y) tuples
            Coordinates to draw this grain as a polygon.
        image : np.ndarray (optional)
            Image in which grain was detected. Used to measure color info.
        '''

        # Input
        self.image = image
        self.xy = np.array(xy)

        # Metrics
        self.data = None
        # Metrics to calculate {name: dimensionality, for unit conversion}
        self.region_props = {
            'area': 2,
            'centroid': 0,
            'major_axis_length': 1,
            'minor_axis_length': 1,
            'orientation': 0,
            'perimeter': 1,
            'max_intensity': 0,
            'mean_intensity': 0,
            'min_intensity': 0
        }

        # Display
        self.default_props = {
            'alpha': 0.6
            # facecolor is set when patch is created
        }
        self.selected_props = {
            'alpha': 1.0,
            'facecolor': 'gold'
        }
        self.axes = []
        self.patch = None
        self.selected = False

    @property
    def polygon(self) -> shapely.Polygon:
        ''' 
        Return a shapely.Polygon representing the matplotlib patch.

        Returns
        -------
        shapely.Polygon
            Polygon representing the boundaries of this grain.
        '''
        return shapely.Polygon(self.xy.T)

    def measure(self, raster: bool = False) -> pd.Series:
        '''
        Calculate grain information from image and matplotlib patch.
        Overwrites self.data.

        Parameters
        ----------
        raster : bool
            Whether to use the "old" method of measuring grain properties.
            If True, will measure all properties from a raster representation.
            If False, will prefer measurements directly from grain coords.

        Returns
        -------
        self.data : pd.Series
            Row for a DataFrame containing computed grain info.
        '''
        image = self.image
        poly = self.polygon
        props = self.region_props.keys()
        # Old method
        if raster:
            # Get rasterized shape
            rasterized = rasterio.features.rasterize(
                [poly], out_shape=image.shape[:2])
            # Calculate region properties
            data = pd.DataFrame(skimage.measure.regionprops_table(
                rasterized, intensity_image=image,
                properties=[_REGIONPROPS_NEW_NAMES.get(p, p) for p in props]))
            data = _rename_regionprops_columns(data)
            # Convert to row of pd.DataFrame
            if len(data):
                data = data.iloc[0]
            else:
                # TODO: Diagnose why this happens sometimes
                logger.error(f'MEASURE ERROR {pd.DataFrame(data)}')
                data = pd.Series()
        # New method, formatted to match output of old method
        else:
            data = {}
            # Size and location
            poly_metrics = measure_polygon(poly)
            if 'area' in props:
                data['area'] = poly_metrics['area']
            if 'centroid' in props:
                data['centroid-0'], data['centroid-1'] = poly_metrics['centroid']
            if 'perimeter' in props:
                data['perimeter'] = poly.length
            # Orientation and major/minor axes of best-fit ellipse
            for k, v in measure_ellipse(poly_metrics).items():
                if k in props:
                    data[k] = v
            # Color information (mean, max, min of each channel)
            if isinstance(image, np.ndarray):
                for k, v in measure_color(image, poly).items():
                    if k[:-2] in props:
                        data[k] = v
            # Convert to row of pd.DataFrame
            data = pd.Series(data)
        # Direction of the major axis and ratio of the axes
        if {'orientation', 'major_axis_length', 'minor_axis_length'} <= set(data.keys()):
            data['major_axis_bearing'] = grain_shape.major_axis_bearing(
                data['orientation'])
            data['axis_ratio'] = (
                data['minor_axis_length'] / data['major_axis_length']
                if data['major_axis_length'] > 0 else np.nan)
        # Save and return results
        self.data = data
        return data

    def measure_shape(self) -> pd.Series:
        '''
        Measure the shape of the grain outline and add the results to
        self.data: Riley's sphericity, solidity, and Wadell's roundness
        (NaN for grains less than 100 pixels across). The grain is measured
        first if it has not been. See :func:`segmenteverygrain.measure_shape`.

        Returns
        -------
        self.data : pd.Series
            Row for a DataFrame containing computed grain info.
        '''
        if self.data is None:
            self.measure()
        measured = grain_shape.measure_shape(self.xy.T)
        roundness = None if measured is None else measured.roundness
        self.data['sphericity'] = np.nan if measured is None else measured.sphericity
        self.data['solidity'] = np.nan if measured is None else measured.solidity
        self.data['roundness'] = np.nan if roundness is None else roundness
        return self.data

    def convert_units(self, scale: float) -> pd.Series:
        '''
        Return grian measurements scaled by a given factor.

        Parameters
        ----------
        scale : float
            Factor by which to scale grain properties.

        Returns
        -------
        data : pd.Series
            Rescaled grain measurements.
        '''
        # Skip if no measurement data exists
        if type(self.data) is type(None):
            return
        # For each type of measured value,
        data = self.data.copy()
        for k, dim in self.region_props.items():
            # If the value has any length dimensions associated with it
            if dim:
                # Scale those values by the number of length dimensions
                for col in [c for c in data.keys() if k in c]:
                    data[col] *= scale ** dim
        return data

    def erase(self):
        ''' Remove plot representation. '''
        # Remove patch
        self.patch.remove()
        # Remove axes, if drawn
        for a in self.axes:
            a.remove()

    def select(self) -> bool:
        '''
        Toggle whether grain is selected/unselected in a plot.

        Returns
        -------
        self.selected : bool
            True if this grain is now selected.
        '''
        self.selected = not self.selected
        self.patch.update(
            self.selected_props if self.selected else self.default_props)
        return self.selected

    # Drawing ----------------------------------------------------------------
    def draw_axes(self,
                  ax: mpl.axes.Axes,
                  scale: float = 1.) -> list[mpl.artist]:
        '''
        Draw centroid and major/minor axes on the provided matplotlib axes.

        Parameters
        ----------
        ax : matplotlib.Axes
            Axes instance on which to draw the grain properties.
        scale : float
            Scaling factor, useful with downscaled GrainPlots.

        Returns
        -------
        artists : { name : artist }
            Dict of Matplotlib artists, named by property that they represent.
        '''
        # Remove previously-drawn axes, if any
        for a in self.axes:
            a.remove()
        # Compute grain data if it hasn't been done already
        data = self.measure() if self.data is None else self.data
        # Centroid
        x0, y0 = data['centroid-1'] * scale, data['centroid-0'] * scale
        axes = ax.plot(x0, y0, '.k')
        # Major axis
        orientation = data['orientation']
        x = x0 - np.sin(orientation) * 0.5 * data['major_axis_length'] * scale
        y = y0 - np.cos(orientation) * 0.5 * data['major_axis_length'] * scale
        axes += ax.plot((x0, x), (y0, y), '-k', zorder=1e10)
        # Minor axis
        x = x0 + np.cos(orientation) * 0.5 * data['minor_axis_length'] * scale
        y = y0 - np.sin(orientation) * 0.5 * data['minor_axis_length'] * scale
        axes += ax.plot((x0, x), (y0, y), '-k', zorder=1e10)
        # Save and return list of drawn artists
        self.axes = axes
        return axes

    def draw_patch(self, ax: mpl.axes.Axes, scale: float = 1., animated: bool = True) -> mpatches.Polygon:
        '''
        Draw this grain on the provided matplotlib axes and save the result.

        Parameters
        ----------
        ax : matplotlib.Axes
            Axes instance on which to draw this grain.
        scale : float
            Scaling factor, useful with downscaled GrainPlots.
        animated : bool
            Whether the patch should be animated (for blitting). Set to False
            for environments that don't support blitting (e.g., Colab).

        Returns
        -------
        patch
            Object representing this grain on the plot.
        '''

        # Compute grain data if it hasn't been done already
        data = self.measure() if self.data is None else self.data
        # Create patch (filled polygon)
        (patch,) = ax.fill(
            *(self.xy * scale),
            edgecolor='black',
            linewidth=2.0,
            picker=True,
            animated=animated,
            **self.default_props)
        # HACK: Save reference to parent grain within the patch itself
        patch.grain = self
        # Save assigned color (for select/unselect)
        self.default_props['facecolor'] = patch.get_facecolor()
        # Save and return reference to drawn patch
        self.patch = patch
        return patch


class GrainColorScale(object):
    '''
    Maps the values of a grain property to colors.

    Sizes (area, axis lengths, perimeter) are placed on a logarithmic scale,
    directions (orientation, major axis bearing) on a cyclic one, and
    everything else on a linear scale. The ends of the logarithmic and linear
    scales are percentiles of the values, so that a few stray grains do not
    use up the colors; grains beyond them take the end colors.
    '''

    def __init__(self,
                 values: np.ndarray,
                 name: str,
                 cmap: str = None,
                 percentiles: tuple[float, float] = (2., 98.)):
        '''
        Parameters
        ----------
        values : np.ndarray
            Values of the property that set the range of the scale.
            Values that are not finite are ignored.
        name : str
            Name of the property (e.g., 'major_axis_length').
        cmap : str, optional
            Name of a matplotlib colormap. Defaults to 'hsv' for
            directions and 'viridis' for other properties.
        percentiles : (float, float), default (2, 98)
            Percentiles of the values at the two ends of the colors.
        '''
        self.name = name
        self.cyclic = name in CYCLIC_PROPERTIES
        if cmap is None:
            cmap = (DEFAULT_CYCLIC_COLORMAP if self.cyclic
                    else DEFAULT_PROPERTY_COLORMAP)
        try:
            self.cmap = plt.get_cmap(cmap)
        except ValueError:
            logger.warning(f'Unknown colormap "{cmap}", using a default.')
            self.cmap = plt.get_cmap(
                DEFAULT_CYCLIC_COLORMAP if self.cyclic
                else DEFAULT_PROPERTY_COLORMAP)
        values = np.asarray(values, dtype=float).ravel()
        values = np.sort(values[np.isfinite(values)])
        self.log = (name in SIZE_PROPERTIES
                    and len(values) > 0 and values[0] > 0)
        self.clipped = False
        if self.cyclic:
            # One full turn of the axis: -pi/2..pi/2 or 0..180 degrees
            period = CYCLIC_PROPERTIES[name]
            self.low = -period / 2 if name == 'orientation' else 0.
            self.high = self.low + period
        elif len(values) == 0:
            self.low, self.high = 0., 1.
        else:
            # Nearest-rank percentiles
            n = len(values) - 1
            low = values[int(round(n * percentiles[0] / 100.))]
            high = values[int(round(n * percentiles[1] / 100.))]
            narrow = (high <= low * 1.001) if self.log else (high <= low)
            if narrow:
                low, high = values[0], values[-1]
            self.low, self.high = float(low), float(high)
            self.clipped = bool(values[0] < low or values[-1] > high)

    def place(self, values: np.ndarray) -> np.ndarray:
        '''
        Where values fall between the two ends of the scale.

        Parameters
        ----------
        values : np.ndarray
            Values of the property.

        Returns
        -------
        places : np.ndarray
            Numbers between 0 and 1; NaN for values that are not finite.
        '''
        values = np.asarray(values, dtype=float)
        places = np.full(values.shape, np.nan)
        ok = np.isfinite(values)
        if self.cyclic:
            span = self.high - self.low
            places[ok] = np.mod(values[ok] - self.low, span) / span
            return places
        if self.log:
            ok &= values > 0
            span = np.log(self.high / self.low)
            offset = np.log(values[ok] / self.low)
        else:
            span = self.high - self.low
            offset = values[ok] - self.low
        if span > 1e-12:
            places[ok] = np.clip(offset / span, 0., 1.)
        else:
            places[ok] = 0.5
        return places

    def colors(self, values: np.ndarray) -> list:
        '''
        Colors of the given values.

        Parameters
        ----------
        values : np.ndarray
            Values of the property.

        Returns
        -------
        colors : list
            RGBA tuples; gray for values that are not finite.
        '''
        places = np.atleast_1d(self.place(values))
        return [UNMEASURED_COLOR if np.isnan(p) else self.cmap(float(p))
                for p in places]


def grain_property_values(grains: list, name: str) -> np.ndarray:
    '''
    Values of a property of the grains, for coloring them.

    Grains are measured if they have not been, and their shape is measured
    if a shape property ('sphericity', 'solidity', 'roundness') is asked for.
    Directions are only given for grains whose major axis is at least 1.2
    times the minor axis; a rounder grain has no direction to speak of.

    Parameters
    ----------
    grains : list
        List of Grain objects.
    name : str
        Name of the property.

    Returns
    -------
    values : np.ndarray
        One value for each grain; NaN where the property is not available.
    '''
    values = np.full(len(grains), np.nan)
    for i, grain in enumerate(grains):
        data = grain.measure() if grain.data is None else grain.data
        if name in SHAPE_PROPERTIES and name not in data:
            data = grain.measure_shape()
        value = data.get(name, np.nan)
        if name in CYCLIC_PROPERTIES:
            major = data.get('major_axis_length', np.nan)
            minor = data.get('minor_axis_length', np.nan)
            if not (minor > 0 and major / minor >= MIN_ELONGATION):
                value = np.nan
        try:
            values[i] = float(value)
        except (TypeError, ValueError):
            pass
    return values


class ClickPrompter(object):
    '''
    Outlines grains from prompts on images of any size.

    SAM sees its input scaled to 1024 x 1024 pixels. Giving it a whole large
    image, or a long narrow one such as a core scan, squeezes the grains, and
    the masks come back coarse. So SAM is given a square window around the
    prompts instead, of the size of the patches that the automatic
    segmentation of large images uses. An image that fits in one window is
    used whole.

    The window is kept while the prompts stay well inside it, so that only
    the first prompt in a new part of the image waits for the image encoder.
    '''

    def __init__(self,
                 predictor: sam2.sam2_image_predictor.SAM2ImagePredictor,
                 image: np.ndarray,
                 window_size: int = PROMPT_WINDOW_SIZE):
        '''
        Parameters
        ----------
        predictor : sam2.sam2_image_predictor.SAM2ImagePredictor
            SAM 2.1 predictor. If the image fits in one window and the
            predictor already holds an image of that size (set with
            ``predictor.set_image(image)``), that embedding is used.
        image : np.ndarray
            The whole image.
        window_size : int, default 2000
            Side of the window, in image pixels.
        '''
        self.predictor = predictor
        self.image = image
        self.window_size = int(window_size)
        self.window = None      # (x, y, width, height) held by the predictor
        self._features = None   # The predictor's embedding of that window
        height, width = image.shape[:2]
        if width <= self.window_size and height <= self.window_size:
            held = getattr(predictor, '_orig_hw', None)
            if (getattr(predictor, '_is_image_set', False) and held
                    and tuple(held[-1]) == (height, width)):
                # Trust the image that is already set, as before
                self.window = (0, 0, width, height)
                self._features = getattr(predictor, '_features', None)
            else:
                # Embed right away, so that the first click answers quickly
                self._set_window((0, 0, width, height))

    def _span(self, center: float, limit: int, side: int) -> tuple[int, int]:
        ''' Start and length of a window along one axis of the image. '''
        if limit <= side:
            return 0, limit
        start = int(round(center)) - side // 2
        return min(max(start, 0), limit - side), side

    def _holds(self, window: tuple, points: np.ndarray) -> bool:
        '''
        True if the points are far enough from every edge of the window
        that is not also an edge of the image.
        '''
        height, width = self.image.shape[:2]
        wx, wy, ww, wh = window
        margin = self.window_size // 4
        x, y = points[:, 0] - wx, points[:, 1] - wy
        if np.any((x < 0) | (y < 0) | (x > ww) | (y > wh)):
            return False
        if wx > 0 and np.any(x < margin):
            return False
        if wy > 0 and np.any(y < margin):
            return False
        if wx + ww < width and np.any(x > ww - margin):
            return False
        if wy + wh < height and np.any(y > wh - margin):
            return False
        return True

    def _is_current(self) -> bool:
        ''' True if the predictor still holds the window set here. '''
        if self.window is None:
            return False
        features = getattr(self.predictor, '_features', None)
        return self._features is None or features is self._features

    def _set_window(self, window: tuple):
        ''' Give the predictor a window of the image. '''
        wx, wy, ww, wh = window
        patch = np.ascontiguousarray(self.image[wy:wy + wh, wx:wx + ww])
        self.predictor.set_image(patch)
        self.window = window
        self._features = getattr(self.predictor, '_features', None)

    def predict(self,
                box: np.ndarray = None,
                points: list = None,
                point_labels: list = None) -> tuple:
        '''
        Outline the grain described by prompts given in image coordinates.

        The window is placed around the foreground points and the box;
        prompts outside it are moved to its edge.

        Parameters
        ----------
        box : np.ndarray, optional
            Selection box, as [xmin, ymin, xmax, ymax].
        points : list, optional
            Prompt coordinates, as [(x1, y1), (x2, y2)...].
        point_labels : list, optional
            Bool values for each point, True if inside the grain.

        Returns
        -------
        sx, sy : np.ndarray
            Coordinates of the outline in the image, or (None, None) if
            no grain was found.
        '''
        if points is None and box is None:
            return None, None
        # Points that the window has to hold
        anchors = []
        if points is not None:
            points = np.asarray(points, dtype=float).reshape(-1, 2)
            labels = np.asarray(point_labels, dtype=bool)
            anchors.append(points[labels] if labels.any() else points)
        if box is not None:
            box = np.asarray(box, dtype=float)
            anchors.append(box.reshape(2, 2))
        anchors = np.concatenate(anchors)
        low, high = anchors.min(axis=0), anchors.max(axis=0)
        extent = float((high - low).max())
        # Find or make the window
        height, width = self.image.shape[:2]
        window = self.window
        reuse = self._is_current()
        if reuse:
            # Large enough for the prompts, or the whole image along an axis
            reuse = (window[2] >= min(2 * extent, width)
                     and window[3] >= min(2 * extent, height)
                     and self._holds(window, anchors))
        if not reuse:
            side = max(self.window_size, int(np.ceil(2 * extent)))
            center = (low + high) / 2
            wx, ww = self._span(center[0], width, side)
            wy, wh = self._span(center[1], height, side)
            window = (wx, wy, ww, wh)
            self._set_window(window)
        wx, wy, ww, wh = window
        # Prompts in the coordinates of the window
        offset = np.array([wx, wy], dtype=float)
        limit = np.array([ww - 1, wh - 1], dtype=float)
        if points is not None:
            points = np.clip(points - offset, 0, limit)
        if box is not None:
            box = np.clip(box.reshape(2, 2) - offset, 0, limit).ravel()
        sx, sy = predict_from_prompts(
            predictor=self.predictor,
            box=box,
            points=points,
            point_labels=point_labels)
        if sx is None or sy is None:
            return None, None
        return sx + wx, sy + wy


class GrainPlot(object):
    ''' 
    Interactive plot to create, delete, and merge grains.
    
    Mouse Controls:
    - Left-click on mask-free area: Create grain immediately (auto-create)
    - Left-click on existing grain: Select/unselect grain
    - Right-click on mask-free area: Add background prompt and create grain
    - Alt + Left-click: Add foreground prompt (hold Alt for multiple prompts)
    - Alt + Right-click: Add background prompt (hold Alt for multiple prompts)
    - Shift+Left-click: Show grain measurement info (alternative to middle-click)
    - Shift+Left-drag: Draw scale bar line (red line shows the scale reference)
    - Middle-click: Show grain measurement info
    
    Keyboard Controls:
    - Alt (hold): Enable multiple prompt mode (click to place prompts, release Alt to create)
    - M: Merge selected grains
    - Shift (hold): Enable scale bar drawing mode
    - Ctrl (hold): Hide all grain segmentations temporarily
    - C: Create grain from existing prompts (alternative to auto-create)
    - D/Delete: Delete selected grains
    - Z: Undo last created grain
    - A: Mark the part of the image in view as a finished area
    - Shift+A: Remove the last finished area
    - Escape: Clear all selections and prompts

    A finished area is a rectangle in which every grain is outlined; the
    U-Net model can learn the image from such areas (see
    ``mark_finished_area`` and ``learn_from_finished_areas``).

    Grains can be colored by one of their properties (``color_by``); the
    colors can be changed later with ``set_color_by``. On images larger than
    ``prompt_window`` pixels, new grains are outlined by giving SAM a window
    of the image around the click instead of the whole image.
    '''

    def __init__(self,
                 grains: list = [],
                 image: np.ndarray = None,
                 predictor: sam2.sam2_image_predictor.SAM2ImagePredictor = None,
                 blit: bool = True,
                 px_per_m: float = 1.,       # px/m
                 scale_m: float = 1.,        # m
                 minspan: int = 10,          # px
                 image_alpha: float = 1.,
                 image_max_size: tuple[float, float] = IMAGE_MAX_SIZE,
                 color_palette: str = None,  # Matplotlib colormap name
                 color_by: str = None,       # Property to color grains by ('major_axis_length', 'minor_axis_length', 'area', etc.)
                 prompt_window: int = PROMPT_WINDOW_SIZE,  # px
                 **kwargs):
        '''
        Parameters
        ----------
        grains : list
            List of grains with xy data to plot over the backround image.
        image : np.ndarray
            Image under analysis, displayed behind identified grains.
        predictor : sam2.sam2_image_predictor.SAM2ImagePredictor
            SAM 2.1 predictor used to create new grains.
        blit : bool, default True
            Whether to use blitting (much faster, potentially buggy).
        px_per_m : float, default 1.0
            Pixels per meter for unit conversion.
        scale_m : float, default 1.0
            Length of any scale bar represented in the image, in meters.
        minspan : int, default 10
            Minimum size for box selector tool.
        image_alpha : float, default 1.0
            Alpha value for background image, passed to imshow().
        image_max_size : (y, x)
            Images larger than this will be downscaled for display.
            Grain creation and measurement will still use the full image.
        color_palette : str, optional
            Name of any valid matplotlib colormap for grain visualization
            (e.g., 'tab20', 'Set3', 'Paired', 'viridis', 'magma', 'plasma',
            'twilight', 'hsv', etc.). Without ``color_by``, colors are
            randomly sampled from the colormap for visual variety, and the
            default is 'tab20'. With ``color_by``, the default is 'viridis',
            or 'hsv' (a cyclic colormap) for directions.
        color_by : str, optional
            Property to use for coloring grains: any column of the grain
            summary, e.g. 'major_axis_length', 'minor_axis_length', 'area',
            'perimeter', 'axis_ratio', 'major_axis_bearing', 'orientation',
            'sphericity', 'solidity', 'roundness'. Sizes are colored on a
            logarithmic scale and other properties on a linear one, between
            the 2nd and 98th percentiles of the grains; directions are
            colored on a cyclic scale, for grains whose major axis is at
            least 1.2 times the minor axis. Grains without a value are gray. A legend is drawn in
            the lower left corner. If None (default), colors are randomly
            sampled from the colormap.
        prompt_window : int, default 2000
            Side of the window around a prompt that is given to SAM when a
            grain is created, in image pixels. An image that fits in one
            window is used whole. If None, the predictor is used as it is,
            with the image that was set with ``predictor.set_image``.
        kwargs : dict
            Keyword arguments to pass to plt.figure().
        '''
        logger.info('Creating GrainPlot...')
        
        # Store color palette and color_by selection for later use
        self.color_palette = color_palette
        self.color_by = color_by

        # Events
        self.cids = []
        self.events = {
            'button_press_event': self.onclick,
            'button_release_event': self.onclickup,
            'motion_notify_event': self.onmotion,
            'draw_event': self.ondraw,
            'key_press_event': self.onkey,
            'key_release_event': self.onkeyup,
            'pick_event': self.onpick}

        # Interaction history
        self.ctrl_down = False
        self.alt_down = False  # Track if 'Alt' key is held for multiple prompts
        self.last_pick = (0, 0)
        self.points = []
        self.point_labels = []
        self.created_grains = []
        self.selected_grains = []

        # Plot
        self.blit = blit
        self.fig = plt.figure(**kwargs)
        self.canvas = self.fig.canvas
        self.ax = self.fig.add_subplot(aspect='equal', xticks=[], yticks=[])

        # Background image
        self.predictor = predictor
        self.image = image
        self.display_image = image
        # Gives SAM a window of the image around the prompts
        self.prompter = None
        if (predictor is not None and prompt_window
                and isinstance(image, np.ndarray)):
            self.prompter = ClickPrompter(predictor, image, prompt_window)
        self.scale = 1.
        if isinstance(image, np.ndarray):
            # Downscale image if needed
            max_size = np.asarray(image_max_size)
            if image.shape[0] > max_size[0] or image.shape[1] > max_size[1]:
                logger.info('Downscaling large image for display...')
                self.scale = np.min(max_size / image.shape[:2])
                self.display_image = skimage.transform.rescale(
                    image, self.scale, anti_aliasing=False, channel_axis=2)
                logger.info(f'Downscaled image to {self.scale} of original.')
            # Show image
            self.ax.imshow(self.display_image, alpha=image_alpha)
            self.ax.autoscale(enable=False)
        self.fig.tight_layout(pad=0)

        # Interactive toolbar: inject clear_all before any zoom/pan changes
        # Avoids manual errors and bugs with blitting
        toolbar = self.canvas.toolbar
        if hasattr(toolbar, '_update_view'):
            toolbar._update_view = self._clear_before(toolbar._update_view)
            toolbar.release_pan = self._clear_before(toolbar.release_pan)
            toolbar.release_zoom = self._clear_before(toolbar.release_zoom)

        # Box selector
        self.minspan = minspan
        self.box = np.zeros(4, dtype=int)
        self.box_selector = mwidgets.RectangleSelector(
            self.ax,
            onselect=lambda *args: None,  # Don't do anything on selection
            minspanx=minspan,             # Minimum selection size
            minspany=minspan,
            useblit=True,                 # Always try to use blitting
            props={
                'facecolor': 'gold',
                'edgecolor': 'black',
                'alpha': 0.2,
                'fill': True},
            spancoords='pixels',
            button=[1],                   # Left mouse button only
            interactive=True,
            state_modifier_keys={})       # Disable shift/ctrl modifiers
        self.box_selector.set_active(False)
        # Replace RectangleSelector update methods to avoid redundant blitting
        if blit:
            self.box_selector.update = self.update
            self.box_selector.update_background = lambda *args: None

        # Coverage mask overlay
        self.coverage_overlay = None  # imshow artist for the overlay
        self.coverage_visible = False

        # Finished areas: rectangles in which every grain is outlined,
        # as (xmin, ymin, xmax, ymax) in image pixels, and their outlines
        self.finished_areas = []
        self.finished_area_patches = []

        # Scale bar (drawn as a line)
        self.px_per_m = px_per_m
        self.scale_m = scale_m
        self.scale_line = None  # Will hold the matplotlib Line2D object
        self.scale_drawing = False  # Track if currently drawing scale line
        self.scale_start = None  # Starting point of scale line

        # Info box
        self.info = self.ax.annotate(
            '',
            xy=(0, 0),
            xytext=(0, 0),
            textcoords='offset points',
            ha='center',
            va='center',
            bbox={'boxstyle': 'round', 'fc': 'w'},
            animated=blit)
        self.info_grain = None
        self.info_grain_candidate = None
        
        # Draw grains and initialize plot
        logger.info('Drawing grains.')
        self.grains = grains
        self.color_scale = None  # Set when grains are colored by a property
        self.legend_ax = None    # Inset axes with the key to the colors
        for grain in tqdm(grains, desc='Measuring grains'):
            grain.image = image
            grain.measure()
        grain_colors = self._grain_colors(grains)
        for grain, color in zip(grains, grain_colors):
            # Set the grain's color before drawing
            grain.default_props['facecolor'] = color
            grain.draw_patch(self.ax, self.scale, animated=blit)
        self._draw_legend()
        if blit:
            self.artists = [self.info,
                            *self.box_selector.artists]
            self.canvas.draw()
        
        # Add keyboard shortcuts to the window title
        shortcuts_title = (
            'GrainPlot | Click=Auto-create, Alt+Click=Multi-prompt, Shift+Drag=Scale, '
            'D=Delete, M=Merge, Z=Undo, H=Coverage, A=Finished area, '
            'Esc=Clear, Ctrl=Hide'
        )
        self.fig.canvas.manager.set_window_title(shortcuts_title)
        
        logger.info('GrainPlot created!')

    # Color generation -------------------------------------------------------
    def _generate_colors(self, n_grains: int, cmap_name: str) -> list:
        '''
        Generate colors for grains from the specified matplotlib colormap.
        
        Parameters
        ----------
        n_grains : int
            Number of colors to generate
        cmap_name : str
            Name of the matplotlib colormap to use (e.g., 'tab20', 'Set3', 
            'viridis', 'magma', etc.). Any valid matplotlib colormap name 
            can be used.
            
        Returns
        -------
        colors : list
            List of RGBA color tuples
        '''
        try:
            # Get the colormap
            cmap = plt.get_cmap(cmap_name or DEFAULT_COLORMAP)
            # Generate random indices for variety (similar to plot_image_w_colorful_grains)
            color_indices = np.random.randint(0, cmap.N, n_grains)
            colors = [cmap(i) for i in color_indices]
            return colors
        except ValueError:
            # If colormap name is invalid, fall back to default
            logger.warning(f'Unknown colormap "{cmap_name}", using "{DEFAULT_COLORMAP}"')
            cmap = plt.get_cmap(DEFAULT_COLORMAP)
            color_indices = np.random.randint(0, cmap.N, n_grains)
            colors = [cmap(i) for i in color_indices]
            return colors
    
    def _grain_colors(self, grains: list) -> list:
        '''
        Colors for a list of grains: by property if ``self.color_by`` is
        set (which also sets ``self.color_scale``), random otherwise.

        Parameters
        ----------
        grains : list
            List of Grain objects.

        Returns
        -------
        colors : list
            List of RGBA color tuples.
        '''
        self.color_scale = None
        if self.color_by:
            values = grain_property_values(grains, self.color_by)
            if np.isfinite(values).any():
                self.color_scale = GrainColorScale(
                    values, self.color_by, self.color_palette)
                scale = self.color_scale
                logger.info(f'Coloring grains by "{scale.name}", '
                            f'from {scale.low:.3g} to {scale.high:.3g}.')
                return scale.colors(values)
            logger.warning(f'No grain has a "{self.color_by}" value; '
                           'using random colors.')
        return self._generate_colors(
            len(grains), self.color_palette or DEFAULT_COLORMAP)

    def _color_new_grain(self, grain: Grain):
        ''' Give a newly made grain its color, before it is drawn. '''
        if self.color_scale is not None:
            values = grain_property_values([grain], self.color_scale.name)
            color = self.color_scale.colors(values)[0]
        else:
            color = self._generate_colors(
                1, self.color_palette or DEFAULT_COLORMAP)[0]
        grain.default_props['facecolor'] = color

    def set_color_by(self, color_by: str = None, color_palette: str = None):
        '''
        Change what the colors of the grains stand for.

        Parameters
        ----------
        color_by : str, optional
            Property to color the grains by (see the class parameters);
            None for a random color for each grain.
        color_palette : str, optional
            Name of a matplotlib colormap. If None, a default that suits
            the property is used.
        '''
        self.clear_info()
        self.color_by = color_by
        self.color_palette = color_palette
        colors = self._grain_colors(self.grains)
        for grain, color in zip(self.grains, colors):
            alpha = grain.default_props.get('alpha', 1.)
            grain.default_props['facecolor'] = mpl.colors.to_rgba(color, alpha)
            if not grain.selected:
                grain.patch.update(grain.default_props)
        self._draw_legend()
        if self.blit:
            self.canvas.draw()
        # The blitting background only exists once the plot is activated
        if not self.blit or self.cids:
            self.update()

    def _draw_legend(self):
        ''' Draw the key to the colors, if grains are colored by a property. '''
        if self.legend_ax is not None:
            self.legend_ax.remove()
            self.legend_ax = None
        scale = self.color_scale
        if scale is None:
            return
        # Units of the two ends
        name = scale.name
        factor, unit = 1., ''
        if name in SIZE_PROPERTIES:
            dim = SIZE_PROPERTIES[name]
            power = '' if dim == 1 else f'$^{dim}$'
            if self.px_per_m == 1.:
                unit = 'px' + power
            else:
                factor = (1 / self.px_per_m) ** dim
                unit = 'm' + power
        elif name == 'major_axis_bearing':
            unit = '°'
        elif name == 'orientation':
            unit = 'rad'
        label = name.replace('_', ' ').capitalize()
        if unit:
            label += f' ({unit})'
        low, high = f'{scale.low * factor:.3g}', f'{scale.high * factor:.3g}'
        if scale.cyclic:
            ticks = [0., 0.5, 1.]
            middle = (scale.low + scale.high) / 2
            ticklabels = [low, f'{middle:.3g}', high]
        else:
            ticks = [0., 1.]
            ticklabels = [low, high]
            if scale.clipped:
                ticklabels = ['≤ ' + low, '≥ ' + high]
        # Color ramp in the lower left corner of the image
        ax = self.ax.inset_axes([0.03, 0.07, 0.25, 0.025])
        ax.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto',
                  cmap=scale.cmap, extent=(0, 1, 0, 1))
        ax.set_yticks([])
        ax.set_xticks(ticks)
        backing = {'facecolor': 'white', 'edgecolor': 'none',
                   'alpha': 0.75, 'pad': 1.5}
        ax.tick_params(length=0)
        texts = ax.set_xticklabels(ticklabels, fontsize=8, bbox=backing)
        texts[0].set_horizontalalignment('left')
        texts[-1].set_horizontalalignment('right')
        ax.set_title(label, fontsize=8, loc='left', pad=4, bbox=backing)
        self.legend_ax = ax

    # Display helpers --------------------------------------------------------
    def _clear_before(self, f: object) -> object:
        ''' 
        Wrap a function to call self.clear_all() before it.

        Parameters
        ----------
        f : function
            The function or method to wrap.

        Returns
        -------
        newf : function
            The given function, wrapped to call self.clear_all() first.
        '''
        def newf(*args, **kwargs):
            if self.blit:
                self.clear_all()
            return f(*args, **kwargs)
        return newf

    def update(self):
        ''' Blit background image and draw animated artists. '''
        # If not blitting, just request a redraw and return
        # Apparently necessary if plot shown twice
        if not self.blit:
            self.canvas.draw_idle()
            return
        # Reset background from image
        self.canvas.restore_region(self.background)
        # Draw animated artists
        # TODO: More efficient to maintain this list elsewhere?
        info_grain = self.info_grain
        info_patch = [info_grain.patch] if info_grain is not None else []
        scale_line = [self.scale_line] if self.scale_line is not None else []
        artists = ([g.patch for g in self.selected_grains]
                   + info_patch
                   + self.points
                   + scale_line
                   + self.finished_area_patches
                   + self.artists)
        for a in artists:
            self.ax.draw_artist(a)
        # Push to canvas
        self.canvas.blit(self.ax.bbox)

    def draw_axes(self):
        ''' 
        Draw the major and minor axes on each grain patch.
        
        This method collects all axis data first, then plots them all at once
        on top of the grain masks to ensure proper z-ordering.
        
        Note: Call this after deactivate() to draw axes on top of grain masks.
        '''
        # First, make sure all grain patches are non-animated so they render normally
        for grain in self.grains:
            grain.patch.set_animated(False)
        
        # Force a full canvas draw to render all grain patches
        self.canvas.draw()
        
        # Collect all centroid and axis line data
        centroids_x = []
        centroids_y = []
        major_lines = []
        minor_lines = []
        
        for grain in self.grains:
            # Compute grain data if it hasn't been done already
            data = grain.measure() if grain.data is None else grain.data
            
            # Centroid coordinates
            x0 = data['centroid-1'] * self.scale
            y0 = data['centroid-0'] * self.scale
            centroids_x.append(x0)
            centroids_y.append(y0)
            
            # Major axis line
            orientation = data['orientation']
            x_major = x0 - np.sin(orientation) * 0.5 * data['major_axis_length'] * self.scale
            y_major = y0 - np.cos(orientation) * 0.5 * data['major_axis_length'] * self.scale
            major_lines.append([(x0, y0), (x_major, y_major)])
            
            # Minor axis line
            x_minor = x0 + np.cos(orientation) * 0.5 * data['minor_axis_length'] * self.scale
            y_minor = y0 - np.sin(orientation) * 0.5 * data['minor_axis_length'] * self.scale
            minor_lines.append([(x0, y0), (x_minor, y_minor)])
        
        # Plot all centroids at once on top (high zorder)
        self.ax.plot(centroids_x, centroids_y, '.k', markersize=3, zorder=1000)
        
        # Plot all major axes
        for line in major_lines:
            self.ax.plot([line[0][0], line[1][0]], [line[0][1], line[1][1]], 
                        '-k', linewidth=1, zorder=1000)
        
        # Plot all minor axes
        for line in minor_lines:
            self.ax.plot([line[0][0], line[1][0]], [line[0][1], line[1][1]], 
                        '-k', linewidth=1, zorder=1000)
        
        # Force another draw to render the axes
        self.canvas.draw()
    
    def get_grains(self) -> list:
        ''' 
        Get the current list of grains.
        
        This returns the live grain list that reflects all interactive edits
        (created, deleted, merged grains). You can use this to save the current
        state without needing to write to disk first.
        
        Returns
        -------
        grains : list
            Current list of Grain objects, including all edits.
        '''
        return self.grains

    # Measurements -----------------------------------------------------------
    def draw_scale_line(self, start, end):
        '''
        Draw a scale bar line and calculate the scale based on its length.

        Parameters
        ----------
        start: tuple
            Starting point (x, y) of the scale line.
        end: tuple
            Ending point (x, y) of the scale line.
        '''
        # Calculate line length in pixels
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        px = np.sqrt(dx * dx + dy * dy)
        
        # Verify that the line is big enough
        if px < self.minspan:
            logger.warning(f'Scale line too short ({px:.1f} < {self.minspan})')
            return
        
        # Remove old scale line if it exists
        if self.scale_line is not None:
            self.scale_line.remove()
        
        # Draw a red line to mark the scale bar
        self.scale_line = self.ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            'r-',  # Red solid line
            linewidth=3,
            animated=self.blit,
            zorder=1000  # Draw on top of everything
        )[0]
        
        # Convert to pixels per meter using a known scale bar length
        px_per_m = px / self.scale_m / self.scale
        self.px_per_m = px_per_m
        logger.info(f'Scale set to {px_per_m:.2f} pixels per meter.')
        if (self.color_scale is not None
                and self.color_scale.name in SIZE_PROPERTIES):
            self._draw_legend()
            if self.blit:
                self.canvas.draw()
        
        # Update the info box using the new units
        self.update_info(self.info_grain)
        self.update()

    # Finished areas ---------------------------------------------------------
    def _redraw(self):
        ''' Redraw the plot after an animated artist was added or removed. '''
        if not self.blit or self.cids:
            self.update()

    def mark_finished_area(self, area: tuple = None) -> tuple:
        '''
        Mark a rectangle of the image as finished: every grain in it is
        outlined, so that whatever is not a grain there is background. The
        U-Net model can learn the image from such areas (see
        :meth:`learn_from_finished_areas`). The area is drawn as a dashed
        rectangle and added to ``finished_areas``.

        Parameters
        ----------
        area : tuple, optional
            The rectangle as (xmin, ymin, xmax, ymax) in image pixels. By
            default, the part of the image that is in view: zoom in on a
            part of the image, correct the grains there, and press ``a``.

        Returns
        -------
        area : tuple or None
            The area, clipped to the image, as (xmin, ymin, xmax, ymax) in
            image pixels; None if it is less than 48 pixels across, which is
            too small to hold a grain and its surroundings.
        '''
        if area is None:
            x0, x1 = sorted(self.ax.get_xlim())
            y0, y1 = sorted(self.ax.get_ylim())
            # Axes limits are pixel edges of the displayed image
            area = (np.array([x0, y0, x1, y1]) + 0.5) / self.scale
        x0, x1 = sorted((float(area[0]), float(area[2])))
        y0, y1 = sorted((float(area[1]), float(area[3])))
        if isinstance(self.image, np.ndarray):
            height, width = self.image.shape[:2]
            x0, x1 = max(x0, 0.), min(x1, float(width))
            y0, y1 = max(y0, 0.), min(y1, float(height))
            if (x1 - x0) * (y1 - y0) > 0.9 * width * height:
                logger.warning(
                    'Nearly the whole image is marked as finished: '
                    'every grain in it must be outlined.')
        if x1 - x0 < 48 or y1 - y0 < 48:
            logger.warning('That area is too small to be a finished area.')
            return None
        area = (x0, y0, x1, y1)
        self.finished_areas.append(area)
        scale = self.scale
        patch = mpatches.Rectangle(
            (x0 * scale - 0.5, y0 * scale - 0.5),
            (x1 - x0) * scale, (y1 - y0) * scale,
            fill=False, edgecolor='w', linestyle='--', linewidth=2,
            animated=self.blit, zorder=900)
        self.ax.add_patch(patch)
        self.finished_area_patches.append(patch)
        logger.info(f'{len(self.finished_areas)} finished area(s).')
        self._redraw()
        return area

    def remove_finished_area(self, index: int = -1):
        '''
        Remove a finished area (by default, the last one that was marked).

        Parameters
        ----------
        index : int, default -1
            Index of the area in ``finished_areas``.
        '''
        if not self.finished_areas:
            return
        self.finished_areas.pop(index)
        self.finished_area_patches.pop(index).remove()
        self._redraw()

    def clear_finished_areas(self):
        ''' Remove all finished areas. '''
        self.finished_areas = []
        for patch in self.finished_area_patches:
            patch.remove()
        self.finished_area_patches = []
        self._redraw()

    def learn_from_finished_areas(self, model, **kwargs) -> tuple:
        '''
        Teach a U-Net model this image from the finished areas and the
        grains of the plot (see
        :func:`segmenteverygrain.fine_tune_on_areas`, which takes the
        keyword arguments). Segment the image again with the model that is
        returned to apply what it has learned.

        Parameters
        ----------
        model : UNet
            The model to start from; it is left unchanged.

        Returns
        -------
        model : UNet
            A fine-tuned copy of the model.
        summary : dict
            Summary of the training.
        '''
        if not self.finished_areas:
            raise ValueError(
                'No finished areas: mark one with mark_finished_area() '
                'or the A key.')
        return segmenteverygrain.fine_tune_on_areas(
            model, self.image, self.grains, self.finished_areas, **kwargs)

    def clear_info(self):
        ''' Clear the grain info box. '''
        self.update_info(None)

    def update_info(self, grain: Grain = None):
        ''' Update info box for specified grain. '''
        # Restore proper color to previous info_grain
        old_grain = self.info_grain
        if old_grain is not None:
            if old_grain.selected:
                props = old_grain.selected_props
            else:
                props = old_grain.default_props
            old_grain.patch.update(props)
        # Hide info box and return if:
        # - No new grain given
        # - New grain is the same as the old grain
        if (grain is None
                or (grain is old_grain
                    and grain is self.info_grain_candidate)):
            self.info_grain = None
            self.info_grain_candidate = None
            self.info.set_visible(False)
            return
        # Update saved info_grain
        self.info_grain = grain
        # Highlight new info_grain
        grain.patch.set_facecolor('blue')
        # Determine info box position offset based on grain's position
        ext = grain.patch.get_extents()
        img_x, img_y = self.canvas.get_width_height()
        x = -0.1 if (ext.x1 + ext.x0) / img_x > 1 else 1.1
        y = -0.1 if (ext.y1 + ext.y0) / img_y > 1 else 1.1
        # Extra offset to avoid covering up small grains
        if abs(ext.y1 - ext.y0) < img_y / 20:
            if y <= 0:
                y -= 1.4
            else:
                y += 1.4
        # Update position
        info = self.info
        info.xy = (x, y)
        info.xycoords = grain.patch
        # Update text, converting units if needed
        if self.px_per_m == 1.:
            data = grain.data
            text = (f"Major: {data['major_axis_length']:.0f} px\n"
                    f"Minor: {data['minor_axis_length']:.0f} px\n"
                    f"Area: {data['area']:.0f} px")
        else:
            data = grain.convert_units(1 / self.px_per_m)
            text = (f"Major: {data['major_axis_length']:.3} m\n"
                    f"Minor: {data['minor_axis_length']:.3} m\n"
                    f"Area: {data['area']:.3} m$^2$")
        info.set_text(text)
        # Show info box
        self.info.set_visible(True)

    # Selection helpers ------------------------------------------------------
    def toggle_box(self, active: bool = None) -> bool:
        ''' 
        Activate/deactivate selection box.

        Parameters
        ----------
        active : bool
            Whether to activate (True) or deactivate (False) the selection box.
            If not provided, will toggle current active status.

        Returns
        -------
        active : bool
            Updated active status of the selection box. '''
        # Clear selected grains; selection box means we're making a new one
        self.clear_grains()
        # Get new active state
        box = self.box_selector
        active = active or not box.get_active()
        # Set visual properties
        alpha = 0.4 if active else 0.2
        box.set_handle_props(alpha=alpha, visible=active)
        box.set_props(alpha=alpha)
        box.set_active(active)
        return active

    def clear_box(self):
        ''' Alias for self.box_selector.clear(). '''
        self.box_selector.clear()

    def set_point(self, xy: tuple[int, int], foreground: bool = True) -> mpatches.Circle:
        ''' 
        Set point prompt, either foreground or background.

        Parameters
        ----------
        xy : (x: int, y: int)
            Coordinates of newly-requested point.
        foreground : bool
            Whether point represents a foreground (True) or background prompt.

        Returns
        -------
        new_point : mpatches.Circle
        '''
        new_point = mpatches.Circle(
            xy,
            radius=5,
            color='lime' if foreground else 'red',
            animated=self.blit)
        self.ax.add_patch(new_point)
        self.points.append(new_point)
        self.point_labels.append(foreground)
        return new_point

    def clear_points(self):
        ''' Clear all prompt points. '''
        for point in self.points:
            point.remove()
        self.points = []
        self.point_labels = []

    def clear_grains(self):
        ''' Unselect all selected grains. '''
        for grain in self.selected_grains:
            grain.select()
        self.selected_grains = []
        self.update_info()

    def clear_all(self):
        ''' Clear prompts, unselect all grains, and hide the info box. '''
        self.clear_box()
        self.clear_grains()
        self.clear_info()
        self.clear_points()

    # Manage grains ----------------------------------------------------------
    def create_grain(self) -> Grain:
        ''' 
        Attempt to detect a grain based on given prompts.

        Returns
        -------
        new_grain : Grain
            Grain detected using previously-input prompts.
        '''
        # Interpret point prompts
        if len(self.points):
            points = [
                np.asarray(p.get_center()) / self.scale for p in self.points]
            point_labels = self.point_labels
        else:
            points = None
            point_labels = None
        # Interpret box prompt
        if self.box_selector._selection_completed:
            xmin, xmax, ymin, ymax = np.asarray(
                self.box_selector.extents) / self.scale
            box = np.asarray((xmin, ymin, xmax, ymax))
        else:
            # Return if we haven't provided any prompts
            if points is None:
                return
            box = None
        # Use prompts to find a grain
        if self.prompter is not None:
            coords = self.prompter.predict(
                box=box, points=points, point_labels=point_labels)
        else:
            coords = predict_from_prompts(
                predictor=self.predictor,
                box=box,
                points=points,
                point_labels=point_labels)
        
        # Check if SAM failed to produce a valid mask
        if coords[0] is None or coords[1] is None:
            logger.warning('SAM failed to produce a valid mask from prompts')
            # Clear prompts and return without creating a grain
            self.clear_all()
            self.update()
            return None
        
        # Scale and record new grain (on plot, data, and undo list)
        new_grain = Grain(coords, self.image)
        self._color_new_grain(new_grain)
        new_grain.draw_patch(self.ax, self.scale, animated=self.blit)
        self.grains.append(new_grain)
        self.created_grains.append(new_grain)
        # Clear prompts and update background
        self.clear_all()
        if self.blit:
            self.canvas.draw()
        return new_grain

    def delete_grains(self):
        ''' Delete all selected grains. '''
        # If no individual grains are selected...
        if len(self.selected_grains) < 1:
            # Use any grains that are wholly contained in the box selector
            if self.box_selector._selection_completed:
                xmin, xmax, ymin, ymax = np.asarray(
                    self.box_selector.extents) / self.scale
                box = shapely.box(xmin, ymin, xmax, ymax)
                self.selected_grains = [
                    g for g in self.grains if box.contains(g.polygon)]
            # Otherwise, exit since no grains have been indicated for deletion
            else:
                return
        # Remove selected grains from plot, data, and undo list
        for grain in self.selected_grains:
            grain.erase()
            self.grains.remove(grain)
            if grain in self.created_grains:
                self.created_grains.remove(grain)
        # Clear any prompts (assumed accidental) and update background
        self.clear_all()
        if self.blit:
            self.canvas.draw()

    def hide_grains(self, hide: bool = True):
        ''' 
        Hide or unhide all grains.

        Parameters
        ----------
        hide : bool
            Whether to hide (True) or unhide (False) all grains.

        Returns
        -------
        hide : bool
            New hidden status.
        '''
        # Hide other elements if needed
        if hide:
            self.clear_box()
            self.clear_info()
            self.clear_points()
        # Show/hide all grains
        for grain in self.grains:
            grain.patch.set_visible(not hide)
        # Update background
        if self.blit:
            self.canvas.draw()
        # Set selected grains to default color when hidden,
        # or restore selected color when unhidden.
        # Avoids drawing wrong color into background on unhide.
        for grain in self.selected_grains:
            grain.select()
        return hide

    def toggle_coverage_mask(self):
        '''
        Toggle a coverage mask overlay that highlights unsegmented areas in red.
        Segmented areas (covered by grain polygons) are shown as transparent.
        '''
        if self.coverage_visible and self.coverage_overlay is not None:
            # Turn off the overlay
            self.coverage_overlay.remove()
            self.coverage_overlay = None
            self.coverage_visible = False
        else:
            # Build a binary mask from all grain polygons
            h, w = self.display_image.shape[:2]
            polys = []
            for grain in self.grains:
                scaled_xy = grain.xy * self.scale
                # rasterio expects [(polygon, value)] with polygon as shapely geometry
                poly = shapely.Polygon(zip(scaled_xy[0], scaled_xy[1]))
                if poly.is_valid:
                    polys.append((poly, 1))
            if polys:
                segmented = rasterio.features.rasterize(
                    polys, out_shape=(h, w), dtype='uint8')
            else:
                segmented = np.zeros((h, w), dtype='uint8')
            # Create RGBA overlay: red where unsegmented, transparent where segmented
            overlay = np.zeros((h, w, 4), dtype=np.uint8)
            unsegmented = segmented == 0
            overlay[unsegmented, 0] = 255  # red channel
            overlay[unsegmented, 3] = 140  # alpha (~55%)
            self.coverage_overlay = self.ax.imshow(overlay, zorder=500)
            self.coverage_visible = True
        # Redraw
        if self.blit:
            self.canvas.draw()
        self.update()

    def merge_grains(self) -> Grain:
        ''' 
        Attempt to merge all selected grains.

        Returns
        -------
        new_grain : Grain
            Merged grain, if merge is successful. None otherwise.
        '''
        # Verify there are at least two grains selected to merge
        if len(self.selected_grains) < 2:
            return
        # Find vertices of merged grains using Shapely
        poly = shapely.unary_union(
            [g.polygon for g in self.selected_grains])
        # Verify grains actually overlap, otherwise reject selections
        if isinstance(poly, shapely.MultiPolygon):
            self.clear_grains()
            return
        # Make new merged grain
        new_grain = Grain(poly.exterior.xy, self.image)
        self._color_new_grain(new_grain)
        new_grain.draw_patch(self.ax, self.scale, animated=self.blit)
        self.grains.append(new_grain)
        self.created_grains.append(new_grain)
        # Delete old constituent grains (since they are still selected)
        self.delete_grains()
        return new_grain

    def undo_grain(self):
        ''' Remove latest created grain. '''
        # TODO: Also allow undoing grain deletions
        # Verify that there is a grain to undo
        if len(self.created_grains) < 1:
            return
        # Select and remove latest grain
        self.clear_all()
        self.selected_grains = [self.created_grains[-1]]
        self.delete_grains()

    # Events -----------------------------------------------------------------
    def onclick(self, event: mpl.backend_bases.MouseEvent):
        '''
        Handle clicking anywhere on plot.
        Places foreground or background prompts for grain creation.
        Shift + Left drag draws a scale bar line.

        Parameters
        ----------
        event : MouseEvent
            Event details
        '''
        # If shift is held and left button, start drawing scale line
        if event.key == 'shift' and event.button == 1 and event.inaxes == self.ax:
            # Deactivate box selector to prevent rectangle from being drawn
            self.box_selector.set_active(False)
            self.scale_drawing = True
            self.scale_start = (event.xdata, event.ydata)
            return
        
        # Ignore click if:
        # - It's in a different axes
        # - It's a double-click
        # - Toolbar interaction is happening (pan/zoom)
        # - Ctrl is held (hiding grains)
        # - Box selection is active
        # - Grains are selected
        # - It was already handled by onpick
        if (event.inaxes != self.ax
                or event.dblclick
                or self.canvas.toolbar.mode != ''
                or self.ctrl_down
                or self.box_selector.get_active()
                or len(self.selected_grains) > 0
                or self.last_pick == (round(event.xdata), round(event.ydata))):
            return
        # Left click: Foreground prompt
        button = event.button
        coords = (event.xdata, event.ydata)
        if button == 1:
            self.set_point(coords, True)
            # If 'Alt' key is NOT held, auto-create grain immediately
            if not self.alt_down:
                self.create_grain()
                return  # create_grain() calls update()
        # Right click: Background prompt
        elif button == 3:
            self.set_point(coords, False)
            # If 'Alt' key is NOT held, auto-create grain immediately
            if not self.alt_down:
                self.create_grain()
                return  # create_grain() calls update()
        # Only update display if something happened
        else:
            # Forget any grain previously picked with scrollwheel click
            self.info_grain_candidate = None
            return
        self.update()

    def onclickup(self, event: mpl.backend_bases.MouseEvent):
        '''
        Handle click release events anywhere on plot.
        Completes scale bar line drawing if in progress.
        Displays info about any grain indicated with middle-click or Shift+left-click.

        Parameters
        ----------
        event : MouseEvent
            Event details
        '''
        # Complete scale line drawing if in progress
        if self.scale_drawing and event.button == 1 and event.inaxes == self.ax:
            self.scale_drawing = False
            scale_end = (event.xdata, event.ydata)
            self.draw_scale_line(self.scale_start, scale_end)
            self.scale_start = None
            return
        
        # Respond to middle-click OR shift+left-click release without dragging
        is_info_click = (event.button == 2) or (event.button == 1 and event.key == 'shift')
        
        if (not is_info_click
                or self.last_pick != (round(event.xdata), round(event.ydata))):
            return
        # Update info box and display
        self.update_info(self.info_grain_candidate)
        self.update()

    def onmotion(self, event: mpl.backend_bases.MouseEvent):
        '''
        Handle mouse motion events.
        Updates the scale line preview while dragging.

        Parameters
        ----------
        event : MouseEvent
            Event details
        '''
        # Update scale line preview if currently drawing
        if self.scale_drawing and event.inaxes == self.ax:
            # Remove old preview line if it exists
            if self.scale_line is not None:
                self.scale_line.remove()
            
            # Draw preview line from start to current position
            self.scale_line = self.ax.plot(
                [self.scale_start[0], event.xdata],
                [self.scale_start[1], event.ydata],
                'r-',  # Red solid line
                linewidth=3,
                animated=self.blit,
                zorder=1000  # Draw on top of everything
            )[0]
            
            # Update display
            self.update()

    def ondraw(self, event: mpl.backend_bases.DrawEvent):
        ''' 
        Update saved background image whenever a full redraw is triggered.

        Parameters
        ----------
        event : DrawEvent
            Event details
        '''
        if self.blit:
            self.background = self.canvas.copy_from_bbox(self.ax.bbox)

    def onkey(self, event: mpl.backend_bases.KeyEvent):
        '''
        Handle key presses as follows:
        a: Mark the part of the image in view as a finished area.
        A (shift+a): Remove the last finished area.
        c: Create a grain from existing prompts (alternative to auto-create).
        d: Delete a selected grain.
        alt (hold): Allow placing multiple prompts before creating grain.
        h: Toggle coverage mask (highlights unsegmented areas in red).
        m: Merge selected grains.
        z: Undo the most recently created grain.
        control (hold): Temporarily hide all grains.
        escape: Remove all selections, prompts, and info.
        shift: Activate scale bar selector and grain selection box.

        Parameters
        ----------
        event : KeyEvent
            Event details
        '''
        # Ignore keypress if:
        # - It's from another axes
        # - Grains are hidden
        # - Box selection is active
        if (not event.inaxes == self.ax
                or self.ctrl_down
                or self.box_selector.get_active()):
            return
        # Handle keypress appropriately
        key = event.key
        if key == 'a':
            self.mark_finished_area()
            return  # mark_finished_area() redraws
        elif key in ('A', 'shift+a', 'shift+A'):
            self.remove_finished_area()
            return  # remove_finished_area() redraws
        elif key == 'c':
            self.create_grain()
        elif key == 'd' or key == 'delete':
            self.delete_grains()
        elif key == 'alt':
            # Set flag to allow multiple prompts
            self.alt_down = True
            return  # Don't update, just set the flag
        elif key == 'm':
            # Merge selected grains
            self.merge_grains()
        elif key == 'z':
            self.undo_grain()
        elif key == 'control':
            self.ctrl_down = True
            self.hide_grains()
        elif key == 'h':
            if not self.coverage_visible:
                self.toggle_coverage_mask()
            return  # Don't call update() again, toggle already redraws
        elif key == 'escape':
            self.clear_all()
        elif key == 'shift':
            # Don't activate box selector on shift press - it will be handled
            # in onclick if needed. This allows shift+drag for scale line drawing.
            pass
        # Only update display if something happened
        else:
            return
        self.update()

    def onkeyup(self, event: mpl.backend_bases.KeyEvent):
        ''' 
        Handle key releases.
        Unhides hidden grains, creates grain from multiple prompts, or deactivates selectors.

        Parameters
        ----------
        event : KeyEvent
            Event details.
        '''
        # Ignore key release from other axes
        if not event.inaxes == self.ax:
            return
        # Handle release appropriately
        key = event.key
        if key == 'control':
            self.ctrl_down = False
            self.hide_grains(False)
        elif key == 'alt':
            # Release 'Alt' key: create grain from accumulated prompts if any exist
            self.alt_down = False
            if len(self.points) > 0:
                self.create_grain()
                return  # create_grain() calls update()
        elif key == 'h':
            if self.coverage_visible:
                self.toggle_coverage_mask()
                return  # toggle already redraws
        elif key == 'shift':
            # Nothing to do on shift release - scale line drawing is handled in onclickup
            pass
        # Only update display if something happened
        else:
            return
        self.update()

    def onpick(self, event: mpl.backend_bases.PickEvent):
        '''
        Handle clicking on an existing grain.
        Left-click: Select/unselect the grain.
        Middle-click OR Shift+Left-click: Show measurement info for indicated grain.
        Right-click: Ignored (passes through to onclick for background prompts).

        Parameters
        ----------
        event : PickEvent
            Event details
        '''
        # Ignore the pick event if:
        # - Double-clicking
        # - Navigating via the toolbar (pan/zoom)
        # - Grains are hidden (ctrl held)
        # - Box selection is active
        mouseevent = event.mouseevent
        if (mouseevent.dblclick
                or self.canvas.toolbar.mode != ''
                or self.ctrl_down
                or self.box_selector.get_active()):
            return
        
        # Get button type
        button = mouseevent.button
        
        # Right-click: Don't handle here - let it pass through to onclick for background prompts
        if button == 3:
            return
        
        # Save click location for reference by onclick / onclickup
        self.last_pick = (round(mouseevent.xdata), round(mouseevent.ydata))
        
        # Left-click: Select grain if no point prompts exist
        if button == 1 and len(self.points) == 0:
            # Shift+Left-click: Show info (alternative to middle-click)
            if mouseevent.key == 'shift':
                self.info_grain_candidate = event.artist.grain
            else:
                # Regular left-click: Add/remove selected grain to/from selection list
                grain = event.artist.grain
                if grain.select():
                    self.selected_grains.append(grain)
                else:
                    self.selected_grains.remove(grain)
        # Middle-click: Save grain to show info if click is not dragged
        elif button == 2:
            self.info_grain_candidate = event.artist.grain
        # Only display if something happened
        else:
            return
        self.update()

    def activate(self):
        ''' Enable interactive features. '''
        cids, canvas = self.cids, self.canvas
        for event, handler in self.events.items():
            cids.append(canvas.mpl_connect(event, handler))

    def deactivate(self):
        ''' Disable interactive features. '''
        canvas = self.canvas
        for cid in self.cids:
            canvas.mpl_disconnect(cid)
        self.cids = []

    # Output -----------------------------------------------------------------
    def savefig(self, fn: str):
        ''' 
        Save figure to disk. 

        Parameters
        ----------
        fn : str
            Filename for output image. File type is determined by extension.
        '''
        self.fig.savefig(fn, bbox_inches='tight', pad_inches=0)

def predict_from_prompts(predictor, box=None, points=None, point_labels=None):
    """
    Perform a point-prompt-based segmentation using the SAM model. 

    Parameters
    ----------
        predictor
            SAM predictor
        image: numpy.ndarray
            Input image
        box: list, optional
            Selection box coordinates, as [xmin, ymin, xmax, ymax]
        points: list, optional
            Prompt coordinates, as [(x1, y1), (x2, y2)...]
        point_labels: list, optional
            Bool values for each point, True if inside the object

    Returns
    -------
        contour: list
            Points along resulting contour, as [(x1, y1), (x2, y2)...]
    """
    # Format input
    if points is not None:
        points = np.array(points)
        point_labels = np.array(point_labels)
    if box is not None:
        box = np.array(box)[None, :]
    # Do segmentation
    masks, _, _ = predictor.predict(
        point_coords=points,
        point_labels=point_labels,
        box=box,
        # TODO: Is multimask_output=True better when using only one prompt?
        multimask_output=False
    )
    
    # Get mask and handle edge grains using padding technique
    mask = masks[0].astype(bool)
    
    # Check if mask touches any edge of the image
    touches_edge = (
        np.any(mask[0, :])
        or np.any(mask[-1, :])
        or np.any(mask[:, 0])
        or np.any(mask[:, -1])
    )
    
    if touches_edge:
        # Pad the mask with 1 pixel border to allow proper contour detection
        # This is the same technique used in segmenteverygrain.one_point_prompt
        mask = np.pad(mask, 1, mode="constant")
        contours = skimage.measure.find_contours(mask.astype(float), 0.5)
        if len(contours) == 0:
            # No contours found - return None to indicate failure
            return None, None
        # The mask may have stray specks: keep its longest outline
        contour = max(contours, key=len)
        sx, sy = contour[:, 1], contour[:, 0]
        # Adjust coordinates back to account for padding
        if np.any(mask[1, :]):
            sy = sy - 1
        if np.any(mask[:, 1]):
            sx = sx - 1
    else:
        # Standard contour detection for non-edge grains
        contours = skimage.measure.find_contours(mask.astype(float), 0.5)
        if len(contours) == 0:
            # No contours found - return None to indicate failure
            return None, None
        # The mask may have stray specks: keep its longest outline
        contour = max(contours, key=len)
        sx, sy = contour[:, 1], contour[:, 0]
    
    return sx, sy


# Input/output ---------------------------------------------------------------

def load_image(fn: str) -> np.ndarray:
    ''' 
    Load an image from disk as a numpy array.

    Parameters
    ----------
    fn : str
        Filename for image to load.

    Returns
    -------
    np.ndarray
        Memory representation of loaded image.
    '''
    return np.array(segmenteverygrain.load_img(fn))


def polygons_to_grains(polygons: list, image: np.ndarray = None) -> list:
    ''' 
    Construct grains from a list of polygons defining grain boundaries.

    Parameters
    ----------
    polygons : list of shapely.Polygon
        Polygons defining grain boundaries.

    Returns
    -------
    list
        Grain objects created from provided polygons.
    '''
    grains = []
    for p in polygons:
        # Skip invalid or empty polygons
        if p is None or p.is_empty or not p.is_valid:
            logger.warning(f'Skipping invalid polygon: {p}')
            continue
        # Skip polygons with too few coordinates
        if len(p.exterior.coords) < 3:
            logger.warning(f'Skipping polygon with insufficient points: {len(p.exterior.coords)}')
            continue
        try:
            grains.append(Grain(np.array(p.exterior.xy), image))
        except Exception as e:
            logger.warning(f'Failed to create grain from polygon: {e}')
            continue
    return grains


def load_grains(fn: str, image: np.ndarray = None) -> list:
    ''' 
    Construct grains from polygrons defined in a GeoJSON file.

    Parameters
    ----------
    fn : str
        Filename for GeoJSON file to read.
    image : np.ndarray (optional)
        Image in which the grains were detected. If the file records the
        size of the image the grains were drawn on and this image is a copy
        of another size, the grains are scaled to fit it.

    Returns
    -------
    grains : list
        List of Grain objects.
    '''
    image_size = None
    if isinstance(image, np.ndarray):
        image_size = (image.shape[1], image.shape[0])
    grains = polygons_to_grains(
        segmenteverygrain.read_polygons(fn, image_size=image_size), image)
    return grains


def save_grains(fn: str, grains: list):
    '''
    Save grain boundaries to a GeoJSON file.

    The size of the image of the grains, if they have one, is recorded in
    the file (see :func:`segmenteverygrain.save_polygons`).

    Parameters
    ----------
    fn : str
        Filename for GeoJSON file to be created.
    grains : list
        List of grains to write to disk.
    '''
    image_size = None
    for g in grains:
        if isinstance(g.image, np.ndarray):
            image_size = (g.image.shape[1], g.image.shape[0])
            break
    segmenteverygrain.save_polygons(
        [g.polygon for g in grains], fn, image_size=image_size)


def get_summary(grains: list, px_per_m: float = 1., shape: bool = True) -> pd.DataFrame:
    '''
    Summarize grain information as a DataFrame.

    Parameters
    ----------
    grains : list
        List of grains to measure and summarize.
    px_per_m : float, default 1.
        Optional conversion from pixels to meters.
    shape : bool, default True
        Whether to include the shape of the grain outlines (sphericity,
        solidity and roundness; see Grain.measure_shape). Grains that have
        not had their shape measured are measured now, which takes a few
        milliseconds per grain.

    Returns
    -------
    df : pd.DataFrame
        Dataframe of grain measurements.
    '''
    if shape:
        for g in grains:
            if g.data is not None and 'sphericity' not in g.data:
                g.measure_shape()
    # Get DataFrame
    df = pd.concat([g.data for g in grains], axis=1).T
    # Convert units
    # HACK: Applies first grain's region_props to all
    for k, d in grains[0].region_props.items():
        if d:
            for col in [c for c in df.columns if k in c]:
                df[col] /= px_per_m ** d
    return df


def save_summary(fn: str, grains: list, px_per_m: float = 1., shape: bool = True):
    ''' 
    Save grain measurements as a csv.

    Parameters
    ----------
    fn : str
        Filename for csv to be created.
    grains : list
        List of grains to summarize.
    px_per_m: float, default 1.
        Optional conversion from pixels to meters.
    shape : bool, default True
        Whether to include the shape of the grain outlines (see get_summary).
    '''
    summary = get_summary(grains, px_per_m, shape=shape)
    summary.to_csv(fn)
    return summary


def get_histogram(
        grains: list = [],
        px_per_m: float = 1.,
        summary: pd.DataFrame = None,
        area_weighted: bool = True) -> tuple[object, object]:
    '''
    Produce a histogram of grain size measurements.

    Parameters
    ----------
    grains : list (optional, must provide summary if not given)
        List of grains to measure.
    px_per_m : float, default 1.
        Optional conversion from pixels to meters. Ignored if also passing a
        pre-generated summary.
    summary : pd.DataFrame (optional, must provide grains if not given)
        Grain summary, if already generated from get_summary().
    area_weighted : bool, default True
        Weight the distributions by grain area, so that they are more
        consistent with grain size distributions from sieving, point counting,
        or Wolman counts. Set to False for a count-based histogram. Ignored if
        the summary has no 'area' column.

    Returns
    -------
    fig, ax : Matplotlib elements
        Resulting Matplotlib plot.
    '''
    if isinstance(summary, type(None)):
        summary = get_summary(grains, px_per_m)
    if area_weighted and 'area' in summary.columns:
        area = summary['area'] * 1e6  # m^2 to mm^2
    else:
        area = []
    # plot_histogram_of_axis_lengths() takes values in mm, not m
    ret = segmenteverygrain.plot_histogram_of_axis_lengths(
        summary['major_axis_length'] * 1000,
        summary['minor_axis_length'] * 1000,
        area=area)
    return ret


def save_histogram(
        fn: str,
        grains: list = [],
        px_per_m: float = 1.,
        summary: pd.DataFrame = None,
        area_weighted: bool = True) -> None:
    '''
    Save histogram of grain size measurements as an image.

    Parameters
    ----------
    fn : str
        Filename for image to be created. File type will be interpreted.
    grains : list (optional, must provide summary if not given)
        List of grains to represent.
    px_per_m: float, default 1.
        Conversion from pixels to meters. Ignored if also passing a
        pre-generated summary.
    summary : pd.DataFrame (optional, must provide grains if not given)
        Grain summary, if already generated from get_summary().
    area_weighted : bool, default True
        Weight the distributions by grain area. Set to False for a count-based
        histogram. Ignored if the summary has no 'area' column.
    '''
    fig, ax = get_histogram(grains, px_per_m=px_per_m, summary=summary,
                            area_weighted=area_weighted)
    fig.savefig(fn, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def get_mask(grains: list, image: np.ndarray) -> np.ndarray:
    ''' 
    Get a rasterized, binary mask of grain shapes as np.ndarray. 

    Parameters
    ----------
    grains : list
        List of grains to represent.
    image : np.ndarray
        Original image.

    Returns
    -------
    np.ndarray
        Mask image of shape ``(H, W, 1)``, float32, with 0 = background,
        1 = grain, 2 = grain boundary.
    '''
    polys = [g.polygon for g in grains]
    rasterized_image, mask = segmenteverygrain.create_labeled_image(
        polys, image)
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim == 2:
        mask = mask[:, :, np.newaxis]
    return mask


def save_mask(fn: str, grains: list, image: np.ndarray, scale: bool = False):
    '''
    Save binary mask of grain shapes to disk, optionally scaled to 0-255.

    Parameters
    ----------
    fn : str
        Filename for image to be created. File type will be interpreted.
    grains : list
        List of grains to represent.
    image : np.ndarray
        Original image.
    scale : bool
        Whether to scale from 0-255 for human readability (True)
        or 0-1 for model training (False).
    '''
    mask = get_mask(grains, image)
    if scale:
        mask = mask - np.min(mask)
        mask_max = np.max(mask)
        if mask_max != 0:
            mask = mask / mask_max
        mask = mask * 255
    Image.fromarray(mask[:, :, 0].astype(np.uint8), "L").save(fn)


# Point count ----------------------------------------------------------------

def make_grid(image: np.ndarray, spacing: int) -> tuple[list, list, list]:
    ''' 
    Construct a grid of measurement points given an image and spacing.

    Parameters
    ----------
    image : np.ndarray
        Original image.
    spacing : int
        Spacing between measurement points.

    Returns
    -------
    points : list
        List of shapely.Point objects representing measurement locations.
    xs, ys : lists
        Lists of point coordinates (for convenience).
    '''
    img_y, img_x = image.shape[:2]
    pad_x = img_x % spacing
    pad_y = img_y % spacing
    x_vals = np.arange(round(pad_x / 2), img_x, spacing)
    y_vals = np.arange(round(pad_y / 2), img_y, spacing)
    xs, ys = np.meshgrid(x_vals, y_vals)
    points = shapely.points(xs, ys).flatten()
    return points, xs, ys


def filter_grains_by_points(grains: list, points: list, unique: False) -> tuple[list, list]:
    ''' 
    Generate a list of grains at specified points.

    Parameters
    ----------
    grains : list
        Full list of grains in an image.
    points : list
        List of shapely.Point objects representing measurement locations.
    unique : bool
        Whether the returned list of grains should only contain unique items.
        If True, will remove duplicates. Default False.

    Returns
    -------
    point_grains : list
        Filtered list of grains at specified locations.
    point_found : list
        List representing whether a grain was found at each input point.
    '''
    # Don't modify original list when removing grains with unique == True
    if unique:
        grains = grains.copy()
    # Find grains at given points
    point_grains, point_found = [], []
    for point in points:
        for grain in grains:
            if grain.polygon.contains(point):
                # If results should be unique, remove grain from list
                if unique:
                    grains.remove(grain)
                # Save detected grain
                point_grains.append(grain)
                # Grain found
                point_found.append(True)
                break
        else:
            # Grain not found
            point_found.append(False)
    return point_grains, point_found


def filter_grains_by_props(grains: list, **props):
    for prop, func in props.items():
        filtered_grains = [g for g in filtered_grains if func(g.data[prop])]
    return filtered_grains


# Measurements ---------------------------------------------------------------

def measure_color(image: np.ndarray, polygon: shapely.Polygon) -> dict:
    '''
    Measure color intensities within a polygonal region of an image.

    Parameters
    ----------
    image : np.ndarray
        Input image for analysis.
    polygon : shapely.Polygon
        Polygon defining the region of interest within the image.

    Returns
    -------
    dict
        A dictionary containing the maximum, minimum, and mean intensity values
        for each color channel (R, G, B) within the polygon.
        Keys are formatted as 'max_intensity-0', 'min_intensity-0', 'mean_intensity-0'
        for the red channel, and similarly for green (1) and blue (2) channels.
        This is meant to match the output of skimage.measure.regionprops.
    '''
    # Get image dimensions
    img_height, img_width = image.shape[:2]
    
    # Rasterize polygon into a mask
    bounds = np.array(polygon.bounds)
    xmin, ymin = np.ceil(bounds[:2]).astype(np.int32)
    xmax, ymax = np.floor(bounds[2:]).astype(np.int32)
    
    # Clip bounds to image dimensions
    xmin = max(0, min(xmin, img_width - 1))
    ymin = max(0, min(ymin, img_height - 1))
    xmax = max(0, min(xmax, img_width))
    ymax = max(0, min(ymax, img_height))
    
    # Check if bounds are valid
    if xmax <= xmin or ymax <= ymin:
        logger.warning(f'Polygon bounds are outside image dimensions or invalid: bounds=({xmin},{ymin},{xmax},{ymax}), image=({img_height},{img_width})')
        # Return default values
        return {
            'max_intensity-0': 0,
            'min_intensity-0': 0,
            'mean_intensity-0': 0,
            'max_intensity-1': 0,
            'min_intensity-1': 0,
            'mean_intensity-1': 0,
            'max_intensity-2': 0,
            'min_intensity-2': 0,
            'mean_intensity-2': 0
        }
    
    h, w = ymax - ymin, xmax - xmin
    
    # Clip polygon to image bounds before rasterizing
    image_bounds = shapely.box(0, 0, img_width, img_height)
    clipped_polygon = polygon.intersection(image_bounds)
    
    if clipped_polygon.is_empty:
        logger.warning(f'Polygon is completely outside image bounds')
        return {
            'max_intensity-0': 0,
            'min_intensity-0': 0,
            'mean_intensity-0': 0,
            'max_intensity-1': 0,
            'min_intensity-1': 0,
            'mean_intensity-1': 0,
            'max_intensity-2': 0,
            'min_intensity-2': 0,
            'mean_intensity-2': 0
        }
    
    mask = rasterio.features.rasterize(
        [(clipped_polygon, 1)],
        out_shape=(h, w),
        transform=rasterio.transform.from_bounds(
            xmin, ymax, xmax, ymin, w, h),
        dtype=np.uint8
    )

    # Extract pixel coordinates within the polygon
    y, x = np.where(mask == 1)
    
    # Additional safety check
    if len(y) == 0 or len(x) == 0:
        logger.warning(f'No pixels found within polygon after clipping')
        return {
            'max_intensity-0': 0,
            'min_intensity-0': 0,
            'mean_intensity-0': 0,
            'max_intensity-1': 0,
            'min_intensity-1': 0,
            'mean_intensity-1': 0,
            'max_intensity-2': 0,
            'min_intensity-2': 0,
            'mean_intensity-2': 0
        }
    
    pixels = image[y + ymin, x + xmin]

    # Return information about each color channel
    r, g, b = pixels.T
    return {
        'max_intensity-0': r.max(),
        'min_intensity-0': r.min(),
        'mean_intensity-0': r.mean(),
        'max_intensity-1': g.max(),
        'min_intensity-1': g.min(),
        'mean_intensity-1': g.mean(),
        'max_intensity-2': b.max(),
        'min_intensity-2': b.min(),
        'mean_intensity-2': b.mean()
    }


def measure_polygon(polygon: shapely.Polygon) -> dict:
    '''
    Calculate the area, centroid, and second moments of area of a polygon.

    Parameters
    ----------
    polygon : shapely.Polygon
        The input polygon.

    Returns
    -------
    dict
        A dictionary containing:
        - 'area': Area of the polygon.
        - 'centroid': (Cy, Cx) coordinates of the centroid.
        - 'Ixx': Second moment of area about the centroid (x-axis).
        - 'Iyy': Second moment of area about the centroid (y-axis).
        - 'Ixy': Product of inertia about the centroid.
        This is meant to match the output of skimage.measure.regionprops.
    '''
    # Avoid sign errors by using consistent coordinate order
    polygon = polygon.normalize().reverse()

    # Extract the exterior coordinates of the polygon
    coords = np.array(polygon.exterior.coords)
    x = coords[:-1, 0]
    y = coords[:-1, 1]
    x_next = coords[1:, 0]
    y_next = coords[1:, 1]

    # Calculate the common term for all edges
    common = x * y_next - x_next * y

    # Compute area
    A = 0.5 * np.sum(common)

    # Compute centroid
    Cx = np.sum((x + x_next) * common) / (6 * A)
    Cy = np.sum((y + y_next) * common) / (6 * A)

    # Compute second moments about the origin
    Ixx_origin = np.sum((y**2 + y * y_next + y_next**2) * common) / 12
    Iyy_origin = np.sum((x**2 + x * x_next + x_next**2) * common) / 12
    Ixy_origin = np.sum((x * y_next + 2 * x * y + 2 *
                        x_next * y_next + x_next * y) * common) / 24

    # Transform moments to be about the centroid
    Ixx_centroid = Ixx_origin - A * Cy**2
    Iyy_centroid = Iyy_origin - A * Cx**2
    Ixy_centroid = Ixy_origin - A * Cx * Cy

    return {
        'area': abs(A),
        'centroid': (Cy, Cx),
        'Ixx': abs(Ixx_centroid),
        'Iyy': abs(Iyy_centroid),
        'Ixy': Ixy_centroid
    }


def measure_ellipse(moments: dict) -> dict:
    '''
    Calculate the properties of an ellipse with the given second moments.

    Parameters
    ----------
    moments : dict
        Dictionary containing the second moments of a polygon:
        - 'area': Area of the polygon.
        - 'Ixx': Second moment of area about the x-axis.
        - 'Iyy': Second moment of area about the y-axis.
        - 'Ixy': Product of inertia.

    Returns
    -------
    dict
        A dictionary containing:
        - 'orientation': Orientation of the major axis in radians, measured
          counterclockwise from the vertical (row) axis of the image.
        - 'major_axis_length': Full length of the major axis.
        - 'minor_axis_length': Full length of the minor axis.
        This is meant to match the output of skimage.measure.regionprops.
    '''
    Ixx = moments['Ixx']
    Iyy = moments['Iyy']
    Ixy = moments['Ixy']

    # Orientation (theta) in radians
    theta = 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy)

    # Eigenvalues of the inertia tensor
    common = np.sqrt(((Ixx - Iyy) / 2)**2 + Ixy**2)
    lambda1 = (Ixx + Iyy) / 2 + common  # Major axis eigenvalue
    lambda2 = (Ixx + Iyy) / 2 - common  # Minor axis eigenvalue

    # Major and minor axis lengths
    A = moments['area']
    major_axis_length = 4 * np.sqrt(lambda1 / A)
    minor_axis_length = 4 * np.sqrt(lambda2 / A)

    return {
        'orientation': theta,
        'major_axis_length': major_axis_length,
        'minor_axis_length': minor_axis_length
    }
