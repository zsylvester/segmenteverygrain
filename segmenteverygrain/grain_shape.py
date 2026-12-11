"""
Grain shape and orientation measurements.

The shape measures are computed from the outline of a grain:

- *solidity*: area of the grain over the area of its convex hull;
- *sphericity*: Riley's (1941) inscribed circle sphericity, the square root of
  the diameter of the largest inscribed circle over the diameter of the
  smallest circumscribed circle;
- *roundness*: Wadell's (1932) roundness, the mean radius of the circles
  fitted to the corners of the outline over the radius of the largest
  inscribed circle, computed along the lines of Zheng and Hryciw (2015) and
  corrected to the scale of Krumbein's (1941) chart.

The orientation statistics treat the major axes of the grains as axial data
(an axis has no head or tail): the angles are doubled before averaging and the
result is halved.

The algorithms and their constants are the same as in the SegmentEveryGrain
macOS and iOS apps, so that the package and the apps report the same values
for the same outlines.

References
----------
Krumbein, W. C. (1941). Measurement and geological significance of shape and
    roundness of sedimentary particles. Journal of Sedimentary Petrology, 11,
    64-72.
Riley, N. A. (1941). Projection sphericity. Journal of Sedimentary Petrology,
    11, 94-97.
Wadell, H. (1932). Volume, shape, and roundness of rock particles. The Journal
    of Geology, 40, 443-451.
Zheng, J., and Hryciw, R. D. (2015). Traditional soil particle sphericity,
    roundness and surface roughness by computational geometry. Geotechnique,
    65, 494-506.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np

__all__ = [
    "GrainShape",
    "OrientationStatistics",
    "MIN_ROUNDNESS_DIAMETER",
    "measure_shape",
    "chart_roundness",
    "major_axis_bearing",
    "orientation_statistics",
    "plot_rose_diagram",
]

#: Smallest grain, by the diameter of its circumscribed circle in pixels, that
#: is given a roundness. Below this the corners are a few pixels across and
#: what is measured is the pixel grid.
MIN_ROUNDNESS_DIAMETER = 100.0

# Smoothing length and key point tolerance, as fractions of the diameter of
# the circumscribed circle.
_SMOOTHING_PART = 0.02
_TOLERANCE_PART = 0.0025
# How far a key point may lie from the circle of its corner, and the circle
# reach out of the grain: in steps of the key point tolerance, as a fraction
# of the radius, or in pixels, whichever is largest.
_SLACK_STEPS = 1.0
_SLACK_PART = 0.015
_SLACK_FLOOR = 0.3
# Coefficients of the correction to the scale of Krumbein's chart.
_CHART_SLOPE = 0.484
_CHART_CURVE = 0.722

_Circle = tuple[float, float, float]  # center x, center y, radius


@dataclass
class GrainShape:
    """
    Shape of one grain as measured on its outline. Lengths are in pixels.

    Attributes
    ----------
    solidity : float
        Area of the grain over the area of its convex hull.
    inscribed_radius : float
        Radius of the largest circle that fits inside the grain.
    inscribed_center : tuple of float
        Center (x, y) of the largest inscribed circle.
    circumscribed_radius : float
        Radius of the smallest circle that contains the grain.
    roundness : float or None
        Wadell's roundness on the scale of Krumbein's chart; ``None`` for a
        grain that is too small for its corners to be measured.
    corner_roundness : float or None
        Wadell's roundness as measured on the outline, before the correction
        to the scale of Krumbein's chart.
    corners : list of tuple
        Circles ``(x, y, radius)`` fitted to the corners of the outline.
    """

    solidity: float
    inscribed_radius: float
    inscribed_center: tuple[float, float]
    circumscribed_radius: float
    roundness: Optional[float] = None
    corner_roundness: Optional[float] = None
    corners: list[_Circle] = field(default_factory=list)

    @property
    def sphericity(self) -> float:
        """Riley's sphericity: ``sqrt(inscribed / circumscribed diameter)``."""
        return math.sqrt(self.inscribed_radius / self.circumscribed_radius)


def _round_half_up(value: float) -> int:
    """Round to the nearest integer, halves away from zero (positive values)."""
    return int(math.floor(value + 0.5))


def _signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2)


def _clean_ring(outline: np.ndarray) -> Optional[np.ndarray]:
    """Outline without its closing point or repeated points, running in the
    sense of a positive shoelace sum; ``None`` if it has no area."""
    ring = np.asarray(outline, dtype=float)
    if ring.ndim != 2 or ring.shape[1] != 2 or not np.all(np.isfinite(ring)):
        return None
    if len(ring) > 1:
        keep = np.ones(len(ring), dtype=bool)
        keep[1:] = np.any(ring[1:] != ring[:-1], axis=1)
        ring = ring[keep]
    if len(ring) > 1 and np.all(ring[0] == ring[-1]):
        ring = ring[:-1]
    if len(ring) < 3:
        return None
    area = _signed_area(ring)
    if area == 0:
        return None
    return ring if area > 0 else ring[::-1].copy()


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull by Andrew's monotone chain, counterclockwise."""
    order = np.lexsort((points[:, 1], points[:, 0]))
    pts = [(float(points[i, 0]), float(points[i, 1])) for i in order]
    if len(pts) < 3:
        return np.array(pts)
    hull: list[tuple[float, float]] = []
    for sequence in (pts, pts[::-1]):
        start = len(hull)
        for p in sequence:
            while len(hull) >= start + 2:
                (ax, ay), (bx, by) = hull[-2], hull[-1]
                if (bx - ax) * (p[1] - by) - (by - ay) * (p[0] - bx) <= 0:
                    hull.pop()
                else:
                    break
            hull.append(p)
        hull.pop()
    return np.array(hull)


def _enclosing_circle(points: np.ndarray) -> Optional[_Circle]:
    """Smallest circle containing all points (Welzl's algorithm)."""
    pts = [(float(x), float(y)) for x, y in points]
    if not pts:
        return None

    def holds(c: _Circle, p: tuple[float, float]) -> bool:
        return math.hypot(p[0] - c[0], p[1] - c[1]) <= c[2] * (1 + 1e-12) + 1e-12

    def through2(a, b) -> _Circle:
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2,
                math.hypot(a[0] - b[0], a[1] - b[1]) / 2)

    def through3(a, b, c) -> Optional[_Circle]:
        abx, aby, acx, acy = b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]
        d = 2 * (abx * acy - aby * acx)
        if abs(d) <= 1e-12:
            return None
        ab2, ac2 = abx * abx + aby * aby, acx * acx + acy * acy
        cx = a[0] + (acy * ab2 - aby * ac2) / d
        cy = a[1] + (abx * ac2 - acx * ab2) / d
        return (cx, cy, math.hypot(cx - a[0], cy - a[1]))

    circle: _Circle = (pts[0][0], pts[0][1], 0.0)
    for i in range(len(pts)):
        if holds(circle, pts[i]):
            continue
        circle = (pts[i][0], pts[i][1], 0.0)
        for j in range(i):
            if holds(circle, pts[j]):
                continue
            circle = through2(pts[i], pts[j])
            for k in range(j):
                if holds(circle, pts[k]):
                    continue
                wider = through3(pts[i], pts[j], pts[k])
                if wider is not None:
                    circle = wider
    return circle


def _resample(ring: np.ndarray, step: float) -> np.ndarray:
    """Points at equal steps along the closed outline."""
    n = len(ring)
    sides = np.hypot(*(np.roll(ring, -1, axis=0) - ring).T)
    lengths = np.concatenate(([0.0], np.cumsum(sides)))
    total = lengths[n]
    count = max(_round_half_up(total / step), 8)
    along = total * np.arange(count) / count
    segment = np.searchsorted(lengths[1:n], along, side="right")
    a = ring[segment]
    b = ring[(segment + 1) % n]
    span = lengths[segment + 1] - lengths[segment]
    t = np.where(span > 0, (along - lengths[segment]) / np.where(span > 0, span, 1), 0)
    return a + (b - a) * t[:, None]


def _smooth(curve: np.ndarray, sigma: float) -> np.ndarray:
    """Closed curve averaged along its length with Gaussian weights."""
    count = len(curve)
    reach = min(int(math.ceil(3 * sigma)), (count - 1) // 2)
    if reach < 1:
        return curve
    offsets = np.arange(-reach, reach + 1)
    weights = np.exp(-(offsets.astype(float) ** 2) / (2 * sigma * sigma))
    weights /= weights.sum()
    padded = np.concatenate((curve[-reach:], curve, curve[:reach]))
    return np.column_stack(
        [np.convolve(padded[:, k], weights, mode="valid") for k in range(2)]
    )


def _segment_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances of points to the segment from a to b."""
    ab = b - a
    square = float(ab @ ab)
    ap = points - a
    t = np.clip(ap @ ab / square, 0, 1) if square > 0 else np.zeros(len(points))
    return np.hypot(*(ap - t[:, None] * ab).T)


def _key_points(curve: np.ndarray, tolerance: float) -> list[int]:
    """Indices of the points that carry the shape of a closed curve (Douglas
    and Peucker's reduction on the two halves between the first point and the
    point farthest from it)."""
    count = len(curve)
    apart = np.hypot(*(curve[1:] - curve[0]).T)
    if len(apart) == 0 or apart.max() <= 0:
        return []
    far = int(np.argmax(apart)) + 1
    closed = np.vstack((curve, curve[:1]))
    keep = np.zeros(count + 1, dtype=bool)
    keep[0] = keep[far] = True
    stack = [(0, far), (far, count)]
    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        distances = _segment_distances(closed[start + 1:end], closed[start], closed[end])
        worst = int(np.argmax(distances))
        if distances[worst] > tolerance:
            worst += start + 1
            keep[worst] = True
            stack.append((start, worst))
            stack.append((worst, end))
    return [int(i) for i in np.flatnonzero(keep[:count])]


class _Ring:
    """A closed polygon with what is needed to tell how deep a point lies
    inside it."""

    def __init__(self, polygon: np.ndarray):
        self.b = polygon
        self.a = np.roll(polygon, 1, axis=0)
        self.ab = self.b - self.a
        self.square = np.einsum("ij,ij->i", self.ab, self.ab)
        self.safe_square = np.where(self.square > 0, self.square, 1.0)
        dy = self.ab[:, 1]
        self.safe_dy = np.where(dy != 0, dy, 1.0)

    def depths(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How far inside the polygon the points are; negative outside."""
        apx = x[:, None] - self.a[:, 0]
        apy = y[:, None] - self.a[:, 1]
        t = (apx * self.ab[:, 0] + apy * self.ab[:, 1]) / self.safe_square
        t = np.where(self.square > 0, np.minimum(np.maximum(t, 0.0), 1.0), 0.0)
        nearest = np.hypot(apx - t * self.ab[:, 0], apy - t * self.ab[:, 1]).min(axis=1)
        straddles = (self.a[:, 1] > y[:, None]) != (self.b[:, 1] > y[:, None])
        crossing = self.ab[:, 0] * apy / self.safe_dy + self.a[:, 0]
        inside = (straddles & (x[:, None] < crossing)).sum(axis=1) % 2 == 1
        return np.where(inside, nearest, -nearest)

    def depth(self, x: float, y: float) -> float:
        return float(self.depths(np.array([x]), np.array([y]))[0])


_NEIGHBOR_DX = np.array([-1.0, 1, 0, 0, -1, 1, -1, 1])
_NEIGHBOR_DY = np.array([0.0, 0, -1, 1, -1, 1, 1, -1])


def _inscribed_circle(polygon: np.ndarray, ring: _Ring) -> _Circle:
    """Largest circle inside the polygon: the deepest points of a grid are
    each searched around with ever finer steps."""
    left, top = polygon.min(axis=0)
    right, bottom = polygon.max(axis=0)
    coarse = max(right - left, bottom - top) / 28
    best: _Circle = (float(polygon[0, 0]), float(polygon[0, 1]), 0.0)
    if not coarse > 0:
        return best
    xs, ys = [], []
    y = top + coarse / 2
    while y < bottom:
        x = left + coarse / 2
        while x < right:
            xs.append(x)
            ys.append(y)
            x += coarse
        y += coarse
    if not xs:
        return best
    depths = ring.depths(np.array(xs), np.array(ys))
    for index in np.argsort(-depths, kind="stable")[:4]:
        if depths[index] <= 0:
            continue
        cx, cy, radius, step = xs[index], ys[index], float(depths[index]), coarse / 2
        # The eight neighbors are tried in turn, each from the center as it
        # is by then; their depths are computed together and again from the
        # new center after every move.
        while step > 0.01:
            moved = False
            first = 0
            while first < 8:
                px = cx + _NEIGHBOR_DX[first:] * step
                py = cy + _NEIGHBOR_DY[first:] * step
                depths_here = ring.depths(px, py)
                deeper = np.flatnonzero(depths_here > radius)
                if len(deeper) == 0:
                    break
                k = int(deeper[0])
                cx, cy, radius = float(px[k]), float(py[k]), float(depths_here[k])
                moved = True
                first += k + 1
            if not moved:
                step /= 2
        if radius > best[2]:
            best = (cx, cy, radius)
    return best


def _fit_circles(windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares circles (Kasa) through each window of points.

    Parameters
    ----------
    windows : array of shape (number of windows, points per window, 2)

    Returns
    -------
    cx, cy, radius : arrays
        The circles.
    valid : boolean array
        False where the points lie on a line.
    """
    n = windows.shape[1]
    mean = windows.mean(axis=1)
    u = windows[:, :, 0] - mean[:, :1]
    v = windows[:, :, 1] - mean[:, 1:]
    suu, svv, suv = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1)
    suuu, svvv = (u * u * u).sum(1), (v * v * v).sum(1)
    suvv, svuu = (u * v * v).sum(1), (v * u * u).sum(1)
    determinant = suu * svv - suv * suv
    valid = np.abs(determinant) > 1e-9 * np.maximum(suu * svv, 1e-12)
    safe = np.where(valid, determinant, 1.0)
    a, b = (suuu + suvv) / 2, (svvv + svuu) / 2
    cu, cv = (a * svv - b * suv) / safe, (b * suu - a * suv) / safe
    radius = np.sqrt(cu * cu + cv * cv + (suu + svv) / n)
    valid &= np.isfinite(radius)
    return cu + mean[:, 0], cv + mean[:, 1], radius, valid


def _fit_circle(points: np.ndarray) -> Optional[_Circle]:
    cx, cy, radius, valid = _fit_circles(np.asarray(points, dtype=float)[None])
    if not valid[0]:
        return None
    return (float(cx[0]), float(cy[0]), float(radius[0]))


def _slack(radius: float, tolerance: float) -> float:
    return max(_SLACK_STEPS * tolerance, _SLACK_PART * radius, _SLACK_FLOOR)


def _corner_circles(
    polygon: np.ndarray,
    ring: _Ring,
    keys: Sequence[int],
    curve: np.ndarray,
    inscribed: float,
    sigma: float,
    tolerance: float,
) -> list[_Circle]:
    """Circles of the corners of a polygon of key points."""
    count = len(polygon)
    a = polygon - np.roll(polygon, 1, axis=0)
    b = np.roll(polygon, -1, axis=0) - polygon
    # How far the outline turns at each key point; positive where it bulges out.
    turns = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))

    # The ring is turned so that no corner runs across its start: to after a
    # point where it bends inward, or else after its longest side.
    inward = np.flatnonzero(turns <= 0)
    if len(inward):
        start = (int(inward[0]) + 1) % count
    else:
        start = (int(np.argmax(np.hypot(b[:, 0], b[:, 1]))) + 1) % count
    order = (np.arange(count) + start) % count
    points = polygon[order]
    turned = turns[order]
    bulges = turned > 0

    circles: list[_Circle] = []
    used = np.zeros(count, dtype=bool)

    def fit(low: int, high: int) -> None:
        """Fit the largest stretches first, then what is left on either side."""
        length = high - low + 1
        if length < 3:
            return
        stretch = points[low:high + 1]
        for size in range(length, 2, -1):
            windows = np.lib.stride_tricks.sliding_window_view(stretch, size, axis=0)
            windows = np.moveaxis(windows, 1, 2)  # (window, point, xy)
            cx, cy, radius, valid = _fit_circles(windows)
            slack = np.maximum(
                np.maximum(_SLACK_STEPS * tolerance, _SLACK_PART * radius), _SLACK_FLOOR)
            off = np.abs(
                np.hypot(windows[:, :, 0] - cx[:, None], windows[:, :, 1] - cy[:, None])
                - radius[:, None])
            good = valid & (radius <= inscribed * 1.03) & np.all(off <= slack[:, None], axis=1)
            for k in np.flatnonzero(good):
                # The circle has to lie inside the grain.
                if ring.depth(cx[k], cy[k]) < radius[k] - slack[k]:
                    continue
                first = low + int(k)
                circles.append((float(cx[k]), float(cy[k]), float(radius[k])))
                used[first:first + size] = True
                fit(low, first)
                fit(first + size - 1, high)
                return

    index = 0
    while index < count:
        if not bulges[index]:
            index += 1
            continue
        end = index
        while end + 1 < count and bulges[end + 1]:
            end += 1
        fit(index, end)
        index = end + 1

    # A corner too sharp for three key points to lie on it still counts. Its
    # radius is that of the smoothed outline around its point, which the
    # smoothing keeps from being smaller than about its own reach.
    sharp: list[tuple[int, _Circle]] = []
    reach = max(_round_half_up(2 * sigma), 4)
    total = len(curve)
    for position in range(count):
        turn = float(turned[position])
        if not bulges[position] or used[position] or turn <= 0.35:
            continue
        px, py = float(points[position, 0]), float(points[position, 1])
        # A kink left by the pixels turns out and straight back in; a corner
        # turns the outline for good. The turning is summed over the key
        # points within reach along the outline.
        net = turn
        for direction in (-1, 1):
            along, at = 0.0, position
            for _ in range(1, count):
                following = (at + direction + count) % count
                along += float(np.hypot(*(points[following] - points[at])))
                if along > 3 * sigma:
                    break
                net += float(turned[following])
                at = following
        if net <= 0.35:
            continue
        # A point left over on a corner that has its circle is not another corner.
        if any(
            abs(math.hypot(px - c[0], py - c[1]) - c[2]) <= max(3 * tolerance, 0.05 * c[2])
            for c in circles
        ):
            continue
        before = points[(position - 1) % count]
        after = points[(position + 1) % count]
        # The circle through the point and its two neighbors, held to the
        # grain less strictly than a corner's first fit.
        circle = _fit_circle(np.array([before, points[position], after]))
        if circle is not None and circle[2] <= inscribed * 1.1:
            slack = 2 * _slack(circle[2], tolerance)
            if ring.depth(circle[0], circle[1]) >= circle[2] - slack:
                sharp.append((position, (circle[0], circle[1], min(circle[2], inscribed))))
                continue
        # The largest circle that could touch both sides at this point. If it
        # is small the point lies on a tight curve and this is its radius; if
        # not, the corner is as sharp as the smoothing leaves it.
        to_before = before - points[position]
        to_after = after - points[position]
        length_before = float(np.hypot(*to_before))
        length_after = float(np.hypot(*to_after))
        widest = min(length_before, length_after) / 2 / math.tan(turn / 2)
        if widest <= inscribed:
            # Its center lies inward, on the line that halves the corner.
            ix = to_before[0] / length_before + to_after[0] / length_after
            iy = to_before[1] / length_before + to_after[1] / length_after
            norm = math.hypot(ix, iy)
            reach_in = widest / max(math.cos(turn / 2), 0.2)
            if norm > 0:
                center = (px + ix / norm * reach_in, py + iy / norm * reach_in)
            else:
                center = (px, py)
            sharp.append((position, (center[0], center[1], widest)))
            continue
        middle = int(keys[int(order[position])])
        around = curve[(middle + np.arange(-reach, reach + 1)) % total]
        # The circle has to bulge the way the corner does, from inside the grain.
        circle = _fit_circle(around)
        if circle is None:
            continue
        inside = ring.depth(circle[0], circle[1])
        if inside <= 0:
            continue
        sharp.append(
            (position, (circle[0], circle[1], min(circle[2], inside + tolerance, inscribed))))

    # Key points next to each other on one sharp corner make one corner.
    group: list[_Circle] = []

    def close() -> None:
        if group:
            radius = sum(c[2] for c in group) / len(group)
            middle = group[len(group) // 2]
            circles.append((middle[0], middle[1], radius))
            group.clear()

    last: Optional[tuple[int, np.ndarray]] = None
    for position, circle in sharp:
        point = points[position]
        if last is not None and (
            position != last[0] + 1
            or float(np.hypot(*(point - last[1]))) > 2.5 * circle[2]
        ):
            close()
        group.append(circle)
        last = (position, point)
    close()
    return circles


def chart_roundness(measured: float) -> float:
    """
    Put a measured roundness on the scale of Krumbein's (1941) chart.

    On drawn shapes with clean outlines the corner circles give Wadell's
    roundness directly. The outlines of real grains are rougher: smoothing
    them rounds the sharpest corners, and the remaining roughness reads as
    corners on round grains, so that the classes 0.1 to 0.9 of the chart are
    measured as 0.24 to 0.77. This curve, fitted to the 81 silhouettes of the
    chart, corrects for that; it leaves 1 at 1.

    Parameters
    ----------
    measured : float
        Mean corner radius over the radius of the inscribed circle.

    Returns
    -------
    float
        Roundness on the scale of Krumbein's chart, between 0 and 1.
    """
    short = 1 - min(max(measured, 0.0), 1.0)
    return min(max(1 - _CHART_SLOPE * short - _CHART_CURVE * short * short, 0.0), 1.0)


def measure_shape(
    outline: Union[np.ndarray, Sequence[Sequence[float]], "shapely.Polygon"],  # noqa: F821
    min_roundness_diameter: float = MIN_ROUNDNESS_DIAMETER,
) -> Optional[GrainShape]:
    """
    Measure the shape of a grain from its outline.

    Parameters
    ----------
    outline : array of shape (N, 2) or shapely.Polygon
        Outline of the grain as (x, y) coordinates in pixels, with or without
        a repeated closing point. For a polygon, the exterior is used.
    min_roundness_diameter : float, optional
        Smallest diameter of the circumscribed circle, in pixels, for which
        the roundness is computed. Defaults to 100.

    Returns
    -------
    GrainShape or None
        The shape measures; ``None`` if the outline has no area.
    """
    if hasattr(outline, "exterior"):
        outline = np.asarray(outline.exterior.coords)
    ring = _clean_ring(np.asarray(outline, dtype=float))
    if ring is None:
        return None
    area = abs(_signed_area(ring))
    hull = _convex_hull(ring)
    hull_area = abs(_signed_area(hull)) if len(hull) >= 3 else 0.0
    around = _enclosing_circle(hull)
    if not (area > 0 and hull_area > 0 and around is not None and around[2] > 0):
        return None

    # The steps of the pixels are smoothed out over a length that grows with
    # the grain, and the smoothed outline is reduced to key points.
    diameter = 2 * around[2]
    sigma = max(diameter * _SMOOTHING_PART, 1.5)
    smooth = _smooth(_resample(ring, 1.0), sigma)
    tolerance = max(diameter * _TOLERANCE_PART, 0.2)
    keys = _key_points(smooth, tolerance)
    if len(keys) < 3:
        return None
    polygon = smooth[keys]
    key_ring = _Ring(polygon)

    inside = _inscribed_circle(polygon, key_ring)
    if not inside[2] > 0:
        return None
    shape = GrainShape(
        solidity=min(area / hull_area, 1.0),
        inscribed_radius=min(inside[2], around[2]),
        inscribed_center=(inside[0], inside[1]),
        circumscribed_radius=around[2],
    )
    if diameter < min_roundness_diameter:
        return shape

    corners = _corner_circles(polygon, key_ring, keys, smooth, inside[2], sigma, tolerance)
    shape.corners = corners
    if corners:
        measured = min(sum(c[2] for c in corners) / len(corners) / inside[2], 1.0)
    else:
        measured = 1.0
    shape.corner_roundness = measured
    shape.roundness = chart_roundness(measured)
    return shape


# ---------------------------------------------------------------------------
# Orientation
# ---------------------------------------------------------------------------


def major_axis_bearing(orientation: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Direction of the major axis in degrees, clockwise from the top of the image.

    Parameters
    ----------
    orientation : float or array
        Orientation as measured by ``skimage.measure.regionprops`` and by
        :func:`segmenteverygrain.interactions.measure_ellipse`: the angle
        between the vertical (row) axis of the image and the major axis, in
        radians, counterclockwise.

    Returns
    -------
    float or array
        Bearing in degrees, at least 0 and less than 180.
    """
    bearing = np.mod(-np.degrees(orientation), 180.0)
    bearing = np.where(bearing >= 180.0, 0.0, bearing)
    return float(bearing) if np.ndim(bearing) == 0 else bearing


@dataclass
class OrientationStatistics:
    """
    Directions of the major axes of a set of grains.

    Attributes
    ----------
    total : int
        Number of grains measured.
    count : int
        Number of grains elongated enough to have a direction.
    mean_direction : float
        Mean direction of the major axes in degrees, from 0 to 180, clockwise
        from the top of the image.
    alignment : float
        Mean resultant length of the doubled angles: 0 with no preferred
        direction, 1 when all the axes are parallel.
    p_value : float
        Probability of this much alignment, or more, among axes drawn from a
        uniform distribution of directions (Rayleigh test).
    bins : numpy.ndarray
        Share of the grains (or of their area) in each bin of directions.
    bin_edges : numpy.ndarray
        Edges of the bins in degrees, from 0 to 180.
    """

    total: int
    count: int
    mean_direction: float
    alignment: float
    p_value: float
    bins: np.ndarray
    bin_edges: np.ndarray

    @property
    def has_preferred_direction(self) -> bool:
        """Whether the axes are aligned more than expected by chance (p < 0.05)."""
        return self.p_value < 0.05


def orientation_statistics(
    orientation: Sequence[float],
    major_axis_length: Sequence[float],
    minor_axis_length: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    min_elongation: float = 1.2,
    n_bins: int = 18,
) -> Optional[OrientationStatistics]:
    """
    Mean direction, alignment and Rayleigh test of the major axes of grains.

    Parameters
    ----------
    orientation : sequence of float
        Orientations of the grains in radians, as in the ``orientation``
        column of the grain summary (see :func:`major_axis_bearing`).
    major_axis_length, minor_axis_length : sequence of float
        Axis lengths of the grains, in any unit.
    weights : sequence of float, optional
        Weights of the grains, e.g., their areas for area-weighted statistics.
        With weights, the Rayleigh test uses Kish's effective number of grains
        instead of their count.
    min_elongation : float, optional
        Grains with a ratio of major to minor axis below this value are left
        out, as too equant to have a direction. Defaults to 1.2.
    n_bins : int, optional
        Number of bins of directions between 0 and 180 degrees. Defaults to 18
        (ten degrees each).

    Returns
    -------
    OrientationStatistics or None
        ``None`` if no grain is elongated enough to have a direction.
    """
    orientation = np.asarray(orientation, dtype=float)
    major = np.asarray(major_axis_length, dtype=float)
    minor = np.asarray(minor_axis_length, dtype=float)
    counted = np.isfinite(orientation) & (minor > 0)
    counted[counted] &= major[counted] / minor[counted] >= min_elongation
    if weights is None:
        w = np.ones(int(counted.sum()))
    else:
        w = np.asarray(weights, dtype=float)[counted]
    total_weight = w.sum()
    if not counted.any() or not total_weight > 0:
        return None

    bearing = np.asarray(major_axis_bearing(orientation[counted]), dtype=float)
    share = w / total_weight
    doubled = np.radians(2 * bearing)
    cosines = float(np.sum(share * np.cos(doubled)))
    sines = float(np.sum(share * np.sin(doubled)))
    bin_width = 180.0 / n_bins
    positions = np.minimum((bearing / bin_width).astype(int), n_bins - 1)
    bins = np.bincount(positions, weights=share, minlength=n_bins)

    alignment = min(math.hypot(cosines, sines), 1.0)
    mean = math.degrees(math.atan2(sines, cosines)) / 2
    if mean < 0:
        mean += 180

    # With weights, a few large grains carry most of the weight, so the test
    # counts fewer grains than there are (Kish's effective number).
    number = 1 / float(np.sum(share * share))
    z = number * alignment * alignment
    correction = (
        1
        + (2 * z - z**2) / (4 * number)
        - (24 * z - 132 * z**2 + 76 * z**3 - 9 * z**4) / (288 * number**2)
    )
    p_value = min(max(math.exp(-z) * correction, 0.0), 1.0)
    return OrientationStatistics(
        total=len(orientation),
        count=int(counted.sum()),
        mean_direction=mean,
        alignment=alignment,
        p_value=p_value,
        bins=bins,
        bin_edges=np.linspace(0, 180, n_bins + 1),
    )


def plot_rose_diagram(
    statistics: OrientationStatistics,
    ax: Optional["matplotlib.axes.Axes"] = None,  # noqa: F821
    color: str = "tab:blue",
    mean_color: str = "tab:orange",
) -> "matplotlib.axes.Axes":  # noqa: F821
    """
    Plot a rose diagram of the major axes of the grains.

    Each bin of directions is drawn as a wedge on both sides of the center,
    because an axis points both ways. The area of a wedge, not its length, is
    proportional to the share of the grains in the bin. Zero degrees is at the
    top of the image and angles increase clockwise. The mean direction is
    drawn if the Rayleigh test finds a preferred direction (p < 0.05).

    Parameters
    ----------
    statistics : OrientationStatistics
        Output of :func:`orientation_statistics`.
    ax : matplotlib polar axes, optional
        Axes to draw on; created if not given.
    color : str, optional
        Color of the wedges.
    mean_color : str, optional
        Color of the line of the mean direction.

    Returns
    -------
    matplotlib.axes.Axes
        The polar axes of the diagram.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    largest = max(float(np.max(statistics.bins)), np.finfo(float).tiny)
    lengths = np.sqrt(statistics.bins / largest)
    starts = np.radians(statistics.bin_edges[:-1])
    width = np.radians(np.diff(statistics.bin_edges))
    for turn in (0.0, np.pi):
        ax.bar(starts + turn, lengths, width=width, align="edge",
               facecolor=color, edgecolor=color, alpha=0.55, linewidth=0.7)
    if statistics.has_preferred_direction:
        mean = np.radians(statistics.mean_direction)
        ax.plot([mean, mean + np.pi], [1, 1], color=mean_color, linewidth=2,
                solid_capstyle="round")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels([])
    ax.set_thetagrids(np.arange(0, 360, 30))
    return ax
