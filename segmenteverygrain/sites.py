"""
Site collections: segmented photos gathered in a folder for showing on a map.

A site collection is a folder with three things in it:

- ``sites.geojson``: one point per photo, in latitude and longitude (WGS 84),
  with the number of grains, the percentiles of the grain sizes and the
  directions of the major axes as properties. It opens in QGIS and other GIS
  software.
- ``thumbnails/``: a small picture of each photo with its grains.
- ``sites.kmz``: the same points for Google Earth, with the pictures inside.

The GeoJSON file is the one that is read back; the KMZ file is written again
from it after every change. The files have the layout of the site collections
of the SegmentEveryGrain iOS and macOS apps, so that a collection can be
added to from the apps and from Python alike. As in the apps, sizes are in
millimeters when the photo has a scale and in pixels when it has none.

The location of a photo is taken from its EXIF metadata
(:func:`read_photo_location`), which phones and many cameras record.
"""

from __future__ import annotations

import datetime
import html
import json
import math
import os
import zipfile
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from . import grain_shape

SITES_FILE = "sites.geojson"
KMZ_FILE = "sites.kmz"
THUMBNAIL_FOLDER = "thumbnails"

_GPS_IFD = 0x8825
_EXIF_IFD = 0x8769
_DATE_TIME_ORIGINAL = 0x9003
_OFFSET_TIME_ORIGINAL = 0x9011

#: Matplotlib's ``tab20b`` colors, which the apps use for grains.
_PALETTE = [
    0x393B79, 0x5254A3, 0x6B6ECF, 0x9C9EDE, 0x637939, 0x8CA252, 0xB5CF6B,
    0xCEDB9C, 0x8C6D31, 0xBD9E39, 0xE7BA52, 0xE7CB94, 0x843C39, 0xAD494A,
    0xD6616B, 0xE7969C, 0x7B4173, 0xA55194, 0xCE6DBD, 0xDE9ED6,
]


# ---------------------------------------------------------------------------
# Location of a photo
# ---------------------------------------------------------------------------


def _degrees(value) -> Optional[float]:
    """Degrees from an EXIF (degrees, minutes, seconds) triple or a number."""
    try:
        if isinstance(value, (tuple, list)):
            parts = [float(part) for part in value]
            return sum(part / 60.0**i for i, part in enumerate(parts[:3]))
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _text(value) -> Optional[str]:
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="ignore")
    if not isinstance(value, str):
        return None
    return value.strip("\x00 ").strip() or None


def _iso_time(taken: Optional[str], offset: Optional[str]) -> Optional[str]:
    """EXIF "2026:05:17 10:22:31" (and "-05:00") as "2026-05-17T10:22:31-05:00"."""
    if taken is None:
        return None
    parts = taken.split(" ")
    if len(parts) != 2 or len(parts[0]) != 10 or len(parts[1]) < 8:
        return None
    text = parts[0].replace(":", "-") + "T" + parts[1][:8]
    if offset is not None and len(offset) == 6 and offset[0] in "+-":
        text += offset
    return text


def _valid_location(
    latitude: Optional[float],
    longitude: Optional[float],
    altitude: Optional[float] = None,
    time: Optional[str] = None,
) -> Optional[dict]:
    if latitude is None or longitude is None:
        return None
    latitude, longitude = float(latitude), float(longitude)
    # A position of exactly 0, 0 is what a camera without a fix writes.
    if (
        not (math.isfinite(latitude) and math.isfinite(longitude))
        or abs(latitude) > 90
        or abs(longitude) > 180
        or (latitude == 0 and longitude == 0)
    ):
        return None
    if altitude is not None:
        altitude = float(altitude)
        if not math.isfinite(altitude):
            altitude = None
    return {
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "time": time,
    }


def read_photo_location(image_file: Union[str, os.PathLike]) -> Optional[dict]:
    """
    Read where and when a photo was taken from its EXIF metadata.

    Parameters
    ----------
    image_file : str or path
        The image file (JPEG, HEIC with a suitable Pillow plugin, TIFF, ...).

    Returns
    -------
    location : dict or None
        ``"latitude"`` and ``"longitude"`` in degrees (north and east are
        positive), ``"altitude"`` in meters above sea level (or None) and
        ``"time"``, the time the photo was taken in the local time of the
        camera, such as ``"2026-05-17T10:22:31"``, followed by the offset
        from UTC (``"-05:00"``) when the photo records one (or None).
        ``None`` if the file records no position.
    """
    with Image.open(image_file) as image:
        exif = image.getexif()
        gps = dict(exif.get_ifd(_GPS_IFD))
        details = dict(exif.get_ifd(_EXIF_IFD))
    latitude = _degrees(gps.get(2))
    longitude = _degrees(gps.get(4))
    if latitude is None or longitude is None:
        return None
    # The values are unsigned; the references give the hemisphere.
    if (_text(gps.get(1)) or "").upper() == "S":
        latitude = -abs(latitude)
    if (_text(gps.get(3)) or "").upper() == "W":
        longitude = -abs(longitude)
    altitude = _degrees(gps.get(6))
    if altitude is not None:
        reference = gps.get(5)
        if isinstance(reference, bytes):
            reference = reference[0] if reference else 0
        if reference == 1:
            altitude = -abs(altitude)
    time = _iso_time(
        _text(details.get(_DATE_TIME_ORIGINAL)),
        _text(details.get(_OFFSET_TIME_ORIGINAL)),
    )
    return _valid_location(latitude, longitude, altitude, time)


# ---------------------------------------------------------------------------
# Thumbnails
# ---------------------------------------------------------------------------


def site_thumbnail(
    image: np.ndarray, grains: Sequence, max_side: int = 800
) -> Image.Image:
    """
    A small picture of an image with its grains drawn on it.

    Parameters
    ----------
    image : numpy.ndarray
        RGB image of shape ``(H, W, 3)``, uint8.
    grains : sequence
        Shapely polygons or :class:`~segmenteverygrain.Grain` objects, in
        the pixel coordinates of the image.
    max_side : int
        Longest side of the picture, in pixels. Defaults to 800.

    Returns
    -------
    PIL.Image.Image
        The picture (RGB).
    """
    image = np.asarray(image)
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    picture = Image.fromarray(image[:, :, :3]).convert("RGB")
    picture = picture.resize(size, Image.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for index, grain in enumerate(grains):
        polygon = getattr(grain, "polygon", grain)
        points = [(x * scale, y * scale) for x, y in polygon.exterior.coords]
        if len(points) < 4:
            continue
        color = _PALETTE[index % len(_PALETTE)]
        fill = ((color >> 16) & 0xFF, (color >> 8) & 0xFF, color & 0xFF, 107)
        draw.polygon(points, fill=fill, outline=(255, 255, 255, 191))
    return Image.alpha_composite(picture, overlay).convert("RGB")


# ---------------------------------------------------------------------------
# The collection
# ---------------------------------------------------------------------------


def _significant(value: float, digits: int = 4) -> float:
    """``digits`` significant digits, so that the file is not full of noise."""
    value = float(value)
    if not math.isfinite(value) or value == 0:
        return 0
    return round(value, digits - 1 - int(math.floor(math.log10(abs(value)))))


def _safe_file_name(name: str) -> str:
    """A name that is safe as a file name on every system."""
    text = "".join("_" if c in '/\\:*?"<>|\n\r\t' else c for c in name).strip(" ")
    return "photo" + text if not text or text.startswith(".") else text


def _read_features(file: str) -> list:
    if not os.path.exists(file):
        return []
    with open(file, encoding="utf-8") as stream:
        document = json.load(stream)
    features = document.get("features") if isinstance(document, dict) else None
    if not isinstance(features, list):
        # Refused rather than replaced: the file may be someone's work.
        raise ValueError(f"{file} is not a site file.")
    return features


def _format_size(value) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "–"
    magnitude = abs(value)
    digits = 0 if magnitude >= 100 else 1 if magnitude >= 10 else 2 if magnitude >= 1 else 3
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _write_kmz(features: list, folder: str) -> None:
    """Write ``sites.kmz`` from the features of ``sites.geojson``."""
    kml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "<Document>",
        "<name>Segment Every Grain sites</name>",
    ]
    pictures: list[tuple[str, bytes]] = []
    for feature in features:
        properties = feature.get("properties") or {}
        name = properties.get("name")
        position = (feature.get("geometry") or {}).get("coordinates") or []
        if not isinstance(name, str) or len(position) < 2:
            continue
        unit = properties.get("unit") or "px"
        lines = []
        picture = properties.get("thumbnail")
        if isinstance(picture, str) and os.path.exists(os.path.join(folder, picture)):
            with open(os.path.join(folder, picture), "rb") as stream:
                pictures.append((picture, stream.read()))
            # Pictures are found by their path inside the KMZ file.
            lines.append(f'<img src="{html.escape(picture)}" width="400"/>')
        lines.append(f"{int(properties.get('grains') or 0)} grains")
        for axis in ("minor", "major"):
            sizes = ", ".join(
                _format_size(properties.get(f"{d}_{axis}")) for d in ("d16", "d50", "d84")
            )
            lines.append(f"{axis.capitalize()} axis D16, D50, D84: {sizes} {unit}")
        if unit == "px":
            lines.append("No scale was set, so sizes are in pixels.")
        alignment = properties.get("alignment")
        direction = properties.get("mean_direction")
        probability = properties.get("rayleigh_p")
        if None not in (alignment, direction, probability):
            strength = f"alignment {alignment:.2f}"
            if probability < 0.05:
                lines.append(
                    f"Major axes: mean direction {round(direction)}° clockwise "
                    f"from the top of the photo, {strength}"
                )
            else:
                lines.append(f"Major axes: no preferred direction, {strength}")
        if isinstance(properties.get("time"), str):
            lines.append(html.escape(properties["time"]))
        coordinates = ",".join(repr(float(value)) for value in position)
        # Nothing in the lines can end the CDATA section early: every ">"
        # that comes from a name or a path is escaped.
        kml += [
            "<Placemark>",
            f"<name>{html.escape(name)}</name>",
            f"<description><![CDATA[{'<br/>'.join(lines)}]]></description>",
            f"<Point><coordinates>{coordinates}</coordinates></Point>",
            "</Placemark>",
        ]
    kml += ["</Document>", "</kml>", ""]
    temporary = os.path.join(folder, KMZ_FILE + ".tmp")
    # Stored as they are: JPEG pictures do not shrink further. Google Earth
    # reads the first KML file of the archive.
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("doc.kml", "\n".join(kml))
        for path, data in pictures:
            archive.writestr(path, data)
    os.replace(temporary, os.path.join(folder, KMZ_FILE))


def add_site(
    folder: Union[str, os.PathLike],
    grains: Sequence,
    image: Union[str, os.PathLike, np.ndarray],
    name: Optional[str] = None,
    location: Optional[Union[dict, Sequence[float]]] = None,
    px_per_m: Optional[float] = None,
    min_elongation: float = 1.2,
    edge_grains_left_out: bool = False,
) -> tuple[int, bool]:
    """
    Add a segmented photo to a site collection.

    The collection is a folder with ``sites.geojson`` (one point per photo,
    with the grain sizes as properties), ``thumbnails/`` (a picture of each
    photo with its grains) and ``sites.kmz`` (the same for Google Earth).
    The folder and the files are created if they do not exist. A photo with
    the name of one that is already in the collection replaces it.

    Parameters
    ----------
    folder : str or path
        The folder of the collection.
    grains : sequence
        The grains of the photo: :class:`~segmenteverygrain.Grain` objects
        or shapely polygons, in the pixel coordinates of the image.
    image : str, path or numpy.ndarray
        The photo: an image file, from which the location is read as well,
        or an RGB array of shape ``(H, W, 3)``; ``name`` and ``location``
        must then be given.
    name : str, optional
        Name of the site. Defaults to the name of the image file without
        its extension.
    location : dict or (latitude, longitude[, altitude]), optional
        Where the photo was taken, in degrees (WGS 84), with the altitude in
        meters; a dict may also have ``"time"``. Defaults to the location in
        the EXIF metadata of the image file (see
        :func:`read_photo_location`).
    px_per_m : float, optional
        Scale of the photo in pixels per meter. Sizes are then written in
        millimeters; without it they are in pixels.
    min_elongation : float
        Grains with a ratio of major to minor axis below this value are
        left out of the directions (see
        :func:`~segmenteverygrain.orientation_statistics`). Defaults to 1.2.
    edge_grains_left_out : bool
        Whether grains cut by the edge of the photo were removed from
        ``grains``; this is only recorded in the file.

    Returns
    -------
    count : int
        Number of sites in the collection.
    replaced : bool
        Whether a site with the same name was replaced.

    Notes
    -----
    The percentiles are those of :func:`segmenteverygrain.weighted_percentile`,
    by number of grains (``d50_minor``, ...) and weighted by grain area
    (``d50_minor_weighted``, ...). The apps take the first grain size at
    which the cumulative curve reaches the percentile, without interpolating,
    so their values for the same grains can differ slightly.
    """
    from . import interactions
    from .segmenteverygrain import weighted_percentile

    folder = os.fspath(folder)
    image_file = None
    if isinstance(image, (str, os.PathLike)):
        image_file = os.fspath(image)
        # As load_img reads it, so that the grains fit the picture.
        with Image.open(image_file) as opened:
            pixels = np.asarray(opened.convert("RGB"))
        if name is None:
            name = os.path.splitext(os.path.basename(image_file))[0]
        if location is None:
            location = read_photo_location(image_file)
            if location is None:
                raise ValueError(
                    f"{os.path.basename(image_file)} records no location; "
                    "pass location=(latitude, longitude)."
                )
    else:
        pixels = np.asarray(image)
        if name is None:
            raise ValueError("A name is needed when the image is an array.")
        if location is None:
            raise ValueError(
                "A location is needed when the image is an array: "
                "pass location=(latitude, longitude)."
            )
    if isinstance(location, dict):
        place = _valid_location(
            location.get("latitude"),
            location.get("longitude"),
            location.get("altitude"),
            location.get("time"),
        )
    else:
        values = list(location)
        place = _valid_location(*values[:3]) if len(values) >= 2 else None
        if place is not None and image_file is not None:
            # The time the photo was taken is still that of the file.
            place["time"] = (read_photo_location(image_file) or {}).get("time")
    if place is None:
        raise ValueError(f"{location!r} is not a valid location.")

    grains = list(grains)
    if len(grains) == 0:
        raise ValueError("There are no grains: segment the image first.")
    if not hasattr(grains[0], "polygon"):
        grains = interactions.polygons_to_grains(grains, image=pixels)
    for grain in grains:
        if grain.data is None:
            if grain.image is None:
                grain.image = pixels
            grain.measure()
    major = np.array([float(g.data["major_axis_length"]) for g in grains])
    minor = np.array([float(g.data["minor_axis_length"]) for g in grains])
    area = np.array([float(g.data["area"]) for g in grains])
    orientation = np.array([float(g.data["orientation"]) for g in grains])

    pixels_per_mm = None if not px_per_m else float(px_per_m) / 1000.0
    factor = 1.0 if pixels_per_mm is None else 1.0 / pixels_per_mm

    os.makedirs(os.path.join(folder, THUMBNAIL_FOLDER), exist_ok=True)
    picture = f"{THUMBNAIL_FOLDER}/{_safe_file_name(name)}.jpg"
    file = os.path.join(folder, SITES_FILE)
    features = _read_features(file)  # before anything is written
    site_thumbnail(pixels, grains).save(
        os.path.join(folder, picture), "JPEG", quality=80
    )

    # Seven decimals of a degree are about a centimeter.
    latitude = round(place["latitude"], 7)
    longitude = round(place["longitude"], 7)
    altitude = None if place["altitude"] is None else round(place["altitude"], 1)
    properties = {
        "name": name,
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "time": place["time"],
        "grains": len(grains),
        "edge_grains_left_out": bool(edge_grains_left_out),
        "unit": "px" if pixels_per_mm is None else "mm",
        "pixels_per_mm": None if pixels_per_mm is None else _significant(pixels_per_mm),
        "thumbnail": picture,
        "added": datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }
    for suffix, weights in (("", None), ("_weighted", area)):
        for axis, sizes in (("minor", minor), ("major", major)):
            d16, d50, d84 = weighted_percentile(sizes * factor, [16, 50, 84], weights)
            properties[f"d16_{axis}{suffix}"] = _significant(d16)
            properties[f"d50_{axis}{suffix}"] = _significant(d50)
            properties[f"d84_{axis}{suffix}"] = _significant(d84)
        # The mean direction is written even where the axes point every way
        # alike; the alignment and the probability say what it is worth.
        directions = grain_shape.orientation_statistics(
            orientation, major, minor, weights=weights, min_elongation=min_elongation
        )
        properties[f"mean_direction{suffix}"] = (
            None if directions is None else round(directions.mean_direction, 1)
        )
        properties[f"alignment{suffix}"] = (
            None if directions is None else round(directions.alignment, 3)
        )
        properties[f"rayleigh_p{suffix}"] = (
            None if directions is None else _significant(directions.p_value)
        )
        if weights is None:
            properties["grains_with_direction"] = (
                0 if directions is None else int(directions.count)
            )
    properties["min_elongation"] = round(float(min_elongation), 2)
    position = [longitude, latitude] + ([] if altitude is None else [altitude])
    feature = {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": position},
        "properties": properties,
    }

    replaced = False
    for index, existing in enumerate(features):
        if (existing.get("properties") or {}).get("name") == name:
            features[index] = feature
            replaced = True
            break
    else:
        features.append(feature)
    document = {"type": "FeatureCollection", "name": "sites", "features": features}
    temporary = file + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, file)
    _write_kmz(features, folder)
    return len(features), replaced


def read_sites(folder: Union[str, os.PathLike]) -> pd.DataFrame:
    """
    Read the sites of a site collection.

    Parameters
    ----------
    folder : str or path
        The folder of the collection (with ``sites.geojson`` in it).

    Returns
    -------
    sites : pandas.DataFrame
        One row per site, in the order they were added, with the properties
        of ``sites.geojson`` as columns (``name``, ``latitude``,
        ``longitude``, ``altitude``, ``time``, ``grains``, ``unit``,
        ``d50_minor``, ...). ``thumbnail`` is the full path of the picture.
        Empty if the folder has no collection.
    """
    folder = os.fspath(folder)
    rows = []
    for feature in _read_features(os.path.join(folder, SITES_FILE)):
        properties = dict(feature.get("properties") or {})
        position = (feature.get("geometry") or {}).get("coordinates") or []
        if not isinstance(properties.get("name"), str) or len(position) < 2:
            continue
        properties["longitude"] = float(position[0])
        properties["latitude"] = float(position[1])
        if isinstance(properties.get("thumbnail"), str):
            properties["thumbnail"] = os.path.join(folder, properties["thumbnail"])
        rows.append(properties)
    return pd.DataFrame(rows)


def remove_site(folder: Union[str, os.PathLike], name: str) -> int:
    """
    Remove a site from a site collection, with its picture.

    Parameters
    ----------
    folder : str or path
        The folder of the collection.
    name : str
        Name of the site.

    Returns
    -------
    count : int
        Number of sites left in the collection.
    """
    folder = os.fspath(folder)
    file = os.path.join(folder, SITES_FILE)
    features = _read_features(file)
    kept = [f for f in features if (f.get("properties") or {}).get("name") != name]
    if len(kept) == len(features):
        raise KeyError(f"There is no site named {name!r} in {folder}.")
    for feature in features:
        properties = feature.get("properties") or {}
        picture = properties.get("thumbnail")
        if properties.get("name") == name and isinstance(picture, str):
            path = os.path.join(folder, picture)
            if os.path.exists(path):
                os.remove(path)
    document = {"type": "FeatureCollection", "name": "sites", "features": kept}
    temporary = file + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
    os.replace(temporary, file)
    _write_kmz(kept, folder)
    return len(kept)
