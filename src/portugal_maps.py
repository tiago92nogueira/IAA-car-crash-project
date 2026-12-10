"""Choropleth and proportional-symbol maps of Portugal with matplotlib only (no GeoPandas).

The boundaries are the simplified CAOP files built by ``build_portugal_boundaries.py``
(WGS84 longitude/latitude). Mainland Portugal is drawn in the main axes; the Azores and Madeira are
drawn in two inset panels placed in the Atlantic, as is usual for maps of Portugal (their position is
schematic, their scale is not the mainland's).

Longitude/latitude are drawn with a local aspect ratio of 1 / cos(latitude), which keeps shapes
correct at the scale of each panel.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.path import Path as MplPath

REGIONS = ("Mainland", "Azores", "Madeira")
# lon_min, lon_max, lat_min, lat_max
EXTENTS = {
    "Mainland": (-13.7, -6.05, 36.85, 42.2),
    "Azores": (-31.35, -24.95, 36.85, 39.8),
    "Madeira": (-17.35, -16.2, 32.55, 33.15),
}
# Inset positions in axes fraction of the mainland panel: [x0, y0, width, height].
INSETS = {"Azores": [0.0, 0.64, 0.54, 0.30], "Madeira": [0.12, 0.33, 0.30, 0.22]}
NO_DATA_COLOR = "#e6e6e6"
EDGE_COLOR = "#ffffff"
OUTLINE_COLOR = "#4d4d4d"


@dataclass
class Area:
    key: str
    region: str
    props: dict
    path: MplPath
    centroid: tuple


def _ring_area_centroid(ring: np.ndarray):
    x, y = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2
    if a == 0:
        return 0.0, (x.mean(), y.mean())
    return a, ((x + x1) @ cross / (6 * a), (y + y1) @ cross / (6 * a))


def _geometry_to_path(geometry: dict):
    verts, codes, total, cx, cy = [], [], 0.0, 0.0, 0.0
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    for polygon in polygons:
        for k, ring in enumerate(polygon):
            r = np.asarray(ring, dtype=float)
            verts.extend(r.tolist())
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(r) - 2) + [MplPath.CLOSEPOLY])
            if k == 0:  # area-weighted centroid from exterior rings
                a, (x, y) = _ring_area_centroid(r)
                total += abs(a); cx += abs(a) * x; cy += abs(a) * y
    centroid = (cx / total, cy / total) if total else (np.nan, np.nan)
    return MplPath(np.asarray(verts), codes), centroid


def load_areas(path: Path, key: str, region_field: str | None = "region") -> list[Area]:
    """Read a GeoJSON FeatureCollection into drawable areas keyed by ``properties[key]``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    areas = []
    for f in data["features"]:
        props = f["properties"]
        mpl_path, centroid = _geometry_to_path(f["geometry"])
        region = props.get(region_field, "Mainland") if region_field else "Mainland"
        areas.append(Area(str(props[key]), region, props, mpl_path, centroid))
    return areas


def locate_points(areas: list[Area], lon, lat) -> np.ndarray:
    """Index of the area containing each point (-1 if none). Used to validate recorded municipalities."""
    pts = np.column_stack([lon, lat])
    out = np.full(len(pts), -1, dtype=int)
    for i, area in enumerate(areas):
        x0, y0 = area.path.vertices.min(axis=0)
        x1, y1 = area.path.vertices.max(axis=0)
        cand = np.flatnonzero((out < 0) & (pts[:, 0] >= x0) & (pts[:, 0] <= x1)
                              & (pts[:, 1] >= y0) & (pts[:, 1] <= y1))
        if len(cand):
            inside = area.path.contains_points(pts[cand])
            out[cand[inside]] = i
    return out


def _set_extent(ax, region: str):
    lon0, lon1, lat0, lat1 = EXTENTS[region]
    ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.deg2rad((lat0 + lat1) / 2)), adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])


class PortugalMap:
    """One map panel: mainland axes plus Azores and Madeira insets that share styling."""

    def __init__(self, ax, title: str | None = None, inset_labels: bool = True):
        self.axes = {"Mainland": ax}
        _set_extent(ax, "Mainland")
        for side in ax.spines.values():
            side.set_visible(False)
        for region, rect in INSETS.items():
            inset = ax.inset_axes(rect)
            _set_extent(inset, region)
            for side in inset.spines.values():
                side.set_edgecolor("#9a9a9a"); side.set_linewidth(0.6)
            if inset_labels:
                inset.text(0.02, 0.97, region, transform=inset.transAxes, ha="left", va="top",
                           fontsize=7, color="#555555")
            self.axes[region] = inset
        if title:
            ax.set_title(title, fontsize=10.5, fontweight="bold")

    def fill(self, areas: list[Area], values: dict, cmap, norm, missing_hatch: str | None = "////",
             edgecolor=EDGE_COLOR, linewidth=0.25):
        """Colour each area by ``values[area.key]``; areas without a finite value are grey (hatched)."""
        cmap = plt.get_cmap(cmap)
        for region, ax in self.axes.items():
            sub = [a for a in areas if a.region == region]
            have = [a for a in sub if np.isfinite(values.get(a.key, np.nan))]
            miss = [a for a in sub if not np.isfinite(values.get(a.key, np.nan))]
            if have:
                colors = cmap(norm(np.array([values[a.key] for a in have])))
                ax.add_collection(PathCollection([a.path for a in have], facecolors=colors,
                                                 edgecolors=edgecolor if edgecolor else colors,
                                                 linewidths=linewidth, zorder=1))
            if miss:
                coll = PathCollection([a.path for a in miss], facecolors=NO_DATA_COLOR,
                                      edgecolors="#b5b5b5", linewidths=linewidth, zorder=1)
                if missing_hatch:
                    coll.set_hatch(missing_hatch)
                ax.add_collection(coll)

    def outline(self, areas: list[Area], color=OUTLINE_COLOR, linewidth=0.6, zorder=2):
        for region, ax in self.axes.items():
            sub = [a.path for a in areas if a.region == region]
            if sub:
                ax.add_collection(PathCollection(sub, facecolors="none", edgecolors=color,
                                                 linewidths=linewidth, zorder=zorder))

    def circles(self, points: dict, sizes: dict, color="#2b5d8a", edgecolor="white", alpha=0.85, zorder=3):
        """Proportional symbols: ``points[key] = (lon, lat, region)``, ``sizes[key]`` in points²."""
        for region, ax in self.axes.items():
            keys = [k for k, p in points.items() if p[2] == region and sizes.get(k, 0) > 0]
            keys.sort(key=lambda k: -sizes[k])  # big circles first, small ones on top
            if keys:
                ax.scatter([points[k][0] for k in keys], [points[k][1] for k in keys],
                           s=[sizes[k] for k in keys], color=color, edgecolor=edgecolor,
                           linewidth=0.6, alpha=alpha, zorder=zorder)

    def label(self, points: dict, labels: dict, fontsize=6.5, color="#222222"):
        for key, text in labels.items():
            if key in points:
                lon, lat, region = points[key]
                self.axes[region].text(lon, lat, text, fontsize=fontsize, ha="center", va="center",
                                       color=color, zorder=4)
