"""Build the simplified administrative boundaries of Portugal used by the profile maps.

Run once from the project root (needs internet access only if the source files are not given):

    .venv/bin/python src/build_portugal_boundaries.py
    .venv/bin/python src/build_portugal_boundaries.py --source-dir /path/with/downloaded/geojson

Source
------
Carta Administrativa Oficial de Portugal (CAOP), Direção-Geral do Território (DGT), distributed as
GeoJSON by the public repository https://github.com/nmota/caop_GeoJSON (generated from the DGT WFS):

* ``Portugal_Municipalities.geojson``: the 308 municipalities (mainland, Madeira and Azores), CRS84.
* ``ContinenteDistritos.geojson``: the 18 mainland districts, PT-TM06/ETRS89 (EPSG:3763).

Output (``data/external/boundaries/``), WGS84 longitude/latitude, coordinates rounded to 5 decimals
and lines simplified with Ramer-Douglas-Peucker (about 60-100 m), which is invisible at map scale:

* ``portugal_municipalities_caop.geojson``: properties ``dico``, ``municipality``, ``district_code``,
  ``district``, ``region`` (Mainland / Madeira / Azores) and ``island``.
* ``portugal_mainland_districts_caop.geojson``: properties ``district_code`` and ``district``.

Only the Python standard library, NumPy and pyproj (already in the project environment) are used.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from pyproj import Transformer

BASE_URL = "https://raw.githubusercontent.com/nmota/caop_GeoJSON/master/"
MUNICIPALITIES_FILE = "Portugal_Municipalities.geojson"
DISTRICTS_FILE = "ContinenteDistritos.geojson"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data" / "external" / "boundaries"

LOWER_WORDS = {"de", "da", "do", "das", "dos", "e", "a", "o"}
# Official names abbreviated in the source.
NAME_FIXES = {"4501": "Calheta de São Jorge"}


def title_pt(name: str) -> str:
    """'MONTEMOR-O-NOVO' -> 'Montemor-o-Novo' (Portuguese particles in lower case, hyphens kept)."""
    def cap(word: str, first: bool) -> str:
        lw = word.lower()
        return lw if (not first and lw in LOWER_WORDS) else lw[:1].upper() + lw[1:]

    out = []
    for i, word in enumerate(name.strip().split()):
        parts = word.split("-")
        out.append("-".join(cap(part, i == 0 and j == 0) for j, part in enumerate(parts)))
    return " ".join(out)


def rdp(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification of an open polyline (iterative)."""
    if len(points) < 3:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        a, b = points[start], points[end]
        seg = points[start + 1:end]
        ab = b - a
        norm = np.hypot(*ab)
        if norm == 0:
            dist = np.hypot(*(seg - a).T)
        else:
            dist = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / norm
        idx = int(np.argmax(dist))
        if dist[idx] > tolerance:
            mid = start + 1 + idx
            keep[mid] = True
            stack.extend([(start, mid), (mid, end)])
    return points[keep]


def simplify_ring(ring, tolerance: float):
    pts = np.asarray(ring, dtype=float)[:, :2]
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return None
    # Split the closed ring at its farthest point from the start so RDP keeps both halves.
    far = int(np.argmax(np.hypot(*(pts - pts[0]).T)))
    first = rdp(pts[:far + 1], tolerance)
    second = rdp(np.vstack([pts[far:], pts[:1]]), tolerance)
    simple = np.vstack([first, second[1:]])
    if len(simple) < 4:  # 3 distinct vertices + closing vertex
        return None
    return np.round(simple, 5).tolist()


def simplify_geometry(geometry: dict, tolerance: float, transform=None) -> dict | None:
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    out = []
    for polygon in polygons:
        rings = []
        for k, ring in enumerate(polygon):
            ring = np.asarray(ring, dtype=float)[:, :2]
            if transform is not None:
                lon, lat = transform.transform(ring[:, 0], ring[:, 1])
                ring = np.column_stack([lon, lat])
            simple = simplify_ring(ring, tolerance)
            if simple is None:
                if k == 0:  # exterior collapsed: drop the polygon (tiny islet)
                    rings = []
                    break
                continue
            rings.append(simple)
        if rings:
            out.append(rings)
    if not out:
        return None
    return {"type": "MultiPolygon", "coordinates": out}


def load_geojson(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fetch_sources(source_dir: Path | None) -> Path:
    if source_dir is not None:
        return source_dir
    tmp = Path(tempfile.mkdtemp(prefix="caop_"))
    for name in (MUNICIPALITIES_FILE, DISTRICTS_FILE):
        print(f"Downloading {BASE_URL + name}")
        urllib.request.urlretrieve(BASE_URL + name, tmp / name)
    return tmp


def build(source_dir: Path | None = None, out_dir: Path = OUT_DIR) -> None:
    src = fetch_sources(source_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    muni = load_geojson(src / MUNICIPALITIES_FILE)
    features = []
    for f in muni["features"]:
        p = f["properties"]
        dico = p["DICO"]
        name = p["Concelho"] or p["MUNICIPIO"]
        if dico.startswith(("31", "32")):
            region, island = "Madeira", (p["Distrito"] or "").replace(" (Madeira)", "")
            district = "Região Autónoma da Madeira"
        elif dico[:1] == "4":
            region, island = "Azores", title_pt((p["ILHA"] or "").replace(" (AÇORES)", ""))
            district = "Região Autónoma dos Açores"
        else:
            region, island, district = "Mainland", None, title_pt(p["Distrito"])
        tol = 0.0007 if region == "Mainland" else 0.0003
        geom = simplify_geometry(f["geometry"], tol)
        if geom is None:
            raise ValueError(f"municipality {dico} collapsed during simplification")
        features.append({"type": "Feature", "geometry": geom, "properties": {
            "dico": dico, "municipality": NAME_FIXES.get(dico, title_pt(name)), "district_code": dico[:2],
            "district": district, "region": region, "island": island}})
    assert len(features) == 308 and len({f["properties"]["dico"] for f in features}) == 308

    dist = load_geojson(src / DISTRICTS_FILE)
    crs = dist.get("crs", {}).get("properties", {}).get("name", "")
    assert crs.endswith("3763"), f"unexpected district CRS {crs!r}"
    to_wgs84 = Transformer.from_crs("EPSG:3763", "EPSG:4326", always_xy=True)
    districts = []
    for f in dist["features"]:
        geom = simplify_geometry(f["geometry"], 0.0007, transform=to_wgs84)
        districts.append({"type": "Feature", "geometry": geom, "properties": {
            "district_code": f["properties"]["DI"], "district": title_pt(f["properties"]["Distrito"])}})
    assert len(districts) == 18

    meta = {"source": "CAOP (Direção-Geral do Território) via github.com/nmota/caop_GeoJSON",
            "crs": "EPSG:4326 (WGS84 longitude, latitude)",
            "processing": "src/build_portugal_boundaries.py: RDP simplification, 5-decimal rounding"}
    for name, feats in (("portugal_municipalities_caop.geojson", features),
                        ("portugal_mainland_districts_caop.geojson", districts)):
        payload = {"type": "FeatureCollection", "metadata": meta, "features": feats}
        (out_dir / name).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                                    encoding="utf-8")
        print(f"Wrote {out_dir / name} ({(out_dir / name).stat().st_size / 1e6:.2f} MB, {len(feats)} features)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=None,
                        help="folder that already holds the two source GeoJSON files")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    build(args.source_dir, args.out_dir)
