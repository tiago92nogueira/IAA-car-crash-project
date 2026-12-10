# Administrative boundaries of Portugal (public data)

Used only to draw the maps in Section 8 of
`notebooks/03_Clustering_Accident_Profiles_Multivariate.ipynb`. No accident data is stored here.

| File | Content |
|---|---|
| `portugal_municipalities_caop.geojson` | 308 municipalities (mainland, Madeira, Azores); properties `dico`, `municipality`, `district_code`, `district`, `region`, `island` |
| `portugal_mainland_districts_caop.geojson` | 18 mainland districts; properties `district_code`, `district` |

* **Source:** Carta Administrativa Oficial de Portugal (CAOP), Direção-Geral do Território (DGT), as exported to GeoJSON by the public repository <https://github.com/nmota/caop_GeoJSON> (files `Portugal_Municipalities.geojson` and `ContinenteDistritos.geojson`).
* **Coordinate system:** WGS84 longitude/latitude (EPSG:4326). The district source in PT-TM06 (EPSG:3763) was reprojected with pyproj.
* **Processing:** Ramer–Douglas–Peucker simplification (0.0007° on the mainland, 0.0003° on the islands), coordinates rounded to 5 decimals. One name abbreviated in the source was expanded: "Calheta de S. Jorge" → "Calheta de São Jorge".
* **Rebuild:** `.venv/bin/python src/build_portugal_boundaries.py`. This downloads the sources; pass `--source-dir` to use local copies instead.
* **Edition:** the source repository does not state the CAOP edition. The 308 municipalities match the post-2013 administrative map used in the accident data. All county labels in the data join, except the placeholder "Inexistentes" (8 accidents). The 309 real labels map to 307 municipalities: "Lagoa" and "Sobral de Monte Agraço" each appear under two spellings, and Corvo has no recorded accidents.
