"""Write a FAKE map data file in the agreed format (docs/frontend-data.md).

Lets the frontend be built before the real tract summary exists. Standard library only.

  python data-pipeline/make_mock_areas.py                               # square grid over NYC
  python data-pipeline/make_mock_areas.py --boundaries tracts.geojson   # real tract shapes, fake numbers
"""
import argparse
import json
import math
import random
from datetime import date
from pathlib import Path

OUT = Path("frontend/public/data/areas.geojson")

# Fake hotspots (lat, lon, strength) so the pattern looks like a city, not static.
HOTSPOTS = [(40.818, -73.950, 1.0), (40.840, -73.900, 0.9), (40.690, -73.940, 0.8),
            (40.660, -73.910, 0.7), (40.745, -73.880, 0.5), (40.640, -74.080, 0.3)]


def blob(lat, lon, spread):
    return sum(s * math.exp(-((lat - a) ** 2 + (lon - b) ** 2) / spread) for a, b, s in HOTSPOTS)


def borough_for(lat, lon):
    """Very rough guess, good enough for fake labels."""
    if lon < -74.03:
        return "Staten Island"
    if lat > 40.80 and lon > -73.93:
        return "Bronx"
    if lon < -73.96 and lat > 40.70:
        return "Manhattan"
    if lat < 40.74 and lon < -73.86:
        return "Brooklyn"
    return "Queens"


def fake_properties(area_id, name, lat, lon, rng):
    hot = blob(lat, lon, 0.0016)
    need = min(1.0, max(0.0, 0.15 + 0.75 * hot + rng.gauss(0, 0.08)))
    pressure = min(1.0, max(0.0, 0.3 + 0.5 * blob(lat, lon, 0.004) + rng.gauss(0, 0.12)))
    feasibility = min(1.0, max(0.0, rng.betavariate(4, 2)))
    inspections = int(120 * need * rng.random())
    return {
        "area_id": area_id,
        "name": name,
        "borough": borough_for(lat, lon),
        "need": round(need, 3),
        "pressure": round(pressure, 3),
        "feasibility": round(feasibility, 3),
        "complaints_12m": int(30 + 400 * need * rng.random()),
        "rat_inspections_12m": inspections,
        "rat_active_rate_12m": round(min(0.9, 0.05 + 0.45 * need + rng.gauss(0, 0.05)), 3) if inspections else None,
        "res_units": int(200 + 4000 * pressure * rng.random()),
    }


def grid_features(rng):
    feats, n = [], 0
    lat0, lat1, lon0, lon1, dlat, dlon = 40.50, 40.91, -74.25, -73.70, 0.012, 0.016
    lat = lat0
    while lat < lat1:
        lon = lon0
        while lon < lon1:
            n += 1
            c_lat, c_lon = lat + dlat / 2, lon + dlon / 2
            ring = [[lon, lat], [lon + dlon, lat], [lon + dlon, lat + dlat], [lon, lat + dlat], [lon, lat]]
            props = fake_properties(f"grid-{n:04d}", f"Mock area {n}", c_lat, c_lon, rng)
            feats.append({"type": "Feature", "properties": props,
                          "geometry": {"type": "Polygon", "coordinates": [[[round(x, 5), round(y, 5)] for x, y in ring]]}})
            lon += dlon
        lat += dlat
    return feats


def centroid(geom):
    pts = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"][0][0]
    return sum(p[1] for p in pts) / len(pts), sum(p[0] for p in pts) / len(pts)


def boundary_features(path, rng):
    src = json.loads(Path(path).read_text())
    feats = []
    for i, f in enumerate(src["features"]):
        if not f.get("geometry"):
            continue
        p = f.get("properties", {})
        area_id = str(p.get("geoid") or p.get("GEOID") or p.get("boroct2020") or i)
        lat, lon = centroid(f["geometry"])
        feats.append({"type": "Feature", "geometry": f["geometry"],
                      "properties": fake_properties(area_id, f"Tract {area_id}", lat, lon, rng)})
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boundaries", help="GeoJSON of real areas (e.g. 2020 census tracts); numbers stay fake")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    feats = boundary_features(args.boundaries, rng) if args.boundaries else grid_features(rng)
    out = {"type": "FeatureCollection",
           "meta": {"mock": True, "unit": "tract" if args.boundaries else "grid",
                    "as_of_month": "2026-09", "generated": date.today().isoformat(),
                    "note": "FAKE numbers for frontend development only"},
           "features": feats}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"Wrote {len(feats):,} fake areas -> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()