"""Download raw NYC Open Data tables for the Empire Bin model.

Usage (from repo root):
  python pipeline/fetch.py explore311 [year]   # complaint types + descriptors for one year (default 2025)
  python pipeline/fetch.py pluto               # ~860k tax lots
  python pipeline/fetch.py rodent              # DOHMH rodent inspections (all years)
  python pipeline/fetch.py 311                 # sanitation/rodent 311 requests since 2020, one file per month
  python pipeline/fetch.py all

Output: data/raw/<name>/*.parquet (all columns saved as text; types are fixed in the cleaning step).
Re-running skips files already downloaded, so an interrupted run can resume.
Set SOCRATA_APP_TOKEN (free, data.cityofnewyork.us -> Developer Settings) to avoid throttling.
"""
#Download raw NYC open data tables for the Empire Bin model. Usage (from repo root): python pipeline/fetch.py explore311 [year]  
# complaint types + descriptors for one year (default 2025) python pipeline/fetch.py pluto               
# ~860k tax lots python pipeline/fetch.py rodent              
# DOHMH rodent inspections (all years) python pipeline/fetch.py 311                 
# sanitation/rodent 311 requests since 2020, one file per month python pipeline/fetch.py all Output: data/raw/<name>/*.parquet (all columns saved as text; types are fixed in the cleaning step). Re-running skips files already downloaded, so an interrupted run can resume. Set SOCRATA_APP_TOKEN (free, data.cityofnewyork.us -> Developer Settings) to avoid throttling.
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.cityofnewyork.us"
OUT = Path("data/raw")
PAGE = 50_000

COMPLAINT_PATTERNS = [
    "RODENT", "DIRTY", "SANITATION", "MISSED COLLECTION",
    "DUMPING", "LITTER", "DISPOSAL", "DUMPSTER",
]
COMPLAINT_FILTER = "(" + " OR ".join(f"upper(complaint_type) like '%{p}%'" for p in COMPLAINT_PATTERNS) + ")"

# Fill in from the explore311 output (exact complaint_type names). Empty = use COMPLAINT_PATTERNS.
TYPES_311 = []

DATASETS = {
    "pluto": {
        "id": "64uk-42ks",
        "columns": [
            "landuse", "bldgclass", "unitsres", "unitstotal", "bldgarea", "builtfar", "numfloors", "yearbuilt",
            "borough", "block", "lot", "bbl", "borocode", "address", "zipcode", "latitude", "longitude",
            "cd", "bct2020", "version",
        ],
    },
    "311": {
        "id": "erm2-nwe9",
        "columns": [
            "unique_key", "created_date", "closed_date", "agency", "complaint_type", "descriptor", "descriptor_2",
            "location_type", "address_type", "status", "resolution_description",
            "borough", "bbl", "incident_address", "incident_zip", "community_board", "latitude", "longitude",
        ],
    },
    "rodent": {
        "id": "p937-wjvj",
        "columns": [
            "job_id", "job_ticket_or_work_order_id", "inspection_type", "inspection_date", "result",
            "approved_date", "observations",
            "boro_code", "block", "lot", "bbl", "bin", "house_number", "street_name", "zip_code", "borough",
            "latitude", "longitude",
        ],
    },
}

session = requests.Session()
if os.environ.get("SOCRATA_APP_TOKEN"):
    session.headers["X-App-Token"] = os.environ["SOCRATA_APP_TOKEN"]


def get(url, params=None):
    """GET with retries for throttling, timeouts and server errors."""
    for attempt in range(6):
        wait = 2 ** attempt * 5
        try:
            r = session.get(url, params=params, timeout=180)
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as e:
            print(f"  {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            print(f"  HTTP {r.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Gave up after 6 attempts: {url}")


def columns_for(name):
    """Requested columns that actually exist in the dataset; prints any that don't."""
    cfg = DATASETS[name]
    meta = get(f"{BASE}/api/views/{cfg['id']}.json")
    have = {c["fieldName"] for c in meta["columns"]}
    missing = [c for c in cfg["columns"] if c not in have]
    if missing:
        print(f"[{name}] not in dataset, skipped: {missing}")
    return [c for c in cfg["columns"] if c in have]


def fetch(name):
    """Download a whole dataset in pages (used for PLUTO and rodent inspections)."""
    url = f"{BASE}/resource/{DATASETS[name]['id']}.json" 
    cols = columns_for(name)
    total = int(get(url, {"$select": "count(*) AS n"})[0]["n"])
    print(f"[{name}] {total:,} rows, {len(cols)} columns")

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    for i, offset in enumerate(range(0, total, PAGE)):
        part = folder / f"part-{i:05d}.parquet"
        if part.exists():
            continue
        rows = get(url, {"$select": ",".join(cols), "$order": ":id", "$limit": PAGE, "$offset": offset})
        pd.DataFrame(rows, columns=cols).astype("string").to_parquet(part, index=False)
        print(f"  {min(offset + PAGE, total):,} / {total:,}")
    print(f"[{name}] done -> {folder}")


def fetch311(since="2020-01-01"):
    """Download 311 one month per file, so each request is small and runs can resume."""
    url = f"{BASE}/resource/{DATASETS['311']['id']}.json"
    cols = columns_for("311")
    if TYPES_311:
        type_filter = "complaint_type in (" + ",".join(f"'{t}'" for t in TYPES_311) + ")"
    else:
        type_filter = COMPLAINT_FILTER

    folder = OUT / "311"
    folder.mkdir(parents=True, exist_ok=True)
    for month in pd.date_range(since, pd.Timestamp.now(), freq="MS"):
        part = folder / f"{month:%Y-%m}.parquet"
        if part.exists():
            continue
        nxt = month + pd.offsets.MonthBegin(1)
        where = (f"created_date >= '{month:%Y-%m-%d}T00:00:00' AND created_date < '{nxt:%Y-%m-%d}T00:00:00' "
                 f"AND {type_filter}")
        frames, offset = [], 0
        while True:
            rows = get(url, {"$select": ",".join(cols), "$where": where,
                             "$order": ":id", "$limit": PAGE, "$offset": offset})
            frames.append(pd.DataFrame(rows, columns=cols).astype("string"))
            if len(rows) < PAGE:
                break
            offset += PAGE
        df = pd.concat(frames, ignore_index=True)
        df.to_parquet(part, index=False)
        print(f"  [311] {month:%Y-%m}: {len(df):,} rows")
    print(f"[311] done -> {folder}")


def explore311(year="2025"):
    """Complaint types for one year, then descriptors for the types the filter keeps."""
    url = f"{BASE}/resource/{DATASETS['311']['id']}.json"
    where = f"created_date between '{year}-01-01T00:00:00' and '{year}-12-31T23:59:59'"
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"Counting complaint types in {year} (about a minute)...")
    types = pd.DataFrame(get(url, {
        "$select": "complaint_type, count(*) AS n", "$where": where,
        "$group": "complaint_type", "$order": "n DESC", "$limit": 5000,
    }))
    types["n"] = types["n"].astype(int)
    types["matches_filter"] = types["complaint_type"].fillna("").str.upper().str.contains("|".join(COMPLAINT_PATTERNS))
    types.to_csv(OUT / f"311_complaint_types_{year}.csv", index=False)
    print(types[types.matches_filter].to_string(index=False))

    print("\nCounting descriptors for those types...")
    desc = pd.DataFrame(get(url, {
        "$select": "complaint_type, descriptor, count(*) AS n", "$where": f"{where} AND {COMPLAINT_FILTER}",
        "$group": "complaint_type, descriptor", "$order": "n DESC", "$limit": 5000,
    }))
    desc.to_csv(OUT / f"311_descriptors_{year}.csv", index=False)
    print(f"\nSaved {OUT}/311_complaint_types_{year}.csv and {OUT}/311_descriptors_{year}.csv")

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "explore311":
        explore311(sys.argv[2] if len(sys.argv) > 2 else "2025")
    elif arg == "311":
        fetch311()
    elif arg in ("pluto", "rodent"):
        fetch(arg)
    elif arg == "all":
        fetch("pluto")
        fetch("rodent")
        fetch311()
    else:
        sys.exit(__doc__)