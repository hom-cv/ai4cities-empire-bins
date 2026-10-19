"""Clean the raw downloads and build the combined raw table (KAN-7).

Usage (from the data-pipeline directory, after extract.py):
  pipenv run python transform.py

Reads   data/raw/{pluto,311,rodent}/
Writes  data/clean/pluto.parquet, sr311.parquet, rodent.parquet   (one cleaned table per dataset)
        data/combined/raw_combined.parquet                        (PLUTO full-outer-joined to all events)
        data/clean/cleaning_log.csv                               (what each step changed)

Nothing is dropped except exact duplicates. Everything else is a flag column, so the
modeling team can decide what to exclude.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

RAW, CLEAN, COMBINED = Path("data/raw"), Path("data/clean"), Path("data/combined")
SNAP_METERS = 50          # max distance to snap a point to the nearest PLUTO lot
NYC_LAT, NYC_LON = (40.45, 40.95), (-74.30, -73.65)

# 311 types central to the trash/rodent question; others stay in the table with sr_core_type = False.
CORE_311_TYPES = {
    "Dirty Condition", "Missed Collection", "Illegal Dumping", "Rodent",
    "Residential Disposal Complaint", "Litter Basket Complaint", "Dumpster Complaint",
}

LOG = []


def log(dataset, step, n, note=""):
    LOG.append({"dataset": dataset, "step": step, "rows": int(n), "note": note})
    print(f"[{dataset}] {step}: {int(n):,}" + (f"  ({note})" if note else ""))


#helpers functions

def load(name):
    df = pd.read_parquet(RAW / name).astype("string[pyarrow]")
    log(name, "loaded", len(df))
    return df


def norm_bbl(s):
    """'4127580140.00000000' / ' 4127580140' -> '4127580140'; anything not a valid BBL -> NA."""
    s = s.astype("string").str.strip().str.split(".").str[0]
    ok = s.str.fullmatch(r"[1-5]\d{9}") & ~s.str.endswith("0000")
    return s.where(ok.fillna(False))


def make_bbl(boro, block, lot):
    """borough code (1) + block (5, zero-padded) + lot (4, zero-padded)."""
    b, bl, l = (x.astype("string").str.strip().str.split(".").str[0] for x in (boro, block, lot))
    return norm_bbl(b + bl.str.zfill(5) + l.str.zfill(4))


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def clean_coords(df, dataset, lat="latitude", lon="longitude"):
    df[lat], df[lon] = to_num(df[lat]), to_num(df[lon])
    bad = df[lat].notna() & ~(df[lat].between(*NYC_LAT) & df[lon].between(*NYC_LON))
    df.loc[bad, [lat, lon]] = np.nan
    log(dataset, "coordinates outside NYC set to blank", bad.sum())
    log(dataset, "rows with no coordinates", df[lat].isna().sum())


def project(lat, lon):
    """Lat/lon to approximate meters (fine at city scale)."""
    return np.column_stack([lon * 111_320 * np.cos(np.radians(40.7)), lat * 110_540])


class PlutoIndex:
    def __init__(self, pluto):
        self.bbls = set(pluto["bbl"].dropna())
        pts = pluto.dropna(subset=["pluto_latitude", "pluto_longitude"])
        self.tree = cKDTree(project(pts["pluto_latitude"].to_numpy(), pts["pluto_longitude"].to_numpy()))
        self.tree_bbl = pts["bbl"].to_numpy()


def resolve_bbl(df, dataset, pidx, constructed=None):
    """Pick the best BBL for each row and record where it came from.

    1. reported bbl, if it exists in PLUTO
    2. bbl built from borough/block/lot, if that exists in PLUTO (rodent only)
    3. nearest PLUTO lot within SNAP_METERS of the coordinates
    4. otherwise keep whatever BBL we had, flagged as not in PLUTO
    """
    df["bbl_original"] = df["bbl"]
    bbl = norm_bbl(df["bbl"])
    src = pd.Series(pd.NA, index=df.index, dtype="string").mask(bbl.notna(), "reported")
    in_p = bbl.isin(pidx.bbls).fillna(False)
    log(dataset, "bbl missing or invalid", bbl.isna().sum())
    log(dataset, "reported bbl found in PLUTO", in_p.sum())

    if constructed is not None:
        both = bbl.notna() & constructed.notna()
        log(dataset, "reported bbl differs from borough/block/lot", (both & (bbl != constructed)).sum(),
            "often condo billing lot vs unit lot")
        use_c = ~in_p & constructed.isin(pidx.bbls).fillna(False)
        bbl, src = bbl.mask(use_c, constructed), src.mask(use_c, "constructed")
        in_p |= use_c
        log(dataset, "bbl built from borough/block/lot", use_c.sum())

    need = ~in_p & df["latitude"].notna()
    if need.any():
        dist, idx = pidx.tree.query(project(df.loc[need, "latitude"].to_numpy(), df.loc[need, "longitude"].to_numpy()))
        close = dist <= SNAP_METERS
        rows = need[need].index[close]
        bbl.loc[rows] = pidx.tree_bbl[idx[close]]
        src.loc[rows] = "nearest_lot"
        in_p.loc[rows] = True
        log(dataset, f"bbl from nearest lot within {SNAP_METERS} m", len(rows))

    if constructed is not None:
        fill = bbl.isna() & constructed.notna()
        bbl, src = bbl.mask(fill, constructed), src.mask(fill, "constructed")
    log(dataset, "bbl not matched to PLUTO", (~in_p).sum())

    df["bbl"], df["bbl_source"], df["bbl_in_pluto"] = bbl, src, in_p
    return df


# per-dataset cleaning

def clean_pluto():
    p = load("pluto")
    p["bbl"] = norm_bbl(p["bbl"])
    built = make_bbl(p["borocode"], p["block"], p["lot"])
    log("pluto", "bbl differs from borocode/block/lot", (p["bbl"].notna() & built.notna() & (p["bbl"] != built)).sum())
    p["bbl"] = p["bbl"].fillna(built)
    n = len(p)
    p = p.dropna(subset=["bbl"]).drop_duplicates("bbl")
    log("pluto", "dropped rows with no bbl or duplicate bbl", n - len(p))

    for c in ["unitsres", "unitstotal", "bldgarea", "builtfar", "numfloors", "yearbuilt", "latitude", "longitude"]:
        p[c] = to_num(p[c])
    p["yearbuilt"] = p["yearbuilt"].where(p["yearbuilt"] > 0)
    p = p.rename(columns={c: f"pluto_{c}" for c in p.columns if c != "bbl"})
    log("pluto", "final rows", len(p))
    return p


def clean_311(pidx):
    s = load("311")
    n = len(s)
    s = s.drop_duplicates("unique_key")
    log("311", "dropped duplicate unique_key", n - len(s))

    s["created_date"] = pd.to_datetime(s["created_date"], errors="coerce")
    s["closed_date"] = pd.to_datetime(s["closed_date"], errors="coerce")
    clean_coords(s, "311")
    s = resolve_bbl(s, "311", pidx)

    s["core_type"] = s["complaint_type"].isin(CORE_311_TYPES).fillna(False)
    res = s["resolution_description"].fillna("").str.lower()
    s["referred_duplicate"] = res.str.contains("earlier complaint|duplicate")
    key = s[["bbl", "complaint_type", "descriptor"]].assign(day=s["created_date"].dt.floor("D"))
    s["same_day_repeat"] = key.duplicated(keep="first") & s["bbl"].notna()
    log("311", "flag core_type", s["core_type"].sum())
    log("311", "flag referred_duplicate", s["referred_duplicate"].sum(), "closed as repeat of an earlier complaint")
    log("311", "flag same_day_repeat", s["same_day_repeat"].sum(), "same lot + type + descriptor + day")

    s = s.rename(columns={c: f"sr_{c}" for c in s.columns if c != "bbl"})
    s.insert(0, "source", "311")
    s.insert(1, "event_id", "311-" + s["sr_unique_key"])
    s.insert(2, "event_date", s["sr_created_date"])
    log("311", "final rows", len(s))
    return s


def clean_rodent(pidx):
    r = load("rodent")
    n = len(r)
    r = r.drop_duplicates()
    log("rodent", "dropped exact duplicate rows", n - len(r))

    r["inspection_date"] = pd.to_datetime(r["inspection_date"], errors="coerce")
    clean_coords(r, "rodent")
    r = resolve_bbl(r, "rodent", pidx, constructed=make_bbl(r["boro_code"], r["block"], r["lot"]))

    res = r["result"].fillna("")
    r["is_observation"] = r["inspection_type"].isin(["Initial", "Compliance"]).fillna(False)
    r["rat_active"] = res.str.contains("Rat Activity")
    r["failed_other"] = res.str.contains("Other Reason")
    r["key_repeat"] = r.duplicated(["job_id", "inspection_type", "inspection_date", "bbl"], keep="first")
    log("rodent", "flag is_observation (Initial/Compliance)", r["is_observation"].sum())
    log("rodent", "flag rat_active", r["rat_active"].sum())
    log("rodent", "flag key_repeat", r["key_repeat"].sum(), "same job + type + time + lot, different other fields")

    r = r.sort_values(["inspection_date", "job_id"], kind="stable").reset_index(drop=True)
    r = r.rename(columns={c: f"rod_{c}" for c in r.columns if c != "bbl"})
    r.insert(0, "source", "rodent")
    r.insert(1, "event_id", "rod-" + pd.Series(np.arange(len(r)), dtype="string"))
    r.insert(2, "event_date", r["rod_inspection_date"])
    log("rodent", "final rows", len(r))
    return r


# combining function

def combine():
    """PLUTO full-outer-joined to all events. DuckDB does this on disk, so it fits in laptop memory."""
    COMBINED.mkdir(parents=True, exist_ok=True)
    out = COMBINED / "raw_combined.parquet"
    con = duckdb.connect()
    con.execute(f"""
        CREATE VIEW events AS
        SELECT * FROM read_parquet('{CLEAN / "sr311.parquet"}')
        UNION ALL BY NAME
        SELECT * FROM read_parquet('{CLEAN / "rodent.parquet"}')
    """)
    con.execute(f"""
        COPY (
            SELECT COALESCE(p.bbl, e.bbl) AS bbl,
                   p.bbl IS NOT NULL AS in_pluto,
                   e.* EXCLUDE (bbl),
                   p.* EXCLUDE (bbl)
            FROM read_parquet('{CLEAN / "pluto.parquet"}') p
            FULL OUTER JOIN events e ON p.bbl = e.bbl
        ) TO '{out}' (FORMAT parquet)
    """)

    con.execute(f"CREATE VIEW combined AS SELECT * FROM read_parquet('{out}')")
    q = lambda sql: con.execute(sql).fetchone()
    total = q("SELECT count(*) FROM combined")[0]
    ncols = len(con.execute("DESCRIBE combined").fetchall())
    ev, ev_unique = q("SELECT count(event_id), count(DISTINCT event_id) FROM combined")
    lots_no_events = q("SELECT count(*) FROM combined WHERE event_id IS NULL")[0]
    events_no_lot = q("SELECT count(*) FROM combined WHERE event_id IS NOT NULL AND NOT in_pluto")[0]
    log("combined", "rows", total, f"{ncols} columns")
    log("combined", "events", ev)
    log("combined", "duplicate event_id", ev - ev_unique, "should be 0")
    log("combined", "PLUTO lots with no events", lots_no_events)
    log("combined", "events with no PLUTO lot", events_no_lot)
    if ev != ev_unique:
        raise SystemExit("Validation failed: duplicate event_id in combined table")
    print(f"\nWrote {out}")


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    pluto = clean_pluto()
    pidx = PlutoIndex(pluto)
    pluto.to_parquet(CLEAN / "pluto.parquet", index=False)
    clean_311(pidx).to_parquet(CLEAN / "sr311.parquet", index=False)
    clean_rodent(pidx).to_parquet(CLEAN / "rodent.parquet", index=False)
    del pluto
    combine()
    pd.DataFrame(LOG).to_csv(CLEAN / "cleaning_log.csv", index=False)
    print(f"Log -> {CLEAN / 'cleaning_log.csv'}")


if __name__ == "__main__":
    main()
