"""Preprocessing helpers for the FloodFM study area: pick cells, merge features, fill gaps."""
import requests

import numpy as np
import pandas as pd
import h3
import pyarrow.parquet as pq
from tqdm import tqdm


def scenario_of(name):
    # map a file_name to a storm / design scenario label
    n = name.lower()
    for key, label in [
        ("harvey", "Harvey 2017"), ("ike", "Ike 2008"),
        ("imelda", "Imelda 2019"), ("beta", "Beta 2020"),
        ("taxday", "TaxDay 2016"), ("halloween", "Halloween 2015"),
        ("atlas14", "Design (Atlas14)"), ("100yr", "Design (100yr)"),
        ("01pct", "Design (1%)"),
    ]:
        if key in n:
            return label
    return "Other / validation"


def _ring_ll(coords):
    # geojson ring is (lng, lat); h3 wants (lat, lng)
    return [(y, x) for x, y in coords]


def polygon_cells(geom, res=10):
    # fill a geojson polygon / multipolygon with H3 cells, returned as ints
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    cells = set()
    for pg in polys:
        shape = h3.LatLngPoly(_ring_ll(pg[0]), *[_ring_ll(r) for r in pg[1:]])
        cells |= {h3.str_to_int(c) for c in h3.polygon_to_cells(shape, res)}
    return cells


def huc8_cells(code, res=10):
    # fill an official HUC8 boundary (USGS WBD) with H3 cells, returned as ints
    url = ("https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/4/query"
           f"?where=huc8='{code}'&outFields=huc8,name&f=geojson&outSR=4326")
    geom = requests.get(url, timeout=60).json()["features"][0]["geometry"]
    return polygon_cells(geom, res)


def county_geom(state="48", county="201"):
    # Census TIGER county boundary as a geojson geometry (rings are lng, lat); default Harris County TX
    url = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/13/query"
           f"?where=STATE='{state}' AND COUNTY='{county}'&f=geojson&outSR=4326")
    return requests.get(url, timeout=60).json()["features"][0]["geometry"]


def event_overlap(df, cells, events):
    # cells (within `cells`) that have data for every event; df needs a "scenario" column
    sets = [set(df[df["h3_l10_id"].isin(cells) & (df["scenario"] == e)]["h3_l10_id"]) for e in events]
    return set.intersection(*sets)


def largest_component(cells):
    # keep the biggest H3-connected block, dropping detached clusters
    cells = set(cells)
    seen, best = set(), set()
    for start in cells:
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c); comp.add(c)
            for nb in h3.grid_disk(h3.int_to_str(c), 1):
                ni = h3.str_to_int(nb)
                if ni in cells and ni not in seen:
                    stack.append(ni)
        if len(comp) > len(best):
            best = comp
    return best


def merge_features(sa, paths, features, id_col="h3_l10_id", progress=True):
    # join each feature's *_mean column onto sa by H3 string; re-run safe
    sa = sa.drop(columns=[c for c in sa.columns if c in features or c.endswith(("_x", "_y"))])
    sa["_h3str"] = sa[id_col].map(h3.int_to_str)  # feature files key on the H3 string
    keep = set(sa["_h3str"])
    bar = tqdm(features, disable=not progress)
    for name in bar:
        bar.set_postfix_str(name)
        path = paths[name]
        # value column is the one ending in _mean (not the pixel_count_mean)
        val = next(c for c in pq.read_schema(path).names if c.endswith("_mean") and "pixel_count" not in c)
        f = pd.read_parquet(path, columns=["h3_l10", val])
        f = f[f["h3_l10"].isin(keep)].rename(columns={val: name, "h3_l10": "_h3str"})
        sa = sa.merge(f, on="_h3str", how="left")
    return sa.drop(columns="_h3str")


def sample_raster(path, lat, lng, scale=1.0):
    # sample a raster at (lat, lng) points; nodata -> NaN
    import rasterio
    with rasterio.open(path) as src:
        vals = np.array([v[0] for v in src.sample(zip(lng, lat))], dtype="float64")
        vals[vals == src.nodata] = np.nan
    return vals * scale


def build_atlas14(sa, raw_dir, durations=("06h", "12h", "24h"),
                  rps=(1, 2, 5, 10, 25, 50, 100, 200, 500, 1000), progress=True):
    # per-cell NOAA Atlas 14 design rainfall (inches, PDS mean) sampled at hex centroids;
    # grids from download_atlas14.sh, values stored as inches*1000 on a ~800 m grid;
    # coastal cells off the grid edge are filled from H3 neighbors iteratively
    from pathlib import Path
    out = pd.DataFrame({"h3_l10_id": sa["h3_l10_id"].to_numpy()})
    lat, lng = sa["lat"].to_numpy(), sa["lng"].to_numpy()
    bar = tqdm([(d, rp) for d in durations for rp in rps], disable=not progress)
    for d, rp in bar:
        col = f"atlas14_{int(d[:2])}hr_{rp}yr"
        bar.set_postfix_str(col)
        out[col] = sample_raster(Path(raw_dir) / f"tx{rp}yr{d}a.asc", lat, lng, scale=1e-3)
        vals = dict(zip(out["h3_l10_id"], out[col]))
        miss = [c for c, v in vals.items() if pd.isna(v)]
        while miss:
            still = []
            for c in miss:
                nb = [vals[n] for n in (h3.str_to_int(x) for x in h3.grid_disk(h3.int_to_str(c), 1))
                      if n in vals and pd.notna(vals[n])]
                if nb:
                    vals[c] = float(np.mean(nb))
                else:
                    still.append(c)
            if len(still) == len(miss):  # isolated cluster with no valued neighbor anywhere
                break
            miss = still
        out[col] = out["h3_l10_id"].map(vals)
    return out


# the five study areas and which historical storms each one has depth for
AREAS = {1: "Austin-Oyster", 2: "Taylor Bayou", 3: "Whites Bayou-Turtle Creek",
         4: "Old River-Trinity River", 5: "Clear Creek-Frontal Galveston Bay",
         6: "Big Creek"}
AREA_STORMS = {1: ["Harvey 2017", "Ike 2008", "Imelda 2019", "Beta 2020"],
               2: ["Harvey 2017", "Ike 2008", "Imelda 2019"],
               3: ["Harvey 2017", "Imelda 2019", "Halloween 2015"],
               4: ["Harvey 2017", "Imelda 2019"],
               5: ["Harvey 2017", "Ike 2008", "Imelda 2019", "Beta 2020", "TaxDay 2016"],
               6: ["Harvey 2017", "TaxDay 2016", "MemorialDay 2015", "Jan 2019", "May 2019"]}

# storm -> (column prefix, hourly file dir, product type); windows match download_mrms.sh
STORM_RAIN = {
    "TaxDay 2016": ("taxday", "qpe"), "Harvey 2017": ("harvey", "qpe"), "Ike 2008": ("ike", "rate"),
    "Imelda 2019": ("imelda", "qpe"), "Beta 2020": ("beta", "qpe"),
    "Rita 2005": ("rita", "rate"), "May 2021": ("may2021", "msqpe"), "May 2024": ("may2024", "msqpe"),
    "MemorialDay 2015": ("memorial2015", "qpe"), "Jan 2019": ("jan2019", "qpe"), "May 2019": ("may2019", "qpe"),
    "Halloween 2015": ("halloween2015", "qpe"),
}
# dated validation events: event -> (study_area, depth file_name in combined_results)
VALID_EVENTS = {
    "Rita 2005": (2, "HUC1204020101_200509_Rita_MaxDEP"),
    "May 2021": (2, "HUC1204020101_202105_MaxDEP"),
    "May 2024": (4, "Trinity_May2024DEP (Max).Terrain_10ft.Terrain_10ft"),
}


def build_storm_rain(sa, raw_dir, storms=STORM_RAIN, wet_mmhr=1.0, progress=True):
    # per-cell rainfall summaries per storm from MRMS grids sampled at hex centroids:
    # total (inch), peak 1-h intensity (inch/h), duration (hours with >= wet_mmhr mm)
    # qpe files are 1-h accumulations (mm); "rate" storms (Ike reanalysis) average twelve 5-min
    # PrecipRate fields (mm/h) into one hourly accumulation; negative grid values = missing -> 0
    import re
    from pathlib import Path
    import rasterio

    out = pd.DataFrame({"h3_l10_id": sa["h3_l10_id"].to_numpy()})
    lat, lng = sa["lat"].to_numpy(), sa["lng"].to_numpy()
    rows = cols = None

    for storm, (name, prod) in storms.items():
        d = Path(raw_dir) / name
        files = sorted(d.glob("*.grib2"))
        if not files:
            print(f"{storm}: no files in {d}, skipped")
            continue
        if rows is None:  # grid is identical across all MRMS files, index once
            with rasterio.open(files[0]) as src:
                inv = ~src.transform
            cf, rf = inv * (lng, lat)
            rows, cols = rf.astype(int), cf.astype(int)

        # group files by hour: qpe = 1 file/hour, rate = up to 12 files/hour
        hours = {}
        for f in files:
            ts = re.search(r"(\d{8}-\d{2})", f.name).group(1)
            hours.setdefault(ts, []).append(f)

        total = np.zeros(len(out))
        peak = np.zeros(len(out))
        dur = np.zeros(len(out))
        bar = tqdm(sorted(hours.items()), desc=storm, disable=not progress)
        for _, fs in bar:
            vals = []
            for f in fs:
                with rasterio.open(f) as src:
                    vals.append(np.clip(src.read(1)[rows, cols], 0, None))
            hourly = np.mean(vals, axis=0)  # qpe: identity; rate: mean of mm/h over the hour = mm
            total += hourly
            peak = np.maximum(peak, hourly)
            dur += hourly >= wet_mmhr
        out[f"{name}_total_in"] = total / 25.4
        out[f"{name}_peak_inhr"] = peak / 25.4
        out[f"{name}_dur_hr"] = dur
    return out


def build_rain_series(sa, raw_dir, storms=STORM_RAIN, progress=True):
    # per-cell HOURLY rainfall series (mm) per storm, sampled at hex centroids; returns {storm: (N, H) float16}
    # same file conventions as build_storm_rain; "rate" storms average the 5-min fields into each hour
    import re
    from pathlib import Path
    import rasterio

    lat, lng = sa["lat"].to_numpy(), sa["lng"].to_numpy()
    rows = cols = None
    out = {}
    for storm, (name, prod) in storms.items():
        files = sorted((Path(raw_dir) / name).glob("*.grib2"))
        if not files:
            continue
        if rows is None:
            with rasterio.open(files[0]) as src:
                inv = ~src.transform
            cf, rf = inv * (lng, lat)
            rows, cols = rf.astype(int), cf.astype(int)
        hours = {}
        for f in files:
            ts = re.search(r"(\d{8}-\d{2})", f.name).group(1)
            hours.setdefault(ts, []).append(f)
        series = np.zeros((len(sa), len(hours)), dtype="float16")
        bar = tqdm(sorted(hours.items()), desc=storm, disable=not progress)
        for j, (_, fs) in enumerate(bar):
            vals = []
            for f in fs:
                with rasterio.open(f) as src:
                    vals.append(np.clip(src.read(1)[rows, cols], 0, None))
            series[:, j] = np.mean(vals, axis=0)
        out[name] = series
    return out


# storm windows used for MRMS download and gauge peaks (UTC dates, end inclusive)
STORM_WINDOWS = {
    "TaxDay 2016": ("20160416", "20160419"), "Harvey 2017": ("20170825", "20170831"),
    "Ike 2008": ("20080911", "20080914"), "Imelda 2019": ("20190917", "20190920"),
    "Beta 2020": ("20200920", "20200924"),
    "Rita 2005": ("20050923", "20050926"), "May 2021": ("20210516", "20210520"),
    "May 2024": ("20240428", "20240505"),
    "MemorialDay 2015": ("20150523", "20150527"), "Jan 2019": ("20190101", "20190105"),
    "May 2019": ("20190506", "20190510"), "Halloween 2015": ("20151029", "20151102"),
}
# per-area gauges: NOAA CO-OPS tide stations (surge, primary first + fallbacks in the same estuary
# for older/short-gap events) and USGS site (river flow, only where a major river drives flooding)
AREA_GAUGES = {
    1: {"coops": ["8771450", "8771013"]},                    # Austin-Oyster -> Galveston Pier 21
    2: {"coops": ["8770570", "8770475"]},                    # Taylor Bayou -> Sabine Pass North / Port Arthur
    3: {"coops": ["8770570", "8770475"]},                    # Whites Bayou -> Sabine Pass North / Port Arthur
    4: {"coops": ["8770613", "8771450"], "usgs": "08066500"},  # Old River -> Morgans Point + Trinity @ Romayor
    5: {"coops": ["8771013", "8771450"]},                    # Clear Creek -> Eagle Point
    6: {"coops": ["8771450", "8771013"]},                    # Big Creek -> Galveston Pier 21 (unused by rain-only)
}


def coops_peak(stations, begin, end):
    # peak hourly water level (ft, MSL) from NOAA CO-OPS; tries each station in order, first with data wins
    for station in (stations if isinstance(stations, list) else [stations]):
        url = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height"
               f"&application=floodfm&station={station}&begin_date={begin}&end_date={end}"
               "&datum=MSL&units=english&time_zone=gmt&format=json")
        d = requests.get(url, timeout=60).json()
        vals = [float(r["v"]) for r in d.get("data", []) if r.get("v")]
        if vals:
            return max(vals)
    return np.nan


def usgs_peak(site, begin, end):
    # peak instantaneous discharge (cfs) from USGS NWIS; NaN when no data
    url = ("https://waterservices.usgs.gov/nwis/iv/"
           f"?sites={site}&parameterCd=00060&startDT={begin[:4]}-{begin[4:6]}-{begin[6:]}T00:00Z"
           f"&endDT={end[:4]}-{end[4:6]}-{end[6:]}T23:59Z&format=json")
    d = requests.get(url, timeout=60, allow_redirects=True).json()
    ts = d["value"]["timeSeries"]
    vals = [float(v["value"]) for v in ts[0]["values"][0]["value"]] if ts else []
    vals = [v for v in vals if v >= 0]  # -999999 = missing
    return max(vals) if vals else np.nan


def build_storm_peaks(windows=STORM_WINDOWS, gauges=AREA_GAUGES):
    # per (area, storm): peak coastal water level and peak river discharge -> long table
    rows = []
    for i, gg in gauges.items():
        for storm, (b, e) in windows.items():
            rows.append({"study_area": i, "storm": storm,
                         "surge_peak_ft": coops_peak(gg["coops"], b, e),
                         "flow_peak_cfs": usgs_peak(gg["usgs"], b, e) if "usgs" in gg else 0.0})
    return pd.DataFrame(rows)


def fill_neighbor_mean(sa, col, id_col="h3_l10_id"):
    # fill NaN in `col` from H3 neighbors; a cell with no valued neighbor gets 0
    miss = sa[col].isna()
    if not miss.any():
        return sa
    vals = dict(zip(sa[id_col], sa[col]))
    fill = {}
    for c in sa.loc[miss, id_col]:
        nb = [vals[n] for n in (h3.str_to_int(x) for x in h3.grid_disk(h3.int_to_str(c), 1))
              if n in vals and pd.notna(vals[n])]
        fill[c] = float(np.mean(nb)) if nb else 0.0
    sa[col] = sa[col].fillna(sa[id_col].map(fill))
    return sa
