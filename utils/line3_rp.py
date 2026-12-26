"""Line 3 (return-period flood depth, the "ruler" map), quick version.

Labels: RBFS design-storm max-depth grids (24 h rainfall, existing conditions, 1 to 1000 yr) from every RBFS package
downloaded under ext_labels_smoke/dmqt/ (our six areas plus the other packages), moved to H3 L10 (cell mean, dry = 0).
Future-condition, coastal-surge, joint-probability and 72 h runs are skipped.
One row per (cell, return period). Cells deeper than 10 ft in every return period are dropped (permanent water).
A cell found in two packages is kept once (first package in sorted order).
Micro inputs (same for every row): Atlas 14 depth for that return period at 6, 12 and 24 h (inches), log return period.
Macro rows: raw (13 static channels), raw+AE (AlphaEarth 2023 mean+std), raw+F2V (frozen six-target Flood2Vec,
three pretraining seeds), raw+F2V+AE.
Test: leave one package out (an area the head has never seen). Metrics on the held package: R2 and RMSE of depth (ft),
over all rows and the mean of the per-return-period R2 (spatial pattern only); also on cells in label-unseen tiles.
The hazard loss of the encoder skips every H3 L5 tile that holds a study-area cell or a task 3 cell, so the
label-unseen subset marks cells whose tile gave no hazard label in pretraining.

Usage (from the project root):  python -m utils.line3_rp design|table|ae|head|all [smoke]
"""
import glob
import os
import re
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))

DMQT = "ext_labels_smoke/dmqt"
ATLAS = "/path/to/TX_features/rasters/atlas14"
TAG = os.environ.get("LINE3_TAG", "")          # set LINE3_TAG=_test to write test copies instead of the real files
TABLE_PQ = f"src/line3{TAG}_rows.parquet"
CELLS_NPZ = f"src/line3{TAG}_cells.npz"
AE_NPZ = f"src/line3{TAG}_ae2023.npz"
OUT_DIR = f"img/line3{TAG}"
SEEDS = ["abl_A3_s0", "abl_A3_s1", "abl_A3_s2"]     # main encoder, three pretraining seeds
PCT = {"0.1": 1000, "001": 1000, "0.2": 500, "002": 500, "0.5": 200, "005": 200, "1": 100, "01": 100, "2": 50,
       "02": 50, "4": 25, "04": 25, "10": 10, "20": 5, "50": 2, "99": 1}
TARGET_M = 15.0
CELL_M2 = 15047.0


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- stage 1: design grids -> H3 per package
def design_rp(member):
    """Return period in years for a 24 h existing-condition design-rain grid, else None."""
    s = member.replace("\\", "/")
    low = s.lower()
    b = os.path.basename(low)
    if not b.endswith(".tif") or re.search(r"wse|wsel|velocity|\.ovr", b):
        return None
    if not (re.search(r"dep", b) or "depth" in low):
        return None
    if re.search(r"fut|cstl|_jp_|bivariate|surge|joint|72h|48h|12hr|06hr|6hr|histor|calib", low):
        return None
    if not re.search(r"24\s*-?h", low):
        return None
    m = re.search(r"(?<![\d.])(\d{1,4})\s*-?\s*yr", low)
    if m:
        return int(m.group(1))
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:pct|%)", low)
    if m:
        return PCT.get(m.group(1))
    return None


def to_h3(path):
    import h3
    import rasterio
    from pyproj import Transformer
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    tx_albers_ft = CRS.from_proj4("+proj=aea +lat_0=18 +lon_0=-100 +lat_1=27.5 +lat_2=35 +x_0=1500000 +y_0=6000000 "
                                  "+datum=NAD83 +units=us-ft +no_defs")
    with rasterio.open(path) as src:
        crs = src.crs or tx_albers_ft
        unit = (crs.linear_units or "").lower()
        to_m = 0.3048006096 if ("foot" in unit or "feet" in unit or "ft" in unit) else 1.0
        px_m = abs(src.res[0]) * to_m
        f = max(1, int(round(TARGET_M / px_m)))
        h, w = max(1, src.height // f), max(1, src.width // f)
        a = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True)
        tr = src.transform * src.transform.scale(src.width / w, src.height / h)
        rr, cc = np.nonzero(~np.ma.getmaskarray(a))
        v = np.asarray(a[rr, cc], dtype="float64")
        keep = np.isfinite(v) & (v > 0) & (v < 200)
        rr, cc, v = rr[keep], cc[keep], v[keep]
        x, y = rasterio.transform.xy(tr, rr, cc)
        lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(np.asarray(x), np.asarray(y))
        pix_per_cell = CELL_M2 / (px_m * f) ** 2
    hid = np.fromiter((h3.str_to_int(h3.latlng_to_cell(la, lo, 10)) for la, lo in zip(lat, lon)), dtype="int64",
                      count=len(lat))
    g = pd.DataFrame(dict(h3=hid, d=v)).groupby("h3").d.agg(["sum", "size"])
    return g["sum"] / np.maximum(g["size"], pix_per_cell), dict(unit=unit or "?", px=round(px_m, 2), cells=len(g))


def _package(d):
    out = f"{d}/h3l10_design_maxdepth.parquet"
    if os.path.exists(out):
        return f"{os.path.basename(d)}: exists, skipped"
    if not os.path.exists(f"{d}/Results.zip"):
        return f"{os.path.basename(d)}: no Results.zip"
    if os.path.exists(f"{d}/curl.log") and "CURL_END 0" not in open(f"{d}/curl.log").read():
        return f"{os.path.basename(d)}: download not finished or failed, skipped"
    try:
        z = zipfile.ZipFile(f"{d}/Results.zip")
    except zipfile.BadZipFile as ex:
        return f"{os.path.basename(d)}: BAD ZIP, skipped ({ex})"
    names = z.namelist()
    picks = {}
    for n in names:
        rp = design_rp(n)
        if rp:
            picks.setdefault(rp, n)
    huc = None
    for n in names:
        m = re.search(r"HUC\s*_?(\d{8,10})", n)
        if m:
            huc = m.group(1)
            break
    if not picks:
        return f"{os.path.basename(d)}: NO design grids recognised; tifs: " + \
            ", ".join([n for n in names if n.lower().endswith('.tif')][:15])
    ext = f"{d}/extracted_design"
    cols, msg = {}, []
    for rp, member in sorted(picks.items()):
        stem = os.path.splitext(member)[0]
        for n in names:
            if n.startswith(stem) and not os.path.exists(os.path.join(ext, n)):
                z.extract(n, ext)
        dep, info = to_h3(os.path.join(ext, member))
        cols[f"rp{rp}"] = dep
        msg.append(f"rp{rp} <- {member} {info}")
    df = pd.DataFrame(cols).fillna(0.0).astype("float32").sort_index()
    df.index.name = "h3_l10_id"
    df.attrs["huc"] = huc or ""
    df.to_parquet(out)
    return f"{os.path.basename(d)} (HUC {huc}): {len(df):,} cells\n    " + "\n    ".join(msg)


def stage_design(workers=4):
    dirs = sorted(d for d in glob.glob(f"{DMQT}/*") if os.path.isdir(d))
    log(f"design: {len(dirs)} package folders")
    with Pool(workers) as p:
        for r in p.imap_unordered(_package, dirs):
            log("design: " + r)


# ---------------------------------------------------------------- stage 2: row table + static features + F2V
def _atlas(lat, lon, rp, dur):
    import rasterio
    with rasterio.open(f"{ATLAS}/tx{rp}yr{dur}a.asc") as ds:
        a = ds.read(1)
        t = ds.transform
    c = np.floor((np.asarray(lon) - t.c) / t.a).astype(int)
    r = np.floor((np.asarray(lat) - t.f) / t.e).astype(int)
    r, c = np.clip(r, 0, a.shape[0] - 1), np.clip(c, 0, a.shape[1] - 1)
    v = a[r, c].astype("float64")
    return np.where(v < 0, np.nan, v / 1000.0)          # NOAA grids are in 1/1000 inch


def stage_table(smoke=False):
    import h3
    import torch
    from utils.pretrain import EDGES, encode
    assert smoke or not os.path.exists(TABLE_PQ), f"{TABLE_PQ} exists, refusing to overwrite"
    parts, seen = [], set()
    for f in sorted(glob.glob(f"{DMQT}/*/h3l10_design_maxdepth.parquet")):
        pkg = os.path.basename(os.path.dirname(f))
        d = pd.read_parquet(f)
        rps = [c for c in d.columns if c.startswith("rp")]
        perm = (d[rps] >= 10).all(axis=1)
        dup = d.index.isin(list(seen))
        d = d[~perm & ~dup]
        seen.update(d.index.tolist())
        long = d[rps].stack().rename("depth_ft").reset_index()
        long.columns = ["h3_l10_id", "rpcol", "depth_ft"]
        long["rp"] = long.rpcol.str[2:].astype(int)
        long["package"] = pkg
        parts.append(long.drop(columns="rpcol"))
        log(f"table: {pkg}: {len(d):,} cells kept ({perm.sum():,} permanent water, {dup.sum():,} already in an earlier "
            f"package), return periods {sorted(long.rp.unique().tolist())}")
    rows = pd.concat(parts, ignore_index=True)
    cells = np.unique(rows.h3_l10_id.to_numpy()).astype("uint64")
    log(f"table: {len(rows):,} rows, {len(cells):,} cells, {rows.package.nunique()} packages")
    # static features from the statewide tables (same 13 raw channels as lines 2 and 4)
    t11 = np.load("src/tx_hex11_3dep.npz", allow_pickle=True)
    t16 = np.load("src/tx_hex16.npz", allow_pickle=True)
    assert (t11["keys"] == t16["keys"]).all(), "hex tables out of order"
    ks = np.argsort(t11["keys"])
    p = np.clip(np.searchsorted(t11["keys"][ks], cells), 0, len(ks) - 1)
    found = t11["keys"][ks][p] == cells
    node = ks[p]
    ch16 = [str(c) for c in t16["channels"]]
    raw = np.column_stack([t11["X"][node]] + [t16["X"][node, ch16.index(c)] for c in ("d2coast", "d2stream_so4")])
    raw_names = [str(c) for c in t11["channels"]] + ["d2coast", "d2stream_so4"]
    tile = t11["tile"][node]
    del t16
    vecs, unseen = {}, None
    for tag in SEEDS[:1] if smoke else SEEDS:
        ckpt = f"src/f2v11_{tag}_h128_L4.pt"
        v, fv = encode(cells, table="src/tx_hex11_3dep.npz", edges=EDGES, ckpt=ckpt)
        vecs[f"vec_{tag}"] = v.astype("float32")
        unseen = np.isin(tile, torch.load(ckpt, weights_only=False)["held_tiles"])
        log(f"table: encoded {tag}: {fv.sum():,} cells; {unseen.sum():,} cells in label-unseen tiles")
        torch.cuda.empty_cache()
    ll = np.array([h3.cell_to_latlng(h3.int_to_str(int(c))) for c in cells])
    # Atlas 14 per row
    ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
    for dur in ("06h", "12h", "24h"):
        col = np.full(len(rows), np.nan)
        for rp in sorted(rows.rp.unique()):
            m = rows.rp.to_numpy() == rp
            if os.path.exists(f"{ATLAS}/tx{rp}yr{dur}a.asc"):
                col[m] = _atlas(ll[ci[m], 0], ll[ci[m], 1], rp, dur)
        rows[f"atlas_{dur}"] = col.astype("float32")
    log(f"table: Atlas 14 missing share 24h {rows.atlas_24h.isna().mean():.4f}")
    if smoke:
        log(f"smoke: rows {len(rows):,}, found {found.mean():.4f}; not saved")
        return
    rows.to_parquet(TABLE_PQ, index=False)
    np.savez(CELLS_NPZ, h3=cells, found=found, tile=tile, label_unseen=unseen, lat=ll[:, 0], lng=ll[:, 1],
             raw=raw.astype("float32"), raw_names=np.array(raw_names), **vecs)
    log(f"table: saved {TABLE_PQ}, {CELLS_NPZ}")


# ---------------------------------------------------------------- stage 3: AlphaEarth for every line-3 cell
def stage_ae(workers=12, smoke=False):
    import pyarrow.parquet as pq
    from pyproj import Transformer
    from utils.ae_fetch import BLK, ROOT
    from utils import line4_ae as L4
    assert smoke or not os.path.exists(AE_NPZ), f"{AE_NPZ} exists, refusing to overwrite"
    c = np.load(CELLS_NPZ, allow_pickle=True)
    ids, lat, lon = c["h3"].astype("uint64"), c["lat"], c["lng"]
    zone_of_cell = (np.floor((lon + 180) / 6) + 1).astype(int)
    cols = ["crs", "path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north",
            "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]
    d = pq.ParquetFile(f"{ROOT}/aef_index.parquet").read(columns=cols).to_pandas()
    d = d[(d.year == L4.YEAR) & (d.wgs84_east > lon.min()) & (d.wgs84_west < lon.max())
          & (d.wgs84_north > lat.min()) & (d.wgs84_south < lat.max())]
    d = d.assign(zn=d.utm_zone.astype(str).str.extract(r"(\d+)")[0].astype(int))
    jobs = set()
    for zn, dz in d.groupby("zn"):
        mz = np.where(zone_of_cell == zn)[0]
        if len(mz) == 0:
            continue
        crs = dz.crs.iloc[0]
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon[mz], lat[mz])
        for r in dz.itertuples():
            # every block that holds a cell centre, plus the neighbour block for cells within 150 m of an edge
            for dx in (-150.0, 0.0, 150.0):
                for dy in (-150.0, 0.0, 150.0):
                    xx, yy = x + dx, y + dy
                    m = (xx >= r.utm_west) & (xx < r.utm_east) & (yy >= r.utm_south) & (yy < r.utm_north)
                    if not m.any():
                        continue
                    bc = np.floor((xx[m] - r.utm_west) / 10 / BLK).astype(int)
                    br = np.floor((yy[m] - r.utm_south) / 10 / BLK).astype(int)
                    key = r.path.split("annual/")[-1]
                    for b1, b2 in set(zip(bc.tolist(), br.tolist())):
                        jobs.add((key, crs, int(zn), b1 * BLK, b2 * BLK))
    jobs = sorted(jobs)
    if smoke:
        jobs = jobs[:3]
    log(f"ae: {len(ids):,} cells, {len(jobs)} AlphaEarth blocks to read (about {len(jobs) * 64 / 1024:.1f} GB)")
    order = np.argsort(ids)
    ids_sorted, zone_sorted = ids[order], zone_of_cell[order]
    n = len(ids)
    cnt, s, s2 = np.zeros(n), np.zeros((n, 64)), np.zeros((n, 64))
    bad = []
    with Pool(workers, initializer=L4._init, initargs=(ids_sorted, zone_sorted)) as pool:
        for k, r in enumerate(pool.imap_unordered(L4._block, jobs), 1):
            if r[0] == "ERR":
                bad.append(r[1]); log(f"ae: block {r[1][0]} failed: {r[2]}"); continue
            _, _, u, c_, a_, a2 = r
            if u is not None:
                cnt[u] += c_; s[u] += a_; s2[u] += a2
            if k % 25 == 0:
                log(f"ae: {k}/{len(jobs)} blocks")
    mean = s / np.maximum(cnt, 1)[:, None]
    std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1)[:, None] - mean ** 2, 0))
    vec = np.column_stack([mean, std]).astype("float32")
    vec[cnt == 0] = np.nan
    inv = np.empty_like(order); inv[order] = np.arange(n)
    vec, cnt = vec[inv], cnt[inv]                     # back to the order of CELLS_NPZ
    log(f"ae: {len(bad)} failed blocks; cells with AlphaEarth {np.mean(cnt > 0):.4f}; median pixels per cell "
        f"{np.median(cnt[cnt > 0]) if (cnt > 0).any() else 0:.0f}")
    if smoke:
        return
    np.savez(AE_NPZ, h3=ids, vec=vec, count=cnt)
    log(f"ae: saved {AE_NPZ}")


# ---------------------------------------------------------------- stage 4: heads, leave one package out
def _r2(p, t):
    return float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)) if len(t) > 1 and t.std() > 0 else np.nan


def stage_head(smoke=False, device="cuda"):
    import h3
    import xgboost as xgb
    from utils.f2duel import XGB
    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = f"{OUT_DIR}/line3_smoke.csv" if smoke else f"{OUT_DIR}/line3_metrics.csv"
    assert smoke or not os.path.exists(out_csv), f"{out_csv} exists, refusing to overwrite"
    rows = pd.read_parquet(TABLE_PQ)
    c = np.load(CELLS_NPZ, allow_pickle=True)
    cells = c["h3"].astype("uint64")
    ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
    ok = c["found"][ci] & rows.atlas_24h.notna().to_numpy()
    rows, ci = rows[ok].reset_index(drop=True), ci[ok]
    y = np.log1p(rows.depth_ft.to_numpy().astype("float64"))
    micro = np.column_stack([rows[["atlas_06h", "atlas_12h", "atlas_24h"]].to_numpy(), np.log(rows.rp.to_numpy())])
    raw = c["raw"][ci]
    arms = {"raw": raw}
    have_ae = os.path.exists(AE_NPZ)
    if have_ae:
        ae = np.load(AE_NPZ, allow_pickle=True)
        assert (ae["h3"].astype("uint64") == cells).all(), "AlphaEarth cell order differs"
        aev = ae["vec"][ci]
        arms["raw+AE"] = np.column_stack([raw, aev])
    else:
        log("head: no AlphaEarth file, AE rows skipped")
    for tag in SEEDS:
        if f"vec_{tag}" not in c.files:
            continue
        v = c[f"vec_{tag}"][ci]
        arms[f"raw+F2V {tag}"] = np.column_stack([raw, v])
        if have_ae:
            arms[f"raw+F2V+AE {tag}"] = np.column_stack([raw, v, aev])
    if smoke:
        arms = {k: arms[k] for k in list(arms)[:2]}
    pkg = rows.package.to_numpy()
    unseen = c["label_unseen"][ci]
    # validation blocks for early stopping: a random 10% of H3 L7 parents (H3 ints of coarse cells are all odd and
    # end in fixed bits, so a modulo on the id itself would select nothing)
    parent7 = np.array([h3.cell_to_parent(h3.int_to_str(int(x)), 7) for x in cells])
    up, inv7 = np.unique(parent7, return_inverse=True)
    val_cell = (np.random.default_rng(0).random(len(up)) < 0.1)[inv7][ci]
    assert val_cell.sum() > 0, "empty validation set"
    packages = sorted(np.unique(pkg))
    if smoke:
        packages = packages[:1]
    log(f"head: {len(rows):,} rows, {len(packages)} held-out packages, arms {[(k, v.shape[1]) for k, v in arms.items()]}; "
        f"label-unseen rows {unseen.sum():,}")
    cfg = dict(XGB, device=device, n_jobs=8)
    res = []
    preds = {"h3_l10_id": rows.h3_l10_id.to_numpy(), "rp": rows.rp.to_numpy(), "package": pkg,
             "depth_ft": rows.depth_ft.to_numpy(), "label_unseen": unseen}
    for name, M in arms.items():
        X = np.column_stack([M, micro]).astype("float32")
        oof = np.full(len(y), np.nan)
        for held in packages:
            t0 = time.time()
            te = pkg == held
            tr = ~te & ~val_cell
            va = ~te & val_cell
            m = xgb.XGBRegressor(**cfg, random_state=0)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            if m.best_iteration <= 10:
                log(f"head: WARNING early stop at {m.best_iteration} trees ({name}, held {held})")
            oof[te] = m.predict(X[te])
            p, t = np.expm1(oof[te]), np.expm1(y[te])
            rp_te = rows.rp.to_numpy()[te]
            r2_rp = np.nanmean([_r2(p[rp_te == r], t[rp_te == r]) for r in np.unique(rp_te)])
            row = dict(arm=name, held=held, n=int(te.sum()), trees=int(m.best_iteration), cells=int(len(np.unique(ci[te]))), r2_ft=round(_r2(p, t), 4),
                       rmse_ft=round(float(np.sqrt(np.mean((p - t) ** 2))), 4), r2_within_rp=round(float(r2_rp), 4))
            u = unseen[te]
            if u.sum() >= 1000:
                row.update(n_unseen=int(u.sum()), r2_ft_unseen=round(_r2(p[u], t[u]), 4),
                           rmse_ft_unseen=round(float(np.sqrt(np.mean((p[u] - t[u]) ** 2))), 4))
            res.append(row)
            log(f"head: {name:16s} held {held:32s} r2={row['r2_ft']:+.3f} within-rp={row['r2_within_rp']:+.3f} "
                f"rmse={row['rmse_ft']:.2f} ({time.time() - t0:.0f}s)")
            pd.DataFrame(res).to_csv(out_csv, index=False)
        preds[f"pred {name}"] = np.expm1(oof).astype("float32")
    if not smoke:
        pd.DataFrame(preds).to_parquet(f"{OUT_DIR}/line3_pred.parquet", index=False)
        df = pd.DataFrame(res)
        log("head: mean over held packages\n" + df.groupby("arm")[["r2_ft", "r2_within_rp", "rmse_ft"]].mean()
            .round(3).to_string())
    log(f"head: saved {out_csv}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    smoke = len(sys.argv) > 2 and sys.argv[2] == "smoke"
    if stage in ("design", "all"):
        stage_design()
    if stage in ("table", "all"):
        stage_table(smoke)
    if stage in ("ae", "all"):
        stage_ae(smoke=smoke)
    if stage in ("head", "all"):
        stage_head(smoke)
    log("LINE3_STAGE_FINISHED " + stage)
