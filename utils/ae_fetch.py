"""AlphaEarth Foundations annual embeddings for the six study areas, pooled to the H3 L10 study cells.

Source: the public Source Cooperative mirror of GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL (tge-labs/aef, CC-BY 4.0,
"The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.").
Files are 8192 x 8192 COGs per UTM zone, 64 int8 channels (A00..A63), 10 m, nodata -128,
de-quantised as ((v / 127.5) ** 2) * sign(v). The COGs are stored bottom-up (origin bottom-left, positive
y resolution); pixel coordinates are taken from each file's own transform, so the orientation is handled.
Only the 1024 x 1024 internal blocks that contain study cells are read (HTTP range requests).
Year 2023 by default: no major flood in the label set that year, and it matches the NLCD 2023 layers.
Each 10 m pixel goes to the H3 L10 cell of its centre; per cell: mean (64) and standard deviation (64).
Output: src/c_ae<year>_cells.npz, same cell order as src/c11_3dep_cells.npz.
Usage (from the project root):  python -m utils.ae_fetch [year] [--smoke]
"""
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = "/path/to/AlphaEarth"
BASE = "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/tge-labs/aef/v1/annual"
BLK = 1024
PAD = 150.0
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff",
                GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="3", VSI_CACHE="TRUE")
_S = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init(ids_sorted):
    import h3.api.basic_int as h3
    _S.update(h3=h3, ids=ids_sorted, tf={})


def _block(job):
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer
    key, crs, col0, row0 = job
    h3, ids = _S["h3"], _S["ids"]
    err = None
    for k in range(5):
        try:
            with rasterio.Env(**GDAL_ENV):
                with rasterio.open(f"/vsicurl/{BASE}/{key}") as ds:
                    a, e, c, f = ds.transform.a, ds.transform.e, ds.transform.c, ds.transform.f
                    q = ds.read(window=Window(col0, row0, BLK, BLK))
            break
        except Exception as ex:
            err = repr(ex)[:200]
            time.sleep(5 * (k + 1))
    else:
        return ("ERR", job, err)
    nb, h, w = q.shape
    q = q.reshape(nb, -1).T                                   # pixels x 64
    xs = c + a * (col0 + np.arange(w) + 0.5)
    ys = f + e * (row0 + np.arange(h) + 0.5)
    X, Y = np.meshgrid(xs, ys)
    if crs not in _S["tf"]:
        _S["tf"][crs] = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = _S["tf"][crs].transform(X.ravel(), Y.ravel())
    cid = np.fromiter((h3.latlng_to_cell(la, lo, 10) for la, lo in zip(lat, lon)), "uint64", count=len(lat))
    p = np.clip(np.searchsorted(ids, cid), 0, len(ids) - 1)
    hit = ids[p] == cid
    ok = hit & (q[:, 0] != -128)
    n_masked = int((hit & (q[:, 0] == -128)).sum())
    if not ok.any():
        return ("OK", job, None, None, None, None, n_masked)
    v = q[ok].astype("float64")
    v = ((v / 127.5) ** 2) * np.sign(v)
    u, inv = np.unique(p[ok], return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u))
    s = np.zeros((len(u), 64))
    s2 = np.zeros((len(u), 64))
    for j in range(64):
        s[:, j] = np.bincount(inv, weights=v[:, j], minlength=len(u))
        s2[:, j] = np.bincount(inv, weights=v[:, j] ** 2, minlength=len(u))
    return ("OK", job, u, cnt, s, s2, n_masked)


def main():
    year = int(next((a for a in sys.argv[1:] if a.isdigit()), 2023))
    smoke = "--smoke" in sys.argv
    out = f"src/c_ae{year}_cells.npz"
    if not smoke:
        assert not os.path.exists(out), f"{out} exists, refusing to overwrite"
    import h3.api.basic_int as h3
    import pyarrow.parquet as pq
    from pyproj import Transformer
    sa = pd.read_parquet("src/study_area_cells.parquet", columns=["h3_l10_id", "study_area"])
    ids = sa.h3_l10_id.to_numpy().astype("uint64")
    order = np.argsort(ids)
    ids_sorted = ids[order]
    ll = np.array([h3.cell_to_latlng(int(i)) for i in ids])
    lat, lon = ll[:, 0], ll[:, 1]
    cols = ["crs", "path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north",
            "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]
    d = pq.ParquetFile(f"{ROOT}/aef_index.parquet").read(columns=cols).to_pandas()
    d = d[(d.year == year) & (d.wgs84_east > lon.min()) & (d.wgs84_west < lon.max())
          & (d.wgs84_north > lat.min()) & (d.wgs84_south < lat.max())]
    zones = sorted(d.utm_zone.unique())
    assert len(zones) == 1, f"study areas span several UTM zones {zones}; pixels would be double counted"
    crs = d.crs.iloc[0]
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    jobs = []
    for r in d.itertuples():
        key = r.path.split("annual/")[-1]
        blocks = set()
        for dx in (-PAD, 0, PAD):          # a block is needed if any study cell (with padding) falls in it
            for dy in (-PAD, 0, PAD):
                m = (x + dx >= r.utm_west) & (x + dx < r.utm_east) & (y + dy >= r.utm_south) & (y + dy < r.utm_north)
                bc = np.floor((x[m] + dx - r.utm_west) / 10 / BLK).astype(int)
                br = np.floor((y[m] + dy - r.utm_south) / 10 / BLK).astype(int)   # bottom-up rows
                blocks |= set(zip(bc.tolist(), br.tolist()))
        jobs += [(key, crs, bc * BLK, br * BLK) for bc, br in sorted(blocks)]
        log(f"  {key}: {len(blocks)} blocks")
    log(f"year {year}: {len(ids):,} study cells, {len(d)} files in zone {zones[0]}, {len(jobs)} blocks of {BLK}x{BLK} px")
    if smoke:
        jobs = jobs[len(jobs) // 2: len(jobs) // 2 + 2]
    n = len(ids)
    cnt = np.zeros(n)
    s = np.zeros((n, 64))
    s2 = np.zeros((n, 64))
    bad, masked, done, t0 = [], 0, 0, time.time()
    with Pool(2 if smoke else 16, initializer=_init, initargs=(ids_sorted,)) as pool:
        for r in pool.imap_unordered(_block, jobs):
            done += 1
            if r[0] == "ERR":
                bad.append(r[1])
                log(f"block {r[1]} failed: {r[2]}")
                continue
            _, _, u, c, a, a2, nm = r
            masked += nm
            if u is not None:
                cnt[u] += c
                s[u] += a
                s2[u] += a2
            if done % 10 == 0 or done == len(jobs):
                log(f"blocks {done}/{len(jobs)}  cells with pixels {(cnt > 0).sum():,}  {time.time() - t0:.0f}s")
    found_s = cnt > 0
    assert found_s.any(), f"no study cell received any pixel; failed blocks: {bad[:3]}"
    mean_s = np.divide(s, cnt[:, None], out=np.full_like(s, np.nan), where=found_s[:, None])
    var_s = np.divide(s2, cnt[:, None], out=np.full_like(s2, np.nan), where=found_s[:, None]) - mean_s ** 2
    std_s = np.sqrt(np.clip(var_s, 0, None))
    inv = np.empty(n, dtype=int)
    inv[order] = np.arange(n)
    mean, std, count, found = mean_s[inv], std_s[inv], cnt[inv], found_s[inv]
    log(f"failed blocks {len(bad)}; masked pixels inside study cells {masked:,}; cells found {found.sum():,}/{n:,} "
        f"({100 * found.mean():.2f}%); pixels per cell median {np.median(count[found]):.0f}, "
        f"p1 {np.percentile(count[found], 1):.0f}, p99 {np.percentile(count[found], 99):.0f}; "
        f"mean-vector norm median {np.median(np.linalg.norm(mean[found], axis=1)):.3f}")
    area = sa.study_area.to_numpy()
    for a_ in sorted(set(area.tolist())):
        m = area == a_
        log(f"  area {a_}: coverage {found[m].mean():.4f}, pixels per cell {np.median(count[m & found]):.0f}")
    # registration check: a correctly placed embedding must predict the land surface we already know
    try:
        from sklearn.linear_model import Ridge
        c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
        ch = [str(c) for c in c11["channels"]]
        rng = np.random.default_rng(0)
        te = rng.random(n) < 0.2
        for name in ("imp", "lc_developed", "lc_wetland", "lc_crops", "elevation", "hand"):
            t = c11["raw"][:, ch.index(name)].astype("float64")
            if name in ("imp", "elevation", "hand"):
                t = np.sign(t) * np.log1p(np.abs(t))
            ok = found & np.isfinite(t)
            mdl = Ridge(alpha=1.0).fit(mean[ok & ~te], t[ok & ~te])
            r2 = 1 - ((mdl.predict(mean[ok & te]) - t[ok & te]) ** 2).sum() / ((t[ok & te] - t[ok & te].mean()) ** 2).sum()
            log(f"  registration check, ridge from mean embedding -> {name:13s} R2 = {r2:.3f}")
    except Exception as ex:
        log(f"registration check skipped: {ex!r}")
    if smoke:
        log("SMOKE OK")
        return
    assert not bad, "some blocks failed, not saving"
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
    assert (c11["h3_l10_id"] == ids).all(), "cell order differs from the Flood2Vec cache"
    np.savez(out, h3_l10_id=ids, study_area=area, mean=mean.astype("float32"), std=std.astype("float32"),
             vec=np.column_stack([mean, std]).astype("float32"), count=count.astype("int32"), found=found, year=year)
    log(f"saved {out}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
