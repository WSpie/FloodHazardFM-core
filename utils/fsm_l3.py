"""Fill-Spill-Merge (Barnes, Callaghan, Wickert 2021, Earth Surf. Dynam. 9:105) on line 3.
Authors' C++ code (ext_baselines/fsm/build/fsm.exe, unmodified main.cpp). Per RBFS package: unfilled 3DEP 30 m DEM
(TX_Elevation_30m, EPSG:3083) over the package cells' bounding box + BUF m, ocean level 0 m, water input = NOAA Atlas 14
24 h depth for that return period (bilinear onto the DEM grid, m). No infiltration ("gross" run, as in the paper).
Domain edges are open (NoData frame = ocean), so water that reaches the box edge leaves it.
FSM water depth -> H3 L10 cell mean (dry = 0, same rule as the RBFS labels) -> ft; scored like utils/base_l3.py.
Outputs: img/baselines/l3_fsm_metrics.csv, img/baselines/l3_fsm_pred.parquet; work files ext_baselines/fsm/work/"""
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from utils.line3_rp import ATLAS, CELLS_NPZ, TABLE_PQ, _r2

DEM = "/path/to/TX_features/rasters/TX_Elevation_30m.tif"
EXE = "ext_baselines/fsm/build/fsm.exe"
WORK = "ext_baselines/fsm/work"
BUF = 10_000.0
OUT = "img/baselines/l3_fsm_metrics.csv"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def package(args):
    pkg, ids, lat, lng, rps = args
    import h3.api.basic_int as h3
    import rasterio
    from pyproj import Transformer
    from rasterio.warp import Resampling, reproject
    from rasterio.windows import from_bounds
    t0 = time.time()
    wd = f"{WORK}/{pkg}"
    os.makedirs(wd, exist_ok=True)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3083", always_xy=True).transform(lng, lat)
    with rasterio.open(DEM) as ds:
        win = from_bounds(x.min() - BUF, y.min() - BUF, x.max() + BUF, y.max() + BUF, ds.transform)
        win = win.round_offsets().round_lengths()
        z = ds.read(1, window=win, boundless=True, fill_value=-9999).astype("float32")
        tf = ds.window_transform(win)
        prof = ds.profile.copy()
    # open domain boundary: a one-pixel NoData frame, which main.cpp turns into ocean (outlets on all four edges);
    # without it inland domains have no ocean cell and FSM refuses to run
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = -9999
    prof.update(width=z.shape[1], height=z.shape[0], transform=tf, dtype="float32", nodata=-9999, compress="deflate",
                tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    with rasterio.open(f"{wd}/dem.tif", "w", **prof) as o:
        o.write(z, 1)
    # pixel -> cell map, only pixels inside the cells' bounding box (+200 m)
    r0, r1 = int((tf.f - (y.max() + 200)) / -tf.e), int((tf.f - (y.min() - 200)) / -tf.e) + 1
    c0, c1 = int((x.min() - 200 - tf.c) / tf.a), int((x.max() + 200 - tf.c) / tf.a) + 1
    rr, cc = np.mgrid[max(r0, 0):min(r1, z.shape[0]), max(c0, 0):min(c1, z.shape[1])]
    px, py = tf.c + (cc.ravel() + 0.5) * tf.a, tf.f + (rr.ravel() + 0.5) * tf.e
    plng, plat = Transformer.from_crs("EPSG:3083", "EPSG:4326", always_xy=True).transform(px, py)
    cid = np.fromiter((h3.latlng_to_cell(a, b, 10) for a, b in zip(plat, plng)), "uint64", count=len(plat))
    order = np.argsort(ids)
    p = np.clip(np.searchsorted(ids[order], cid), 0, len(ids) - 1)
    hit = ids[order][p] == cid
    cell_of_px = order[p[hit]]
    flat = (rr.ravel() * z.shape[1] + cc.ravel())[hit]
    npx = np.bincount(cell_of_px, minlength=len(ids))
    out = {}
    for rp in rps:
        with rasterio.open(f"{ATLAS}/tx{rp}yr24ha.asc") as a:
            src = a.read(1).astype("float32")
            src = np.where(src < 0, np.nan, src / 1000.0 * 0.0254)
            w = np.full(z.shape, np.nan, "float32")
            reproject(src, w, src_transform=a.transform, src_crs=a.crs or "EPSG:4326", dst_transform=tf,
                      dst_crs="EPSG:3083", resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
        w = np.where(np.isfinite(w), w, np.nanmean(w)).astype("float32")
        with rasterio.open(f"{wd}/water{rp}.tif", "w", **prof) as o:
            o.write(w, 1)
        env = dict(os.environ, OMP_NUM_THREADS="3")
        r = subprocess.run([EXE, f"{wd}/dem.tif", f"{wd}/fsm{rp}", "0", "--swf", f"{wd}/water{rp}.tif"],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            return pkg, None, f"fsm failed rp {rp}: {r.stderr[-300:]} {r.stdout[-300:]}"
        with rasterio.open(f"{wd}/fsm{rp}-wtd.tif") as o:
            d = o.read(1).astype("float64")
        d = np.where(np.isfinite(d) & (d > 0) & (z > -9000), d, 0.0)
        s = np.bincount(cell_of_px, weights=d.ravel()[flat], minlength=len(ids))
        out[rp] = np.where(npx > 0, s / np.maximum(npx, 1), np.nan) * 3.28084
        f = f"{wd}/fsm{rp}-hydrologic-surface-height.tif"
        if os.path.exists(f):
            os.remove(f)
    return pkg, out, (f"{len(ids):,} cells, DEM {z.shape}, cells with pixels {np.mean(npx > 0):.4f}, "
                      f"{time.time() - t0:.0f}s")


def main():
    assert not os.path.exists(OUT)
    rows = pd.read_parquet(TABLE_PQ)
    c = np.load(CELLS_NPZ, allow_pickle=True)
    cells = c["h3"].astype("uint64")
    ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
    ok = c["found"][ci] & rows.atlas_24h.notna().to_numpy()      # same row filter as utils/base_l3.py
    rows, ci = rows[ok].reset_index(drop=True), ci[ok]
    jobs = []
    for pkg, g in rows.groupby("package"):
        u = np.unique(ci[g.index])
        jobs.append((pkg, cells[u], c["lat"][u], c["lng"][u], sorted(g.rp.unique())))
    jobs.sort(key=lambda j: -len(j[1]))
    pred = np.full(len(rows), np.nan)
    with Pool(len(jobs)) as pool:
        for pkg, out, msg in pool.imap_unordered(package, jobs):
            log(f"{pkg}: {msg}")
            if out is None:
                continue
            jb = [j for j in jobs if j[0] == pkg][0]
            pos = pd.Series(np.arange(len(jb[1])), index=jb[1])
            g = rows[rows.package == pkg]
            k = pos.reindex(cells[ci[g.index]]).to_numpy().astype(int)
            for rp, v in out.items():
                m = (g.rp == rp).to_numpy()
                pred[g.index[m]] = v[k[m]]
    yft, unseen = rows.depth_ft.to_numpy(), c["label_unseen"][ci]
    pkg, rp = rows.package.to_numpy(), rows.rp.to_numpy()
    res = []
    for held in sorted(np.unique(pkg)):
        te = (pkg == held) & np.isfinite(pred)
        p, t = pred[te], yft[te]
        r2_rp = np.nanmean([_r2(p[rp[te] == r], t[rp[te] == r]) for r in np.unique(rp[te])])
        row = dict(arm="FSM gross", held=held, n=int(te.sum()), n_missing=int(((pkg == held) & ~np.isfinite(pred)).sum()),
                   r2_ft=round(_r2(p, t), 4), rmse_ft=round(float(np.sqrt(np.mean((p - t) ** 2))), 4),
                   r2_within_rp=round(float(r2_rp), 4))
        u = unseen[te]
        if u.sum() >= 1000:
            row.update(n_unseen=int(u.sum()), r2_ft_unseen=round(_r2(p[u], t[u]), 4))
        res.append(row)
        log(str(row))
    df = pd.DataFrame(res)
    df.to_csv(OUT, index=False)
    pd.DataFrame({"h3_l10_id": rows.h3_l10_id, "rp": rp, "package": pkg, "depth_ft": yft, "label_unseen": unseen,
                  "pred FSM gross": pred.astype("float32")}).to_parquet("img/baselines/l3_fsm_pred.parquet", index=False)
    log("median: " + df[["r2_ft", "r2_ft_unseen", "r2_within_rp"]].median().round(3).to_string().replace("\n", ", "))
    log("FSM_L3_END")


if __name__ == "__main__":
    main()
