"""Line 4 (claims): AlphaEarth rows on a spatial sample.

Statewide AlphaEarth is too large to fetch, so we sample whole AlphaEarth blocks (1024 x 1024 px of 10 m, about
10 km x 10 km) at random among the blocks that hold labelled cells, and keep every labelled cell whose centre lies
inside a chosen block and at least PAD m from its edge (so the cell gets all its pixels from one block).
Simple random sampling of blocks gives every labelled cell the same inclusion probability.
Each cell is taken from the file of its own UTM zone only, so zone overlaps are not double counted.
Then all four rows (raw, raw+AE, raw+F2V, raw+F2V+AE) are refitted on the same sample cells with the same
L5-tile folds as utils/line4_claims.py, so the rows are comparable with each other.

Usage (from the project root):  python -m utils.line4_ae [fetch|head|all] [n_blocks]
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
from utils.ae_fetch import BASE, BLK, GDAL_ENV, ROOT

YEAR = 2023
PAD = 150.0
LABEL_PQ = "src/line4_label_h3.parquet"
FEAT_NPZ = "src/line4_cells.npz"
AE_NPZ = f"src/line4_ae{YEAR}.npz"
OUT_DIR = "img/line4"
SEEDS = ["abl_A3_s0", "abl_A3_s1", "abl_A3_s2"]     # main encoder, three pretraining seeds
_S = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _init(ids_sorted, zone_sorted):
    import h3.api.basic_int as h3
    _S.update(h3=h3, ids=ids_sorted, zone=zone_sorted, tf={})


def _block(job):
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer
    key, crs, zone, col0, row0 = job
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
    q = q.reshape(nb, -1).T
    xs = c + a * (col0 + np.arange(w) + 0.5)
    ys = f + e * (row0 + np.arange(h) + 0.5)
    X, Y = np.meshgrid(xs, ys)
    if crs not in _S["tf"]:
        _S["tf"][crs] = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = _S["tf"][crs].transform(X.ravel(), Y.ravel())
    cid = np.fromiter((h3.latlng_to_cell(la, lo, 10) for la, lo in zip(lat, lon)), "uint64", count=len(lat))
    p = np.clip(np.searchsorted(ids, cid), 0, len(ids) - 1)
    hit = (ids[p] == cid) & (_S["zone"][p] == zone)
    ok = hit & (q[:, 0] != -128)
    if not ok.any():
        return ("OK", job, None, None, None, None)
    v = q[ok].astype("float64")
    v = ((v / 127.5) ** 2) * np.sign(v)
    u, inv = np.unique(p[ok], return_inverse=True)
    cnt = np.bincount(inv, minlength=len(u))
    s = np.zeros((len(u), 64))
    s2 = np.zeros((len(u), 64))
    for j in range(64):
        s[:, j] = np.bincount(inv, weights=v[:, j], minlength=len(u))
        s2[:, j] = np.bincount(inv, weights=v[:, j] ** 2, minlength=len(u))
    return ("OK", job, u, cnt, s, s2)


def stage_fetch(n_blocks=600, workers=12):
    import h3.api.basic_int as h3
    import pyarrow.parquet as pq
    from pyproj import Transformer
    assert not os.path.exists(AE_NPZ), f"{AE_NPZ} exists, refusing to overwrite"
    ids = pd.read_parquet(LABEL_PQ).h3.to_numpy().astype("uint64")
    ll = np.array([h3.cell_to_latlng(int(i)) for i in ids])
    lat, lon = ll[:, 0], ll[:, 1]
    zone_of_cell = (np.floor((lon + 180) / 6) + 1).astype(int)
    cols = ["crs", "path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north",
            "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]
    d = pq.ParquetFile(f"{ROOT}/aef_index.parquet").read(columns=cols).to_pandas()
    d = d[(d.year == YEAR) & (d.wgs84_east > lon.min()) & (d.wgs84_west < lon.max())
          & (d.wgs84_north > lat.min()) & (d.wgs84_south < lat.max())]
    d = d.assign(zn=d.utm_zone.astype(str).str.extract(r"(\d+)")[0].astype(int))
    cand = {}                                   # (key, crs, zone, bc, br) -> interior cell indices
    for zn, dz in d.groupby("zn"):
        mz = np.where(zone_of_cell == zn)[0]
        if len(mz) == 0:
            continue
        crs = dz.crs.iloc[0]
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon[mz], lat[mz])
        for r in dz.itertuples():
            m = (x >= r.utm_west) & (x < r.utm_east) & (y >= r.utm_south) & (y < r.utm_north)
            if not m.any():
                continue
            fx = (x[m] - r.utm_west) / 10 / BLK
            fy = (y[m] - r.utm_south) / 10 / BLK            # bottom-up rows
            bc, br = np.floor(fx).astype(int), np.floor(fy).astype(int)
            edge = PAD / 10 / BLK
            inner = (fx - bc > edge) & (bc + 1 - fx > edge) & (fy - br > edge) & (br + 1 - fy > edge)
            key = r.path.split("annual/")[-1]
            for i, b1, b2 in zip(mz[m][inner], bc[inner], br[inner]):
                cand.setdefault((key, crs, int(zn), int(b1), int(b2)), []).append(i)
    blocks = list(cand)
    rng = np.random.default_rng(0)
    pick = [blocks[i] for i in rng.choice(len(blocks), size=min(n_blocks, len(blocks)), replace=False)]
    sel = np.unique(np.concatenate([cand[b] for b in pick]))
    log(f"fetch: {len(blocks):,} AlphaEarth blocks hold labelled cells; sampled {len(pick)}; "
        f"{len(sel):,} sample cells (about {len(pick) * 64} MB to read)")
    sid = ids[sel]
    order = np.argsort(sid)
    ids_sorted, zone_sorted = sid[order], zone_of_cell[sel][order]
    jobs = [(k, c, z, b1 * BLK, b2 * BLK) for (k, c, z, b1, b2) in pick]
    n = len(sid)
    cnt, s, s2 = np.zeros(n), np.zeros((n, 64)), np.zeros((n, 64))
    bad, t0 = [], time.time()
    with Pool(workers, initializer=_init, initargs=(ids_sorted, zone_sorted)) as pool:
        for k, r in enumerate(pool.imap_unordered(_block, jobs), 1):
            if r[0] == "ERR":
                bad.append(r[1]); log(f"block {r[1]} failed: {r[2]}"); continue
            _, _, u, c_, a_, a2 = r
            if u is not None:
                cnt[u] += c_; s[u] += a_; s2[u] += a2
            if k % 25 == 0 or k == len(jobs):
                log(f"  blocks {k}/{len(jobs)}  cells with pixels {(cnt > 0).sum():,}  {time.time() - t0:.0f}s")
    found_s = cnt > 0
    mean_s = np.divide(s, cnt[:, None], out=np.full_like(s, np.nan), where=found_s[:, None])
    var_s = np.divide(s2, cnt[:, None], out=np.full_like(s2, np.nan), where=found_s[:, None]) - mean_s ** 2
    std_s = np.sqrt(np.clip(var_s, 0, None))
    log(f"fetch: failed blocks {len(bad)}; cells with pixels {found_s.sum():,}/{n:,}; "
        f"pixels per cell median {np.median(cnt[found_s]):.0f}")
    np.savez(AE_NPZ, h3=ids_sorted, vec=np.column_stack([mean_s, std_s]).astype("float32"),
             count=cnt.astype("int32"), found=found_s, n_failed_blocks=len(bad), year=YEAR)
    log(f"fetch: saved {AE_NPZ}")


def stage_head(folds=5):
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    out_csv = f"{OUT_DIR}/line4_ae_metrics.csv"
    assert not os.path.exists(out_csv), f"{out_csv} exists, refusing to overwrite"
    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(FEAT_NPZ, allow_pickle=True)
    ae = np.load(AE_NPZ, allow_pickle=True)
    ids = d["h3"]
    p = np.clip(np.searchsorted(ae["h3"], ids), 0, len(ae["h3"]) - 1)
    inn = (ae["h3"][p] == ids) & d["found"]
    inn[inn] = ae["found"][p[inn]]
    idx = np.where(inn)[0]
    A = ae["vec"][p[idx]]
    y, tile, unseen = d["y"][idx], d["tile"][idx], d["label_unseen"][idx]
    base = np.column_stack([d["raw"][idx], d["micro"][idx]])
    rows = {"raw": base, "raw+AE": np.column_stack([base, A])}
    for tag in SEEDS:
        V = d[f"vec_{tag}"][idx]
        rows[f"raw+F2V {tag}"] = np.column_stack([base, V])
        rows[f"raw+F2V+AE {tag}"] = np.column_stack([base, V, A])
    # same tile -> fold map as utils/line4_claims.py (built over all labelled cells)
    rng = np.random.default_rng(0)
    ut = np.unique(d["tile"][d["found"]])
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    log(f"head: {len(y):,} sample cells, positive rate {y.mean():.4f}, tiles {len(np.unique(tile))}, "
        f"label-unseen {unseen.sum():,} cells ({y[unseen].sum():,} positive)")
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cuda",
                  max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
    res, oof_all = [], {"h3": ids[idx], "y": y, "fold": fold, "label_unseen": unseen}
    for name, X in rows.items():
        oof = np.zeros(len(y), "float32")
        for k in range(folds):
            tr, te = fold != k, fold == k
            if te.sum() == 0 or y[te].sum() == 0:
                continue
            m = xgb.train(params, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=400)
            oof[te] = m.predict(xgb.DMatrix(X[te]))
            res.append(dict(row=name, fold=k, subset="fold", n=int(te.sum()), pos=int(y[te].sum()),
                            roc_auc=roc_auc_score(y[te], oof[te]), pr_auc=average_precision_score(y[te], oof[te])))
        for sub, m_ in (("all", np.ones(len(y), bool)), ("label_unseen", unseen)):
            if y[m_].sum() > 0 and (1 - y[m_]).sum() > 0:
                res.append(dict(row=name, fold=-1, subset=sub, n=int(m_.sum()), pos=int(y[m_].sum()),
                                roc_auc=roc_auc_score(y[m_], oof[m_]), pr_auc=average_precision_score(y[m_], oof[m_])))
        oof_all[f"pred {name}"] = oof
        r = [x for x in res if x["row"] == name and x["subset"] == "all"][0]
        log(f"head: {name:20s} ROC-AUC {r['roc_auc']:.3f}  PR-AUC {r['pr_auc']:.3f}")
    pd.DataFrame(res).to_csv(out_csv, index=False)
    pd.DataFrame(oof_all).to_parquet(f"{OUT_DIR}/line4_ae_oof.parquet", index=False)
    log(f"head: saved {out_csv}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    if stage in ("fetch", "all"):
        stage_fetch(nb)
    if stage in ("head", "all"):
        while "feat: saved" not in open("logs/line4.out").read():
            log("waiting for src/line4_cells.npz from utils.line4_claims")
            time.sleep(120)
        stage_head()
    log("LINE4_AE_FINISHED")
