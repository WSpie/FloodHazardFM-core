"""Fluvial v2 label: river floods with the same GPU 2D solver as the pluvial rain-on-grid
label (utils/rog.py), so both halves come from one model.
Flows: NWM v3.0 retrospective return-period flows per reach, GEV by L-moments with a cap at c x the 43-yr maximum
(utils/nwm_amax gev -> rp_flows_gev.parquet; the LP3 fit blew up on ephemeral reaches).
Network: channel cells = upstream area >= 2 km2 on the D8 accumulation of the filled DEM (ext_data/pluv_work/acc_ones);
each channel cell takes the flows of the NHDPlus catchment it lies in (CFIM catchmask rasterised to the TX grid,
ext_data/nwm_rp/TX_NWMCAT_30m.tif); downstream neighbour = the 8-neighbour with the largest accumulation (above its own).
NHDPlus catchments of main stems also contain the lower ends of tributaries, so a cell gets its reach's flow scaled
by drainage area: Q_T x (acc / acc of the reach's outlet in the window)^0.75 (main-stem cells ~1, tributaries small).
Target discharge Q*(cell) = scaled Q_T - scaled Q2 of its reach (the 2-yr flow is taken to stay inside the river channel, which a
lidar DEM of the water surface does not resolve), made non-decreasing downstream along D8.
Inflow per cell = Q*(cell) - sum of Q* of its upstream channel neighbours inside the tile window: rivers entering the
window get their full flow at the entry cell, every reach adds its own increment, and at confluences the source is
negative (design peaks of tributaries do not coincide, so their sum exceeds the downstream Q_T; the excess is taken
out there, at most the water present), so the steady discharge of every channel cell is its own Q*.
Run: no rain, inflow ramped over 1 h then constant, 40 h, max depth; 60 m (ROG_RES=60), same tiles as rog.
Outputs: TX_features/rasters/TX_FLU2D60_RP{10,100,500}_30m.tif; label table src/tx_pubhaz5.npz (Pluvial = ROG60,
Fluvial = FLU2D60).
Stages (from the project root): python -m utils.flu2d cat HUC6 | catmosaic | smoke LON LAT | run K N | mosaic | npz
"""
import glob
import os
import sys
import time
import numpy as np
os.environ.setdefault("ROG_RES", "60")

NAS = "/path/to/storage"
RAST = f"{NAS}/TX_features/rasters"
H3D = f"{NAS}/TX_features/H3L10"
HAND_DIR = "ext_baselines/hand_cfim"
CAT = "ext_data/nwm_rp/TX_NWMCAT_30m.tif"
CAT_TILES = "ext_data/nwm_rp/cat_tiles"
ACC = "ext_data/pluv_work/acc_ones.tif"
OUT = "ext_data/flu2d"
RPS = tuple(int(x) for x in os.environ.get("ROG_RPS", "10,100,500").split(","))   # env ROG_RPS
TILES_F = "ext_data/flu2d/tiles" + ("" if RPS == (10, 100, 500) else f"_rp{'_'.join(map(str, RPS))}")
A_MIN = 2e6 / 900.0          # cells
HOURS = 40.0
NAME = "FLU2D60"


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cat_tile(huc):
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.windows import from_bounds, Window
    os.makedirs(CAT_TILES, exist_ok=True)
    out = f"{CAT_TILES}/{huc}.tif"
    if os.path.exists(out):
        return
    with rasterio.open(f"{RAST}/TX_Elevation_30m.tif") as g:
        ref = g.profile
    with rasterio.open(f"{HAND_DIR}/{huc}/{huc}catchmask.tif") as s:
        c = s.read(1).astype("int32")
        tb = transform_bounds(s.crs, ref["crs"], *s.bounds, densify_pts=21)
        w = from_bounds(*tb, transform=ref["transform"]).round_offsets().round_lengths()
        w = w.intersection(Window(0, 0, ref["width"], ref["height"]))
        dtr = rasterio.windows.transform(w, ref["transform"])
        dst = np.zeros((int(w.height), int(w.width)), "int32")
        reproject(c, dst, src_transform=s.transform, src_crs=s.crs, src_nodata=0, dst_transform=dtr,
                  dst_crs=ref["crs"], dst_nodata=0, resampling=Resampling.mode, num_threads=4)
    p = dict(ref, width=int(w.width), height=int(w.height), transform=dtr, dtype="int32", nodata=0)
    with rasterio.open(out + ".part", "w", **p) as o:
        o.write(dst, 1)
    os.replace(out + ".part", out)
    log(f"CAT_END {huc}: {(dst > 0).mean():.3f} of the window in a catchment")


def catmosaic():
    import rasterio
    from rasterio.windows import from_bounds
    assert not os.path.exists(CAT)
    with rasterio.open(f"{RAST}/TX_Elevation_30m.tif") as g:
        ref = g.profile
    A = np.zeros((ref["height"], ref["width"]), "int32")
    for f in sorted(glob.glob(f"{CAT_TILES}/*.tif")):
        with rasterio.open(f) as s:
            a = s.read(1)
            w = from_bounds(*s.bounds, transform=ref["transform"]).round_offsets().round_lengths()
        r0, c0 = int(w.row_off), int(w.col_off)
        sub = A[r0:r0 + a.shape[0], c0:c0 + a.shape[1]]
        a = a[:sub.shape[0], :sub.shape[1]]
        m = (sub == 0) & (a > 0)
        sub[m] = a[m]
    p = dict(ref, dtype="int32", nodata=0, BIGTIFF="YES")
    with rasterio.open(CAT, "w", **p) as d:
        d.write(A, 1)
    log(f"saved {CAT}: {(A > 0).mean():.3f} of the grid in a catchment; CATMOSAIC_END")


def _numba_mono():
    from numba import njit

    @njit(cache=True)
    def mono(order, down, q):
        # q: (B, n) per channel cell, order: indices sorted by accumulation ascending (upstream first)
        for ii in range(order.size):
            c = order[ii]
            d = down[c]
            if d >= 0:
                for b in range(q.shape[0]):
                    if q[b, d] < q[b, c]:
                        q[b, d] = q[b, c]
        return q
    return mono


def sources(i, j, d):
    """(len(RPS), H, W) inflow in m3/s on the model grid for tile (i, j)."""
    import pandas as pd
    import rasterio
    from rasterio.windows import Window
    import utils.rog as R
    w = Window(j * R.CORE - R.HALO, i * R.CORE - R.HALO, R.TS, R.TS)
    with rasterio.open(ACC) as s:
        acc = s.read(1, window=w, boundless=True, fill_value=s.nodata).astype("float64")
        acc[(acc == s.nodata) | ~np.isfinite(acc)] = 0
    with rasterio.open(CAT) as s:
        cat = s.read(1, window=w, boundless=True, fill_value=0).astype("int64")
    rp = pd.read_parquet("ext_data/nwm_rp/rp_flows_gev.parquet")
    fid = rp.feature_id.to_numpy().astype("int64")
    o = np.argsort(fid)
    fid = fid[o]
    Qt = np.stack([rp[f"q{T}"].to_numpy()[o] - rp["q2"].to_numpy()[o] for T in RPS]).astype("float64")
    Qt = np.clip(np.nan_to_num(Qt), 0, None)
    ch = (acc >= A_MIN) & (cat > 0)
    idx = np.flatnonzero(ch)
    n = idx.size
    if n == 0:
        return np.zeros((len(RPS),) + d["z"].shape, "float32"), dict(n=0)
    cid = cat.ravel()[idx]
    p = np.clip(np.searchsorted(fid, cid), 0, len(fid) - 1)
    hit = fid[p] == cid
    a_c = acc.ravel()[idx]
    uc, inv = np.unique(cid, return_inverse=True)
    a_out = np.zeros(uc.size)
    np.maximum.at(a_out, inv, a_c)                          # outlet accumulation of each reach inside the window
    scale = (a_c / a_out[inv]) ** 0.75
    q = np.where(hit[None, :], Qt[:, p], 0.0) * scale[None, :]
    # D8 downstream neighbour: the neighbour with the largest accumulation above the cell's own
    H, W = acc.shape
    r, c = np.divmod(idx, W)
    best = np.full(n, -1, "int64")
    besta = acc.ravel()[idx].copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rr, cc = r + dr, c + dc
            ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            nb = np.where(ok, rr * W + cc, 0)
            a = np.where(ok, acc.ravel()[nb], -1)
            better = a > besta
            best[better] = nb[better]
            besta[better] = a[better]
    pos = np.full(H * W, -1, "int64")
    pos[idx] = np.arange(n)
    down = np.where(best >= 0, pos[np.clip(best, 0, None)], -1)       # -1: no downstream channel cell in the window
    order = np.argsort(acc.ravel()[idx], kind="stable")
    q = _numba_mono()(order, down, q.copy())
    upsum = np.zeros_like(q)
    has = down >= 0
    for b in range(q.shape[0]):
        np.add.at(upsum[b], down[has], q[b, has])
    inc = q - upsum
    src30 = np.zeros((len(RPS), H * W), "float32")
    src30[:, idx] = inc
    src30 = src30.reshape(len(RPS), H, W)
    F = R.FC
    src = src30.reshape(len(RPS), H // F, F, W // F, F).sum(axis=(2, 4))
    info = dict(n=n, matched=float(hit.mean()), inflow_total=src.sum(axis=(1, 2)).round(0).tolist(),
                inflow_pos=np.clip(src, 0, None).sum(axis=(1, 2)).round(0).tolist(),
                qmax=q.max(axis=1).round(0).tolist())
    return src, info


def one(i, j, fmt):
    import utils.rog as R
    t0 = time.time()
    d = R.inputs(i, j)
    if d is None:
        return None
    src, si = sources(i, j, d)
    log(f"tile {i:02d}_{j:02d}: {si.get('n', 0):,} channel cells (30 m), catchment match {si.get('matched', 0):.3f}, "
        f"net inflow {si.get('inflow_total')} m3/s (positive part {si.get('inflow_pos')}), largest river Q*-Q2 {si.get('qmax')} m3/s "
        f"({time.time() - t0:.0f}s prep)")
    hm, info = R.simulate(d, hours=HOURS, rain=False, src=src)
    R.write_tile(hm, d, fmt)
    R.summary(hm, d, f"tile {i:02d}_{j:02d}")
    return info


def smoke(lon, lat):
    import utils.rog as R
    from pyproj import Transformer
    prof = R.ref()
    x, y = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True).transform(lon, lat)
    col, row = ~prof["transform"] * (x, y)
    i, j = int(row // R.CORE), int(col // R.CORE)
    os.makedirs(OUT, exist_ok=True)
    info = one(i, j, f"{OUT}/smoke_{i}_{j}_RP{{rp}}.tif")
    log(f"steps {info['steps']}, wall {info['wall']:.0f}s; added {info['added_m3'].round(-3).tolist()} m3, stored "
        f"{info['stored_m3'].round(-3).tolist()}, absorbed {info['absorbed_m3'].round(-3).tolist()}, "
        f"mass balance error {info['balance'].round(5).tolist()}")
    log("SMOKE_END")


def run(K, N):
    import utils.rog as R
    tiles = TILES_F
    os.makedirs(tiles, exist_ok=True)
    tl = R.tile_list()
    mine = [t for q, t in enumerate(tl) if q % N == K]
    log(f"{len(tl)} land tiles, this worker {len(mine)}")
    for i, j in mine:
        fmt = f"{tiles}/{i:02d}_{j:02d}_RP{{rp}}.tif"
        if all(os.path.exists(fmt.format(rp=rp)) for rp in RPS):
            continue
        t0 = time.time()
        info = one(i, j, fmt)
        if info is None:
            continue
        log(f"TILE_END {i:02d}_{j:02d}: {info['steps']} steps, sim {info['wall']:.0f}s, total {time.time() - t0:.0f}s, "
            f"mass balance error {info['balance'].round(5).tolist()}")
    log(f"FLU2D_RUN_END {K}/{N}")


def mosaic():
    import rasterio
    import utils.rog as R
    R.TILES, R.NAME = TILES_F, NAME          # rog.mosaic reads these module globals at call time
    R.mosaic()
    for rp in R.MOS_RPS:
        with rasterio.open(f"{RAST}/TX_{NAME}_RP{rp}_30m.tif", "r+") as d:
            d.update_tags(source="FloodFM fluvial v2 (utils/flu2d.py): local-inertial 2D model at 60 m driven by NWM "
                                 "v3.0 retrospective return-period flows (LP3, Q_T - Q2) injected on the D8 channel "
                                 "network, 40 h steady inflow; max depth", unit="m", note=f"RP{rp}")


def npz():
    import utils.rog as R
    R.NAME, R.NPZ = "ROG60", "src/tx_pubhaz5.npz"
    import pandas as pd
    import h3
    out = R.NPZ
    assert not os.path.exists(out), f"{out} exists"
    keys = np.load("src/tx_hex11_3dep.npz", allow_pickle=True)["keys"]
    ksort = np.argsort(keys)
    ks = keys[ksort]
    names = [("Pluvial", f"ROG60_RP{r}", r) for r in RPS] + [("Fluvial", f"{NAME}_RP{r}", r) for r in RPS]
    D = np.zeros((len(keys), 6), "float32")
    V = np.zeros((len(keys), 6), bool)
    for j, (t, nm, r) in enumerate(names):
        df = pd.read_parquet(f"{H3D}/TX_{nm}_H3_L10.parquet", columns=["h3_l10", f"{nm}_mean"])
        df = df[df.h3_l10 != "0"]
        ids = np.array([h3.str_to_int(x) for x in df.h3_l10], "uint64")
        p = np.clip(np.searchsorted(ks, ids), 0, len(ks) - 1)
        val = df[f"{nm}_mean"].to_numpy()
        hit = (ks[p] == ids) & np.isfinite(val) & (val > -9000)
        node = ksort[p[hit]]
        D[node, j] = val[hit]
        V[node, j] = True
        log(f"{nm}: {hit.sum():,} hexes, share > 5 cm {(D[V[:, j], j] > 0.05).mean():.3f}")
    maps = np.array([f"{t}_1in{r}" for t, nm, r in names])
    np.savez(out, keys=keys, D=D, cnt=V.sum(1).astype("int32"), valid=V, maps=maps)
    log(f"saved {out}, maps {maps.tolist()}; NPZ5_END")


if __name__ == "__main__":
    os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
    sys.path.insert(0, ".")
    st = sys.argv[1]
    if st == "cat":
        cat_tile(sys.argv[2])
    elif st == "catmosaic":
        catmosaic()
    elif st == "smoke":
        smoke(float(sys.argv[2]), float(sys.argv[3]))
    elif st == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    elif st == "mosaic":
        mosaic()
    elif st == "npz":
        npz()
