"""Pluvial v1 label: rain-on-grid 2D simulation of the 24-h design storm over Texas on the GPU.
Solver: local-inertial shallow water (Bates et al. 2010; de Almeida et al. 2012 form without theta smoothing),
30 m TX_features grid (EPSG:3083), explicit, adaptive dt = 0.6 dx / sqrt(g h_max) (at most 10 s), outflow of a cell
limited to a quarter of its volume per face per step. Water leaving the land mask (state border, sea) or the tile edge
is absorbed (counted for the mass balance).
Inputs: TX_Elevation (3DEP), TX_MANN_2023 (Manning n; missing 0.035), NOAA Atlas 14 24-h depth for T = 10 / 100 / 500 yr,
SCS-CN rainfall excess as in utils/pubmaps (CN from TX_IMP_2023 and HSG from TX_KSAT), applied every 60 s of simulated
time with the NRCS 24-h Type II distribution, Type III within 150 km of the coast (TX_D2Coast).
Urban drainage (as in large-scale pluvial models, e.g. Wing et al. 2017): in developed cells (impervious >= 20 %) the
sewer network takes the runoff of the 5-yr 24-h storm, i.e. excess = Q(P_T(t)) - Q(P_5(t)).
Deep pits: cells more than 3 m below the filled DEM (TX_DEPR) are raised to (fill - 3 m) so a few quarries / DEM pits
do not set the time step for a whole tile.
Tiles: 4096 x 4096 core cells + 256-cell halo on every side (7.7 km), the three return periods batched on the GPU.
Output: maximum depth over 24 h (m; < 1 cm -> 0). Tiles -> TX_features/rasters/TX_ROG_RP{10,100,500}_30m.tif.
Resolution: env ROG_RES=60 runs the model on 60 m cells (2 x 2 block means
of the 30 m inputs; land = at least half of the block on land), ~8x faster; the max depth is written back on the 30 m
grid (each 60 m value on its 4 cells, 30 m land mask) as TX_ROG60_RP*; tiles in ext_data/rog/tiles60, label table
src/tx_pubhaz3.npz. Default 30 m: TX_ROG_RP*, ext_data/rog/tiles, src/tx_pubhaz4.npz.
Stages (from the project root):
  python -m utils.rog smoke LON LAT [HOURS]   one tile, timings and mass balance, ext_data/rog/smoke_*.tif
  python -m utils.rog run K N                 every land tile with index % N == K (resumable)
  python -m utils.rog mosaic | npz
"""
import glob
import os
import sys
import time
import numpy as np

NAS = "/path/to/storage"
RAST = f"{NAS}/TX_features/rasters"
H3D = f"{NAS}/TX_features/H3L10"
OUT = "ext_data/rog"
RES = int(os.environ.get("ROG_RES", "30"))
FC = RES // 30                                  # coarsening factor
NAME = "ROG" if FC == 1 else f"ROG{RES}"
TILES = f"{OUT}/tiles" if FC == 1 else f"{OUT}/tiles{RES}"
NPZ = "src/tx_pubhaz4.npz" if FC == 1 else "src/tx_pubhaz3.npz"
RPS = tuple(int(x) for x in os.environ.get("ROG_RPS", "10,100,500").split(","))   # env ROG_RPS
if RPS != (10, 100, 500):
    TILES = TILES + f"_rp{'_'.join(map(str, RPS))}"   # other return periods: own tile dir
MOS_RPS = tuple(int(x) for x in os.environ.get("ROG_MOSAIC_RPS", ",".join(map(str, RPS))).split(","))
CORE, HALO = 4096, 256
TS = CORE + 2 * HALO
G, DX = 9.81, float(RES)
DTMAX = 10.0 * FC
# NRCS 24-h cumulative rainfall fractions (hourly; Type II with the half-hour points around the peak)
T2 = np.array([[0, 0], [1, .011], [2, .022], [3, .034], [4, .048], [5, .063], [6, .080], [7, .098], [8, .120],
               [9, .147], [10, .181], [11, .235], [11.5, .283], [12, .663], [12.5, .735], [13, .772], [14, .820],
               [15, .854], [16, .880], [17, .902], [18, .921], [19, .938], [20, .952], [21, .965], [22, .977],
               [23, .989], [24, 1.0]])
T3 = np.array([[0, 0], [1, .010], [2, .020], [3, .031], [4, .043], [5, .057], [6, .072], [7, .089], [8, .115],
               [9, .148], [10, .189], [11, .250], [11.5, .298], [12, .500], [12.5, .702], [13, .751], [14, .811],
               [15, .849], [16, .874], [17, .893], [18, .910], [19, .925], [20, .938], [21, .950], [22, .962],
               [23, .981], [24, 1.0]])


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def ref():
    import rasterio
    with rasterio.open(f"{RAST}/TX_Elevation_30m.tif") as g:
        return g.profile


def tile_list():
    """(i, j) of tiles whose core holds land, from a 1/32 decimated land mask."""
    import rasterio
    with rasterio.open(f"{RAST}/TX_Elevation_30m.tif") as g:
        m = g.read_masks(1, out_shape=(g.height // 32, g.width // 32)) > 0
        H, W = g.height, g.width
    out = []
    for i in range(-(-H // CORE)):
        for j in range(-(-W // CORE)):
            if m[i * CORE // 32:(i + 1) * CORE // 32, j * CORE // 32:(j + 1) * CORE // 32].any():
                out.append((i, j))
    return out


def inputs(i, j):
    """Arrays for tile (i, j): z (filled at sinks), land, n, S (inches), P24 (3, H, W; inches), type-III mask."""
    import rasterio
    from rasterio.windows import Window
    from rasterio.warp import reproject, Resampling
    from scipy import ndimage
    prof = ref()
    w = Window(j * CORE - HALO, i * CORE - HALO, TS, TS)
    tr = rasterio.windows.transform(w, prof["transform"])

    def rd(name, fill=-9999.0):
        with rasterio.open(f"{RAST}/{name}.tif") as s:
            a = s.read(1, window=w, boundless=True, fill_value=s.nodata).astype("float32")
            bad = (a == s.nodata) | ~np.isfinite(a)
        return a, bad

    z, zbad = rd("TX_Elevation_30m")
    land = ~zbad
    if land.any() and zbad.any():
        idx = ndimage.distance_transform_edt(zbad, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    elif not land.any():
        return None
    dep, dpb = rd("TX_DEPR_30m")
    dep = np.where(dpb, 0, dep)
    z = np.where(dep > 3.0, z + dep - 3.0, z).astype("float32")
    n, nb = rd("TX_MANN_2023_30m")
    n = np.clip(np.where(nb, 0.035, n), 0.01, 0.5)
    imp, ib = rd("TX_IMP_2023_30m")
    imp = np.where(ib | (imp < 0), 0, np.clip(imp, 0, 100)) / 100.0
    k, kb = rd("TX_KSAT_30m")
    cnp = np.select([kb, k > 40, k > 10, k > 1], [84, 49, 69, 79], 84).astype("float32")
    cn = imp * 98 + (1 - imp) * cnp
    S = (1000.0 / cn - 10.0).astype("float32")
    urban = imp >= 0.2
    d2c, db = rd("TX_D2Coast_30m")
    t3 = ~db & (d2c < 150000)
    P = np.zeros((len(RPS) + 1, TS, TS), "float32")
    for b, rp in enumerate(RPS + (5,)):
        with rasterio.open(f"{RAST}/atlas14/tx{rp}yr24ha.asc") as s:
            a = s.read(1).astype("float32")
            a = np.where(a == s.nodata, np.nan, a / 1000.0)
            dst = np.full((TS, TS), np.nan, "float32")
            reproject(a, dst, src_transform=s.transform, src_crs="EPSG:4269", src_nodata=np.nan, dst_transform=tr,
                      dst_crs=prof["crs"], dst_nodata=np.nan, resampling=Resampling.bilinear)
        med = np.nanmedian(dst) if np.isfinite(dst).any() else np.nanmedian(a)
        P[b] = np.where(np.isfinite(dst), dst, med)
    d = dict(z=z, land=land, n=n, S=S, P=P[:len(RPS)], P5=P[len(RPS)], urban=urban, t3=t3, tr=tr, prof=prof, land30=land)
    if FC > 1:
        def cm(a):
            a = a.astype("float32")
            return a.reshape(a.shape[:-2] + (TS // FC, FC, TS // FC, FC)).mean(axis=(-3, -1))
        for kk in ("z", "n", "S", "P", "P5"):
            d[kk] = cm(d[kk])
        d["land"] = cm(land) >= 0.5
        d["urban"] = cm(urban) >= 0.5
        d["t3"] = cm(t3) >= 0.5
    return d


def simulate(d, hours=24.0, dev="cuda", rain=True, src=None, ramp_h=1.0):
    """rain=False and src=(B, H, W) inflow in m3/s per cell: river inflow mode (utils/flu2d.py), linear ramp over
    ramp_h hours, then constant."""
    import torch
    f = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    z, land = f(d["z"]), f(d["land"])
    n = f(d["n"])
    nx2 = ((n[:, :-1] + n[:, 1:]) / 2) ** 2
    ny2 = ((n[:-1, :] + n[1:, :]) / 2) ** 2
    del n
    S, P24, t3, P5, urban = f(d["S"]), f(d["P"]), f(d["t3"]), f(d["P5"]), f(d["urban"])
    live = land.clone()
    live[:1, :] = 0; live[-1:, :] = 0; live[:, :1] = 0; live[:, -1:] = 0
    B = P24.shape[0]
    h = torch.zeros((B,) + tuple(z.shape), device=dev)
    qx = torch.zeros((B, z.shape[0], z.shape[1] - 1), device=dev)
    qy = torch.zeros((B, z.shape[0] - 1, z.shape[1]), device=dev)
    hmax = torch.zeros_like(h)
    Qprev = torch.zeros_like(h)
    absorbed = torch.zeros(B, device=dev, dtype=torch.float64)
    added = torch.zeros(B, device=dev, dtype=torch.float64)

    def step(h, qx, qy, hmax, dt):
        eta = z + h
        hfx = torch.clamp(torch.maximum(eta[..., :-1], eta[..., 1:]) - torch.maximum(z[:, :-1], z[:, 1:]), min=0)
        qx = (qx - G * hfx * dt * (eta[..., 1:] - eta[..., :-1]) / DX) / \
             (1 + G * dt * nx2 * qx.abs() / torch.clamp(hfx, min=1e-3) ** (7.0 / 3.0))
        qx = torch.where(hfx > 1e-3, qx, torch.zeros_like(qx))
        qx = torch.minimum(torch.maximum(qx, -h[..., 1:] * DX / (4 * dt)), h[..., :-1] * DX / (4 * dt))
        hfy = torch.clamp(torch.maximum(eta[..., :-1, :], eta[..., 1:, :]) - torch.maximum(z[:-1, :], z[1:, :]), min=0)
        qy = (qy - G * hfy * dt * (eta[..., 1:, :] - eta[..., :-1, :]) / DX) / \
             (1 + G * dt * ny2 * qy.abs() / torch.clamp(hfy, min=1e-3) ** (7.0 / 3.0))
        qy = torch.where(hfy > 1e-3, qy, torch.zeros_like(qy))
        qy = torch.minimum(torch.maximum(qy, -h[..., 1:, :] * DX / (4 * dt)), h[..., :-1, :] * DX / (4 * dt))
        F = torch.nn.functional.pad
        div = F(qx, (1, 0)) - F(qx, (0, 1)) + F(qy, (0, 0, 1, 0)) - F(qy, (0, 0, 0, 1))
        h = torch.clamp(h + dt * div / DX, min=0)
        out = (h * (1 - live)).sum(dim=(-2, -1))
        h = h * live
        hmax = torch.maximum(hmax, h)
        return h, qx, qy, hmax, out

    cstep = torch.compile(step, dynamic=False)
    if src is not None:
        srate = f(src) / (DX * DX)                       # m/s of depth
        stot = torch.as_tensor(np.asarray(src).sum(axis=(-2, -1)), dtype=torch.float64, device=dev) / (DX * DX)
    x2, y2, x3, y3 = T2[:, 0], T2[:, 1], T3[:, 0], T3[:, 1]
    t, dt, k, nrain = 0.0, 1.0, 0, 0
    t_end = hours * 3600.0
    next_rain = 0.0
    t0 = time.time()
    dtt = torch.tensor(dt, device=dev)
    while t < t_end:
        if src is not None:
            ramp = min(1.0, t / (ramp_h * 3600.0) + 1e-9)
            hb = h
            h = torch.clamp(h + srate * (dt * ramp), min=0)    # negative sources (confluences) take out at most what is there
            added += (h - hb).sum(dim=(-2, -1)).double()
        if rain and t >= next_rain:
            hr = min((t + 60.0) / 3600.0, 24.0)
            fr = torch.where(t3 > 0, float(np.interp(hr, x3, y3)), float(np.interp(hr, x2, y2)))
            Pt = P24 * fr
            Q = torch.where(Pt > 0.2 * S, (Pt - 0.2 * S) ** 2 / (Pt + 0.8 * S), torch.zeros_like(Pt))
            P5t = P5 * fr
            Q5 = torch.where(P5t > 0.2 * S, (P5t - 0.2 * S) ** 2 / (P5t + 0.8 * S), torch.zeros_like(P5t))
            Q = torch.clamp(Q - Q5 * urban, min=0)
            dq = (Q - Qprev) * 0.0254 * land
            h = h + dq
            added += dq.sum(dim=(-2, -1)).double()
            Qprev = Q
            next_rain += 60.0
            nrain += 1
        if k % (25 if src is None else 10) == 0:
            hm = float(h.max())
            dt = min(DTMAX if src is None else 4.0, 0.6 * DX / np.sqrt(G * max(hm, 0.05)))
            dt = max(dt, 0.2)
            dtt = torch.tensor(dt, device=dev)
        h, qx, qy, hmax, out = cstep(h, qx, qy, hmax, dtt)
        absorbed += out.double()
        t += dt
        k += 1
        if k % 5000 == 0:
            torch.cuda.synchronize()
            log(f"  t {t / 3600:5.2f} h, step {k}, dt {dt:.2f} s, h_max {hm:.2f} m, {time.time() - t0:.0f}s wall")
    torch.cuda.synchronize()
    store = (h.sum(dim=(-2, -1))).double()
    bal = ((store + absorbed - added) / added.clamp(min=1e-9)).cpu().numpy()
    info = dict(steps=k, wall=time.time() - t0, added_m3=(added * DX * DX).cpu().numpy(),
                stored_m3=(store * DX * DX).cpu().numpy(), absorbed_m3=(absorbed * DX * DX).cpu().numpy(), balance=bal)
    hm = hmax.cpu().numpy()
    hm[hm < 0.01] = 0
    return hm, info


def up30(hm):
    return hm if FC == 1 else np.repeat(np.repeat(hm, FC, axis=-2), FC, axis=-1)


def write_tile(hm, d, path_fmt):
    import rasterio
    from rasterio.windows import Window
    prof = d["prof"]
    land = d["land30"][HALO:HALO + CORE, HALO:HALO + CORE]
    hm = up30(hm)
    tr = rasterio.windows.transform(Window(HALO, HALO, CORE, CORE), d["tr"])
    p = dict(prof, width=CORE, height=CORE, transform=tr, dtype="float32", nodata=-9999.0)
    for b, rp in enumerate(RPS):
        a = np.where(land, hm[b, HALO:HALO + CORE, HALO:HALO + CORE], -9999.0).astype("float32")
        out = path_fmt.format(rp=rp)
        with rasterio.open(out + ".part", "w", **p) as o:
            o.write(a, 1)
        os.replace(out + ".part", out)


def summary(hm, d, tag):
    land = d["land30"][HALO:HALO + CORE, HALO:HALO + CORE]
    hm = up30(hm)
    for b, rp in enumerate(RPS):
        v = hm[b, HALO:HALO + CORE, HALO:HALO + CORE][land]
        w = v[v >= 0.05]
        log(f"{tag} RP{rp}: share >= 5 cm {(v >= 0.05).mean():.4f}, >= 30 cm {(v >= 0.3).mean():.4f}; p50/p90/p99 of "
            f"wet {np.percentile(w, [50, 90, 99]).round(2).tolist() if w.size else []} m")


def smoke(lon, lat, hours):
    from pyproj import Transformer
    prof = ref()
    x, y = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True).transform(lon, lat)
    col, row = ~prof["transform"] * (x, y)
    i, j = int(row // CORE), int(col // CORE)
    log(f"smoke tile ({i}, {j}) for lon {lon} lat {lat}, {hours} h")
    t0 = time.time()
    d = inputs(i, j)
    log(f"inputs {time.time() - t0:.0f}s; land share {d['land'].mean():.3f}; P24 medians "
        f"{[round(float(np.median(p[d['land']])), 2) for p in d['P']]} in; type III share {d['t3'].mean():.2f}")
    hm, info = simulate(d, hours)
    log(f"steps {info['steps']}, wall {info['wall']:.0f}s; added {info['added_m3'].round(-3).tolist()} m3, stored "
        f"{info['stored_m3'].round(-3).tolist()}, absorbed {info['absorbed_m3'].round(-3).tolist()}, "
        f"mass balance error {info['balance'].round(5).tolist()}")
    summary(hm, d, "smoke")
    os.makedirs(OUT, exist_ok=True)
    write_tile(hm, d, f"{OUT}/smoke{RES}_{i}_{j}_RP{{rp}}.tif")
    log("SMOKE_END")


def run(K, N):
    os.makedirs(TILES, exist_ok=True)
    tl = tile_list()
    mine = [t for q, t in enumerate(tl) if q % N == K]
    log(f"{len(tl)} land tiles, this worker {len(mine)}")
    for i, j in mine:
        fmt = f"{TILES}/{i:02d}_{j:02d}_RP{{rp}}.tif"
        if all(os.path.exists(fmt.format(rp=rp)) for rp in RPS):
            continue
        t0 = time.time()
        d = inputs(i, j)
        if d is None:
            continue
        hm, info = simulate(d)
        write_tile(hm, d, fmt)
        summary(hm, d, f"tile {i:02d}_{j:02d}")
        log(f"TILE_END {i:02d}_{j:02d}: {info['steps']} steps, sim {info['wall']:.0f}s, total {time.time() - t0:.0f}s, "
            f"mass balance error {info['balance'].round(5).tolist()}")
    log(f"ROG_RUN_END {K}/{N}")


def mosaic():
    import rasterio
    from rasterio.windows import from_bounds
    prof = ref()
    for rp in MOS_RPS:
        out = f"{RAST}/TX_{NAME}_RP{rp}_30m.tif"
        assert not os.path.exists(out), f"{out} exists"
        A = np.full((prof["height"], prof["width"]), -9999.0, "float32")
        for f in sorted(glob.glob(f"{TILES}/*_RP{rp}.tif")):
            with rasterio.open(f) as s:
                a = s.read(1)
                w = from_bounds(*s.bounds, transform=prof["transform"]).round_offsets().round_lengths()
            r0, c0 = int(w.row_off), int(w.col_off)
            rs, cs = max(r0, 0), max(c0, 0)
            sub = a[rs - r0:, cs - c0:][:prof["height"] - rs, :prof["width"] - cs]
            dst = A[rs:rs + sub.shape[0], cs:cs + sub.shape[1]]
            dst[sub != -9999.0] = sub[sub != -9999.0]
        p = dict(prof, dtype="float32", nodata=-9999.0, BIGTIFF="YES")
        with rasterio.open(out, "w", **p) as d:
            d.write(A, 1)
            d.update_tags(source=f"FloodFM pluvial v1 (utils/rog.py): rain-on-grid local-inertial 2D model at {RES} m, 24-h NOAA "
                                 "Atlas 14 storm, NRCS Type II/III, SCS-CN excess; max depth", unit="m", note=f"RP{rp}")
        v = A[A != -9999.0]
        log(f"saved {out}: valid {v.size:,}, share >= 5 cm {(v >= 0.05).mean():.4f}, p50/p90/p99 of wet "
            f"{np.percentile(v[v >= 0.05], [50, 90, 99]).round(2).tolist()}")
    log("MOSAIC_END")


def npz():
    """NPZ: Pluvial = ROG / ROG60 (rain-on-grid), Fluvial = NWMRP (six-map label table)."""
    import pandas as pd
    import h3
    out = NPZ
    assert not os.path.exists(out), f"{out} exists"
    keys = np.load("src/tx_hex11_3dep.npz", allow_pickle=True)["keys"]
    ksort = np.argsort(keys)
    ks = keys[ksort]
    names = [("Pluvial", f"{NAME}_RP{r}", r) for r in RPS] + [("Fluvial", f"NWMRP_RP{r}", r) for r in RPS]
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
    log(f"saved {out}, maps {maps.tolist()}; NPZ3_END")


if __name__ == "__main__":
    os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
    sys.path.insert(0, ".")
    st = sys.argv[1]
    if st == "smoke":
        smoke(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 24.0)
    elif st == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    elif st == "mosaic":
        mosaic()
    elif st == "npz":
        npz()
