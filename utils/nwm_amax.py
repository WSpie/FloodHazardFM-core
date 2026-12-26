"""Annual-maximum streamflow and return-period flows per NWM reach for Texas, from the NWM v3.0 retrospective
(s3://noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr, public, hourly 1979-02-01 .. 2023-02-01).
Fluvial v1 label for FloodFM: NOAA OWP's own recurrence flows sit in a requester-pays bucket, so we compute
them ourselves.
  amax : water-year (Oct-Sep) maxima of hourly streamflow, WY1980-WY2022 (43 complete years), for every NWM reach with
         latitude 25.5-37.5, longitude -107.5 to -93.0 (Texas plus the parts of its HUC6 basins outside it).
         -> ext_data/nwm_rp/amax.npz (feature_id, wy, amax m3/s, nvalid hours)
  fit  : Log-Pearson III per reach (method of moments on log10 of the non-zero maxima, station skew clipped to
         [-1.5, 1.5]; zero years handled with the conditional-probability adjustment of Bulletin 17B; reaches with
         more than half zero years -> 0). -> ext_data/nwm_rp/rp_flows.parquet (feature_id, q10, q100, q500, ...)
Usage (from the project root): python -m utils.nwm_amax amax|fit
"""
import os
import sys
import time
import numpy as np

URL = "noaa-nwm-retrospective-3-0-pds/CONUS/zarr/chrtout.zarr"
OUT = "ext_data/nwm_rp"
BOX = (25.5, 37.5, -107.5, -93.0)
_S = {}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def _init(sel, wy, ct, cf, fill, shape):
    import fsspec
    import numcodecs
    _S.update(fs=fsspec.filesystem("s3", anon=True), sel=sel, wy=wy, ct=ct, cf=cf, fill=fill, shape=shape,
              codec=numcodecs.Zstd())


def _task(args):
    col, tc = args
    S = _S
    ct, cf = S["ct"], S["cf"]
    t0 = tc * ct
    nt = min(ct, S["shape"][0] - t0)
    for k in range(5):
        try:
            raw = S["fs"].cat(f"{URL}/streamflow/{tc}.{col}")
            break
        except Exception as ex:
            if k == 4:
                return col, tc, None, repr(ex)[:200]
            time.sleep(2 + 5 * k)
    a = np.frombuffer(S["codec"].decode(raw), dtype="<i4")
    ncol = a.size // ct
    a = a.reshape(ct, ncol)[:nt]
    idx = S["sel"][col]
    v = a[:, idx - col * cf].astype("float32")
    v[(a[:, idx - col * cf] == S["fill"]) | (v < 0)] = np.nan
    w = S["wy"][t0:t0 + nt]
    out = {}
    for y in np.unique(w):
        m = w == y
        with np.errstate(all="ignore"):
            out[int(y)] = (np.nanmax(v[m], axis=0) * 0.01, np.isfinite(v[m]).sum(0).astype("int32"))
    return col, tc, out, None


def amax():
    import fsspec
    import zarr
    import pandas as pd
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    dst = f"{OUT}/amax.npz"
    assert not os.path.exists(dst), f"{dst} exists"
    g = zarr.open_consolidated(fsspec.get_mapper("s3://" + URL, anon=True), mode="r")
    q = g["streamflow"]
    ct, cf = q.chunks
    fill = q.fill_value if q.fill_value is not None else q.attrs.get("_FillValue", -999900)
    assert abs(float(q.attrs.get("scale_factor", 0.01)) - 0.01) < 1e-6, q.attrs
    la, lo, fid = g["latitude"][:], g["longitude"][:], g["feature_id"][:].astype("int64")
    pos = np.where((la > BOX[0]) & (la < BOX[1]) & (lo > BOX[2]) & (lo < BOX[3]))[0]
    tv = g["time"]
    step, _, origin = tv.attrs["units"].partition(" since ")
    t = pd.Timestamp(origin) + pd.to_timedelta(tv[:].astype("int64"), unit=step)
    wy = (t.year + (t.month >= 10)).to_numpy()
    years = np.arange(1980, 2023)
    cols = np.unique(pos // cf)
    sel = {int(c): pos[pos // cf == c] for c in cols}
    ntc = -(-q.shape[0] // ct)
    tasks = [(int(c), tc) for c in cols for tc in range(ntc)]
    log(f"{len(pos):,} reaches, {len(cols)} feature chunks x {ntc} time chunks = {len(tasks):,} chunks; "
        f"time {t[0]} .. {t[-1]}; fill {fill}")
    col_off = {}
    o = 0
    for c in cols:
        col_off[int(c)] = o
        o += len(sel[int(c)])
    A = np.full((len(years), len(pos)), np.nan, "float32")
    N = np.zeros((len(years), len(pos)), "int32")
    yi = {int(y): i for i, y in enumerate(years)}
    t0, bad = time.time(), []
    with Pool(64, initializer=_init, initargs=(sel, wy, ct, cf, fill, q.shape)) as pool:
        for k, (c, tc, out, err) in enumerate(pool.imap_unordered(_task, tasks, chunksize=4)):
            if err:
                bad.append((c, tc, err))
                continue
            s = slice(col_off[c], col_off[c] + len(sel[c]))
            for y, (mx, n) in out.items():
                if y in yi:
                    A[yi[y], s] = np.fmax(A[yi[y], s], mx)
                    N[yi[y], s] += n
            if (k + 1) % 1000 == 0:
                log(f"  {k + 1:,}/{len(tasks):,} chunks, {time.time() - t0:.0f}s, failed {len(bad)}")
    assert not bad, f"{len(bad)} chunks failed, e.g. {bad[:3]}"
    order = np.concatenate([sel[int(c)] for c in cols])
    np.savez(dst, feature_id=fid[order], lat=la[order], lon=lo[order], wy=years, amax=A, nvalid=N)
    full = (N >= 24 * 360).mean()
    log(f"saved {dst}: share of reach-years with >= 360 days of data {full:.4f}; median annual max "
        f"{np.nanmedian(A):.2f} m3/s; AMAX_END")


def _kfactor(g, p):
    """Frequency factor of the Pearson III distribution (Wilson-Hilferty), non-exceedance probability p."""
    from scipy.stats import norm
    z = norm.ppf(p)
    g = np.where(np.abs(g) < 1e-6, 1e-6, g)
    k = g / 6.0
    return (2.0 / g) * ((1 + k * z - k * k) ** 3 - 1)


def fit():
    import pandas as pd
    dst = f"{OUT}/rp_flows.parquet"
    assert not os.path.exists(dst), f"{dst} exists"
    z = np.load(f"{OUT}/amax.npz")
    A = z["amax"].astype("float64")
    ok_year = z["nvalid"] >= 24 * 300
    A[~ok_year] = np.nan
    n = np.isfinite(A).sum(0)
    pos = np.where(A > 0, A, np.nan)
    npos = np.isfinite(pos).sum(0)
    L = np.log10(pos)
    m = np.nanmean(L, 0)
    s = np.nanstd(L, 0, ddof=1)
    with np.errstate(all="ignore"):
        g = (npos / ((npos - 1) * (npos - 2))) * np.nansum((L - m) ** 3, 0) / s ** 3
    g = np.clip(np.nan_to_num(g), -1.5, 1.5)
    frac = npos / np.maximum(n, 1)                         # share of years with flow (conditional probability)
    res = dict(feature_id=z["feature_id"], n_years=n, n_pos=npos, mean_log=m, sd_log=s, skew=g)
    for T in (2, 10, 25, 50, 100, 500):
        pexc = 1.0 / T
        pc = 1 - pexc / np.maximum(frac, 1e-9)              # non-exceedance within the non-zero population
        qT = 10 ** (m + _kfactor(g, np.clip(pc, 1e-6, 1 - 1e-9)) * s)
        qT = np.where((n >= 20) & (npos >= 10) & (frac > 0.5) & (pc > 0), qT, 0.0)
        res[f"q{T}"] = qT.astype("float32")
    df = pd.DataFrame(res)
    df.to_parquet(dst, index=False)
    ok = df.n_years >= 20
    log(f"saved {dst}: {len(df):,} reaches, {ok.mean():.3f} with >= 20 years; median q10 / q100 / q500 "
        f"{df.q10[ok].median():.2f} / {df.q100[ok].median():.2f} / {df.q500[ok].median():.2f} m3/s; "
        f"q100 > q10 in {(df.q100[ok] >= df.q10[ok]).mean():.4f}; FIT_END")


def fit_gev():
    """GEV by L-moments (Hosking 1985 approximation for the shape), per reach, on the same annual maxima. LP3 on log flows blows up on ephemeral reaches (near-zero dry-year maxima -> huge log variance; q500 up
    to 600x the 43-year maximum). Shape k clipped to [-0.3, 0.3]; Q_T also capped at c_T x the observed 43-year maximum
    (c = 1.5 / 3 / 5 for T = 10 / 100 / 500; ~1 / 2 / 3 for T = 2 / 25 / 50). -> ext_data/nwm_rp/rp_flows_gev.parquet"""
    import pandas as pd
    from scipy.special import gamma
    dst = f"{OUT}/rp_flows_gev.parquet"
    assert not os.path.exists(dst), f"{dst} exists"
    z = np.load(f"{OUT}/amax.npz")
    A = z["amax"].astype("float64")
    A[z["nvalid"] < 24 * 300] = np.nan
    n = np.isfinite(A).sum(0)
    X = np.sort(A, axis=0)                                  # NaN last
    i = np.arange(1, X.shape[0] + 1)[:, None].astype("float64")
    v = np.isfinite(X)
    Xz = np.where(v, X, 0.0)
    nn = np.maximum(n, 3).astype("float64")
    b0 = Xz.sum(0) / nn
    b1 = (Xz * np.where(v, (i - 1) / (nn - 1), 0)).sum(0) / nn
    b2 = (Xz * np.where(v, (i - 1) * (i - 2) / ((nn - 1) * (nn - 2)), 0)).sum(0) / nn
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    with np.errstate(all="ignore"):
        t3 = np.where(l2 > 0, l3 / l2, 0.0)
        c = 2.0 / (3.0 + t3) - np.log(2) / np.log(3)
        k = np.clip(7.8590 * c + 2.9554 * c * c, -0.3, 0.3)
        k = np.where(np.abs(k) < 1e-6, 1e-6, k)
        alpha = l2 * k / ((1 - 2.0 ** (-k)) * gamma(1 + k))
        xi = l1 + alpha * (gamma(1 + k) - 1) / k
    mx = np.nanmax(np.where(v, X, np.nan), 0)
    cap = {2: 1.0, 10: 1.5, 25: 2.0, 50: 3.0, 100: 3.0, 500: 5.0}
    res = dict(feature_id=z["feature_id"], n_years=n, l1=l1, l2=l2, t3=t3, k=k, obsmax=mx)
    for T in (2, 10, 25, 50, 100, 500):
        F = 1 - 1.0 / T
        q = xi + alpha / k * (1 - (-np.log(F)) ** k)
        q = np.clip(np.minimum(q, cap[T] * mx), 0, None)
        res[f"q{T}"] = np.where((n >= 20) & (l2 > 0), q, 0.0).astype("float32")
    df = pd.DataFrame(res)
    df.to_parquet(dst, index=False)
    ok = df.n_years >= 20
    log(f"saved {dst}: median q10 / q100 / q500 {df.q10[ok].median():.2f} / {df.q100[ok].median():.2f} / "
        f"{df.q500[ok].median():.2f}; p99.9 q500 {df.q500[ok].quantile(.999):.0f}, max {df.q500.max():.0f} m3/s; "
        f"median q500 / 43-yr max {(df.q500 / df.obsmax)[ok & (df.obsmax > 1)].median():.2f}; "
        f"share capped at T=500 {(df.q500 >= 4.999 * df.obsmax)[ok & (df.obsmax > 0)].mean():.3f}; GEV_END")


if __name__ == "__main__":
    os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
    {"amax": amax, "fit": fit, "gev": fit_gev}[sys.argv[1]]()
