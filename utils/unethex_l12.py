"""[unethex copy of utils/unet30_l12.py; inputs averaged to each H3 cell, see HEX block]
U-Net baselines for lines 1-2 on NATIVE 30 m inputs, with an equal-budget hyper-parameter search.

What changed from utils/unet_l12.py (60 m grid of cell values):
  * static inputs are read from the 30 m TX rasters themselves (TX_<NAME>_30m.tif, EPSG:3083, TX_Elevation grid):
    elevation, HAND, TWI, depression, distance to stream (all / order >= 4), distance to coast, imperviousness,
    road density, and NLCD 2023 classes as 0/1 masks (pasture 81, developed 21-24, crops 82, wetland 90/95);
    the window is the study area's bounding box plus 1 km, so convolutions see terrain beyond the area edge.
  * rainfall: MRMS is ~1 km, coarser than an H3 L10 cell, so each pixel takes its cell's rain3 (total, peak, duration).
  * the U-Net predicts depth (ft) per 30 m pixel; the loss compares the MEAN prediction over each H3 cell's pixels
    with that cell's label, which is exactly how every model is scored.
Split, held storms, split seeds, scoring and outputs are the same as utils/unet_l12.py.

Hyper-parameter search (equal budget with the tree models, utils/tune_l12.py): config 0 = the published setting,
configs 1-9 drawn at random from a fixed space. Configs are compared on the validation cells of the TRAINING storms
(the newproto `va` mask), never on the held-out storm.

Usage: python -m utils.unet30_l12 prep                                  (once: 30 m grids for the six areas)
       python -m utils.unet30_l12 <SeleemUNet|ZiyaUNet> <group> <test index> <seed> <config>
Output: img/baselines/unet30/<arch>_g<g>_t<k>_s<seed>_c<config>.csv (+ .parquet with test-row predictions)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from utils.base_rf import THRS, extent_scores
from utils.unet_l12 import UNet

R = "/path/to/TX_features/rasters"
GRID = "src/unet30"
OUTD = "img/baselines/unethex"
X0, Y1, PIX = 873000.0, 8045430.0, 30.0            # TX_Elevation_30m grid origin
MARGIN = 1000.0
STATIC = [("elevation", "TX_Elevation_30m.tif", True), ("hand", "TX_HAND_30m.tif", True),
          ("twi", "TX_TWI_30m.tif", False), ("depression", "TX_DEPR_30m.tif", False),
          ("d2stream_so0", "TX_D2Stream_so0_30m.tif", True), ("imp", "TX_IMP_2023_30m.tif", True),
          ("rd500", "TX_RD500_30m.tif", True)]
LC = [("lc_pasture", (81,)), ("lc_developed", (21, 22, 23, 24)), ("lc_crops", (82,)), ("lc_wetland", (90, 95))]
STATIC2 = [("d2coast", "TX_D2Coast_30m.tif", True), ("d2stream_so4", "TX_D2Stream_so4_30m.tif", True)]
NCH = len(STATIC) + len(LC) + len(STATIC2)          # 13, same channels and order as the raw13 cell features
EPOCH_S, MAXEP_S, PAT_S = 50, 60, 5
if os.environ.get("UNET_SMOKE"):
    OUTD, MAXEP_S = "logs/base_smoke/unethex", 2
torch.set_num_threads(2)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------ configs
def config(arch, i):
    if arch == "SeleemUNet":
        c = dict(lr=1e-3, drop=0.5, w0=32, bs=10, tile=256)
        space = dict(lr=[1e-3, 5e-4, 2e-4, 1e-4], drop=[0.5, 0.3, 0.1, 0.0], w0=[16, 32, 64], bs=[8, 10, 16],
                     tile=[128, 256, 384])
    else:
        c = dict(lr=1e-4, w0=16, nlev=6, patch=32, bs=16, epochs=50)
        space = dict(lr=[1e-4, 3e-4, 1e-3], w0=[8, 16, 32], nlev=[5, 6], patch=[32, 64], bs=[16, 32],
                     epochs=[50])
    if i > 0:
        rng = np.random.default_rng(7919 * i + (1 if arch == "SeleemUNet" else 2))
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
    return c


# ------------------------------------------------------------------ prep: 30 m grid per study area
def _prep_area(a):
    import h3.api.basic_int as h3
    import rasterio as rio
    from pyproj import Transformer
    from rasterio.windows import Window
    os.makedirs(GRID, exist_ok=True)
    out = f"{GRID}/area{a}.npz"
    if os.path.exists(out):
        return f"area {a}: exists"
    t0 = time.time()
    sa = pd.read_parquet("src/study_area_cells.parquet", columns=["h3_l10_id", "study_area"])
    ids = np.sort(sa.h3_l10_id[sa.study_area == a].to_numpy().astype("uint64"))
    ll = np.array([h3.cell_to_latlng(int(c)) for c in ids])
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3083", always_xy=True).transform(ll[:, 1], ll[:, 0])
    c0 = int(np.floor((x.min() - MARGIN - X0) / PIX))
    r0 = int(np.floor((Y1 - (y.max() + MARGIN)) / PIX))
    W = int(np.ceil((x.max() + MARGIN - X0) / PIX)) - c0
    H = int(np.ceil((Y1 - (y.min() - MARGIN)) / PIX)) - r0
    W, H = ((W + 63) // 64) * 64, ((H + 63) // 64) * 64
    rr, cc = np.mgrid[0:H, 0:W]
    lo, la = Transformer.from_crs("EPSG:3083", "EPSG:4326", always_xy=True).transform(
        X0 + (c0 + cc.ravel() + 0.5) * PIX, Y1 - (r0 + rr.ravel() + 0.5) * PIX)
    cid = np.fromiter((h3.latlng_to_cell(p, q, 10) for p, q in zip(la, lo)), "uint64", count=len(la))
    p = np.clip(np.searchsorted(ids, cid), 0, len(ids) - 1)
    cell = np.where(ids[p] == cid, p, -1).astype("int32")
    miss = np.setdiff1d(np.arange(len(ids)), cell[cell >= 0])
    if len(miss):                                     # a cell with no pixel centre gets its centroid pixel
        cc_ = ((x[miss] - X0) / PIX).astype(int) - c0
        rr_ = ((Y1 - y[miss]) / PIX).astype(int) - r0
        cell[rr_ * W + cc_] = miss
    cell = cell.reshape(H, W)
    win = Window(c0, r0, W, H)
    X = np.zeros((NCH, H, W), "float32")
    j = 0
    for name, f, _ in STATIC:
        with rio.open(f"{R}/{f}") as s:
            v = s.read(1, window=win, boundless=True, fill_value=s.nodata).astype("float32")
            v[v == s.nodata] = np.nan
        X[j] = v
        j += 1
    with rio.open(f"{R}/TX_LC_2023_30m.tif") as s:
        lc = s.read(1, window=win, boundless=True, fill_value=s.nodata)
    for name, codes in LC:
        X[j] = np.isin(lc, codes).astype("float32")
        j += 1
    for name, f, _ in STATIC2:
        with rio.open(f"{R}/{f}") as s:
            v = s.read(1, window=win, boundless=True, fill_value=s.nodata).astype("float32")
            v[v == s.nodata] = np.nan
        X[j] = v
        j += 1
    np.savez(out, ids=ids, cell=cell, X=X, r0=r0, c0=c0)
    nan = float(np.isnan(X[:, cell >= 0]).mean())
    return (f"area {a}: {len(ids):,} cells, grid {H} x {W} ({H*W/1e6:.1f} M px), pixels in cells "
            f"{(cell >= 0).sum():,}, cells without a pixel centre {len(miss)}, NaN share inside cells {nan:.4f} "
            f"({time.time()-t0:.0f}s)")


def prep():
    from multiprocessing import Pool
    with Pool(6) as p:
        for msg in p.imap_unordered(_prep_area, range(1, 7)):
            log(msg)
    log("PREP_END")


# ------------------------------------------------------------------ one training job
def main(arch, g, k, seed, ci):
    from utils.f2duel import cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.models import metrics
    from utils.newproto import EXTREME, GROUPS, PAIRS, held_list, split
    cfg = config(arch, ci)
    os.makedirs(OUTD, exist_ok=True)
    out = f"{OUTD}/{arch}_g{g}_t{k}_s{seed}_c{ci}.csv"
    assert not os.path.exists(out), out
    try:
        os.close(os.open(out + ".lock", os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        log(f"{out}: taken by another runner, skipping")
        return
    t0 = time.time()
    group = GROUPS[g]
    pool = load_pool()
    blocks = build_blocks(pool)
    sa = pool["sa"]
    ylog = blocks["y"].numpy()
    yft = np.expm1(ylog)
    idx = cell_rows(blocks, sa)
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
    hs = np.asarray(c11["h3_l10_id"])[idx].astype("uint64")
    rain3 = feature_matrix(blocks, np.ones(len(ylog), bool), cols=("rain3",))[:, -3:].astype("float64")
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    held, held_events, kind = tests[k]
    tr, va, te = split(blocks, group, held_events, seed)
    rmu, rsd = rain3[tr].mean(0), rain3[tr].std(0)
    rain3 = ((rain3 - rmu) / np.where(rsd == 0, 1, rsd)).astype("float32")
    s_area, s_event = np.asarray(blocks["s_area"]), np.asarray(blocks["s_event"]).astype(str)
    # static 30 m stacks, normalised with statistics over the pixels inside the group's study cells
    areas = {}
    for a in group:
        z = np.load(f"{GRID}/area{a}.npz")
        areas[a] = dict(ids=z["ids"], cell=z["cell"], X=z["X"])
    # HEX: each pixel inside a study cell takes that cell's mean of the raw 30 m channel; outside cells -> NaN (-> 0)
    for A in areas.values():
        c = A["cell"]; inside = c >= 0; n = len(A["ids"])
        for j in range(NCH):
            v = A["X"][j]; m = inside & ~np.isnan(v)
            sm = np.bincount(c[m], weights=v[m].astype("float64"), minlength=n)
            ct = np.bincount(c[m], minlength=n)
            cm = np.where(ct > 0, sm / np.maximum(ct, 1), np.nan).astype("float32")
            o = np.full(v.shape, np.nan, "float32"); o[inside] = cm[c[inside]]
            A["X"][j] = o
    logm = np.array([lg for _, _, lg in STATIC] + [False] * len(LC) + [lg for _, _, lg in STATIC2])
    for A in areas.values():
        A["X"][logm] = np.sign(A["X"][logm]) * np.log1p(np.abs(A["X"][logm]))
    vals = np.concatenate([A["X"][:, A["cell"] >= 0] for A in areas.values()], axis=1)
    mu, sd = np.nanmean(vals, 1), np.nanstd(vals, 1)
    del vals
    for A in areas.values():
        Xn = (A["X"] - mu[:, None, None]) / np.where(sd == 0, 1, sd)[:, None, None]
        A["X"] = torch.from_numpy(np.nan_to_num(Xn, nan=0.0).astype("float16"))
        A["cellt"] = torch.from_numpy(A["cell"].astype("int64"))
    # one "image" per (area, event): per-cell rain, label and split masks over the area's cell list
    starts = np.r_[0, np.where((s_area[1:] != s_area[:-1]) | (s_event[1:] != s_event[:-1]))[0] + 1]
    ends = np.r_[starts[1:], len(s_area)]
    imgs, tests_img = [], []
    for s, e_ in zip(starts, ends):
        a = int(s_area[s])
        if a not in group:
            continue
        rows = np.arange(s, e_)
        if not (tr[rows].any() or va[rows].any() or te[rows].any()):
            continue
        A = areas[a]
        n_a = len(A["ids"])
        p = np.clip(np.searchsorted(A["ids"], hs[rows]), 0, n_a - 1)
        ok = A["ids"][p] == hs[rows]
        assert ok.mean() > 0.999, f"area {a}: {ok.mean():.4f} of rows found in the 30 m grid"
        lc_, rows_ = p[ok], rows[ok]
        rain = np.zeros((n_a, 3), "float32")
        y = np.zeros(n_a, "float32")
        m_tr, m_va, m_te = np.zeros(n_a, bool), np.zeros(n_a, bool), np.zeros(n_a, bool)
        row_of = np.full(n_a, -1, "int64")
        rain[lc_], y[lc_], row_of[lc_] = rain3[rows_], yft[rows_], rows_
        m_tr[lc_], m_va[lc_], m_te[lc_] = tr[rows_], va[rows_], te[rows_]
        im = dict(a=a, rain=torch.from_numpy(rain), y=torch.from_numpy(y), mtr=torch.from_numpy(m_tr),
                  mva=torch.from_numpy(m_va), mte=m_te, row_of=row_of)
        if m_te.any():
            tests_img.append(im)
        elif m_tr.any() or m_va.any():
            imgs.append(im)
    ntr = sum(int(i["mtr"].sum()) for i in imgs)
    log(f"{arch} g{g} test {k} ({held}, {kind}) seed {seed} config {ci} {cfg}: {len(imgs)} training images, "
        f"{ntr:,} training cells, {len(tests_img)} test images; prep {time.time()-t0:.0f}s")
    dev = "cuda"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if arch == "SeleemUNet":
        widths = [min(cfg["w0"] * 2 ** i, 512) for i in range(5)]
        net, size, bs = UNet(NCH + 3, widths, drop=cfg["drop"]), cfg["tile"], cfg["bs"]
    else:
        widths = [min(cfg["w0"] * 2 ** i, 512) for i in range(cfg["nlev"])]
        net, size, bs = UNet(NCH, widths, rain=True), cfg["patch"], cfg["bs"]
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    wts = np.array([float(i["mtr"].sum()) for i in imgs])
    wts /= wts.sum()

    def crop(im, r0, c0, S):
        A = areas[im["a"]]
        cl = A["cellt"][r0:r0 + S, c0:c0 + S]
        inside = cl >= 0
        ci_ = cl.clamp(min=0)
        rain = im["rain"][ci_].permute(2, 0, 1) * inside[None]
        x = torch.cat([A["X"][:, r0:r0 + S, c0:c0 + S].float(), rain], 0)
        return x, cl

    def batch(S, mask_key="mtr", tries=200):
        xb, cb, ib = [], [], []
        while len(xb) < bs and tries:
            im = imgs[rng.choice(len(imgs), p=wts)]
            H, W = areas[im["a"]]["cell"].shape
            r0, c0 = int(rng.integers(0, H - S + 1)), int(rng.integers(0, W - S + 1))
            x, cl = crop(im, r0, c0, S)
            m = (cl >= 0) & im[mask_key][cl.clamp(min=0)]
            if m.float().mean() < 0.05:
                tries -= 1
                continue
            xb.append(x)
            cb.append(cl)
            ib.append(im)
        return xb, cb, ib

    def rain_vec(x):                                   # Ziya: patch mean of the rain channels over study pixels
        cnt = (x[:, NCH:NCH + 1].abs().sum(1, keepdim=True) > 0).float().sum((2, 3)).clamp(min=1)
        return x[:, NCH:NCH + 3].sum((2, 3)) / cnt

    def forward(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if arch == "SeleemUNet":
                return net(x).float()
            return net(x[:, :NCH], rain_vec(x)).float()

    def cell_loss(p, cb, ib, key):
        """MSE between each cell's mean pixel prediction and its label, over cells in `key` (tr / va)."""
        gid, pv, yv = [], [], []
        off = 0
        for b, (cl, im) in enumerate(zip(cb, ib)):
            cl = cl.to(dev)
            n_a = len(im["y"])
            m = (cl >= 0) & im[key].to(dev)[cl.clamp(min=0)]
            gid.append(cl[m] + off)
            pv.append(p[b][m])
            yv.append(im["y"].to(dev)[cl[m]])
            off += n_a
        gid, pv, yv = torch.cat(gid), torch.cat(pv), torch.cat(yv)
        u, inv = torch.unique(gid, return_inverse=True)
        cnt = torch.zeros(len(u), device=dev).index_add_(0, inv, torch.ones_like(pv))
        ps = torch.zeros(len(u), device=dev).index_add_(0, inv, pv) / cnt
        ys = torch.zeros(len(u), device=dev).index_add_(0, inv, yv) / cnt
        return ((ps - ys) ** 2).mean(), len(u)

    def step():
        xb, cb, ib = batch(size)
        x = torch.stack(xb).to(dev)
        p = forward(x)
        loss, _ = cell_loss(p, cb, ib, "mtr")
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss)

    @torch.no_grad()
    def predict(im):
        """Full-area prediction (H, W) on the 30 m grid."""
        net.eval()
        A = areas[im["a"]]
        H, W = A["cell"].shape
        x, _ = crop(im, 0, 0, max(H, W))
        x = x[:, :H, :W].to(dev)
        acc = torch.zeros(H, W, device=dev)
        cnt = torch.zeros(H, W, device=dev)
        if arch == "SeleemUNet":
            T, st = 512, 384
            rs = sorted(set(list(range(0, max(H - T, 0) + 1, st)) + [max(H - T, 0)]))
            cs = sorted(set(list(range(0, max(W - T, 0) + 1, st)) + [max(W - T, 0)]))
            for r in rs:
                for c in cs:
                    xt = x[:, r:r + T, c:c + T]
                    p = forward(xt[None])[0]
                    acc[r:r + xt.shape[1], c:c + xt.shape[2]] += p
                    cnt[r:r + xt.shape[1], c:c + xt.shape[2]] += 1
        else:
            P, st = size, size // 2
            for r in sorted(set(list(range(0, H - P + 1, st)) + [H - P])):
                strip = x[:, r:r + P, :]                                   # (C, P, W)
                pt = strip.unfold(2, P, st).permute(2, 0, 1, 3)            # (L, C, P, P)
                cols = list(range(0, W - P + 1, st))
                out = torch.cat([forward(pt[j:j + 2048]) for j in range(0, len(pt), 2048)])
                for j, c in enumerate(cols):
                    acc[r:r + P, c:c + P] += out[j]
                    cnt[r:r + P, c:c + P] += 1
        net.train()
        return (acc / cnt.clamp(min=1)).cpu().numpy()

    def cell_means(im, p):
        cl = areas[im["a"]]["cell"]
        v = cl >= 0
        n_a = len(im["y"])
        s_ = np.bincount(cl[v], weights=p[v], minlength=n_a)
        c_ = np.bincount(cl[v], minlength=n_a)
        return np.clip(s_ / np.maximum(c_, 1), 0, None)

    def full_val():
        num = den = 0.0
        ys, ps = [], []
        for im in imgs:
            m = im["mva"].numpy()
            if m.any():
                pc = cell_means(im, predict(im))
                ys.append(im["y"].numpy()[m])
                ps.append(pc[m])
        y_, p_ = np.concatenate(ys), np.concatenate(ps)
        mse = float(((p_ - y_) ** 2).mean())
        return mse, float(1 - mse / y_.var())

    net.train()
    if arch == "SeleemUNet":
        # early stopping on a fixed set of validation crops (cell-mean MSE over validation cells)
        vb = []
        for _ in range(8):
            xb, cb, ib = batch(size, "mva")
            vb.append((xb, cb, ib))
        best, bad, best_state, ep = np.inf, 0, None, 0
        for ep in range(MAXEP_S):
            tl = np.mean([step() for _ in range(EPOCH_S)])
            net.eval()
            with torch.no_grad():
                vl = np.mean([float(cell_loss(forward(torch.stack(xb).to(dev)), cb, ib, "mva")[0])
                              for xb, cb, ib in vb if xb])
            net.train()
            if vl < best - 1e-6:
                best, bad = vl, 0
                best_state = {kk: vv.detach().clone() for kk, vv in net.state_dict().items()}
            else:
                bad += 1
            if ep % 5 == 0 or bad >= PAT_S:
                log(f"  epoch {ep} train {tl:.3f} val {vl:.3f} (best {best:.3f})")
            if bad >= PAT_S:
                break
        net.load_state_dict(best_state)
        epochs = ep + 1
    else:
        epochs = cfg["epochs"]
        for ep in range(epochs):
            tl = np.mean([step() for _ in range(200)])
            if ep % 10 == 0 or ep == epochs - 1:
                log(f"  epoch {ep} train {tl:.3f}")
    val_mse, val_r2 = full_val()
    pred = np.full(len(ylog), np.nan)
    for im in tests_img:
        pc = cell_means(im, predict(im))
        m = im["mte"]
        pred[im["row_of"][m]] = np.log1p(pc[m])
    assert np.isfinite(pred[te]).all(), f"missing test predictions: {np.isnan(pred[te]).sum()}"
    mt = metrics(pred, ylog, te)
    p_ft = np.expm1(pred[te])
    row = dict(group=g, held=held, kind=kind, seed=seed, arm=arch, config=ci, cfg=str(cfg), epochs=epochs,
               n=int(te.sum()), n_fit=ntr, val_mse=round(val_mse, 5), val_r2=round(val_r2, 4),
               r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
    for thr in THRS:
        row.update(extent_scores(p_ft, yft[te], thr))
    pd.DataFrame([row]).to_csv(out, index=False)
    pd.DataFrame(dict(h3=hs[te].astype(str), area=s_area[te], event=s_event[te], y=ylog[te], pred=pred[te])).to_parquet(
        out.replace(".csv", ".parquet"), index=False)
    log(f"RESULT {row}  ({time.time()-t0:.0f}s)")
    log("UNET30_END")


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
