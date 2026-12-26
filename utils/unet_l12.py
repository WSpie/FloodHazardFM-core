"""U-Net baselines for lines 1-2, under the storm4 / newproto split (same pool, same held storms,
Harvey never trained, split seeds 0-2), scored on the same test rows as utils/base_rf.py.
H3 L10 cells are rasterised to a PIX m grid in EPSG:3083 (each pixel takes the values of the cell that contains its
centre); a cell's prediction is the mean over its pixels.
  SeleemUNet: Seleem et al. 2023 NHESS: depth 4, 32->512 filters, BN + LeakyReLU, dropout 0.5, average pooling, MSE on
              depth, Adam 1e-3, batch 10, 256 x 256 tiles, early stopping patience 5 (on the newproto validation cells).
              Inputs: 13 raw channels + rain3 as image channels.
  ZiyaUNet:   Ziya et al. 2026 EMS: depth 6, 32 x 32 patches, rainfall scalars through Dense(256) joined at the
              bottleneck, Adam 1e-4, MSE, batch 16, 50 epochs (epoch = EPOCH_Z steps of random patches).
              Inputs: 13 raw channels; rain = patch mean of rain3 (total, peak, duration).
Target = depth in ft (both papers regress depth); extent for line 1 = predicted depth > 0.5 ft.
Usage: python -m utils.unet_l12 <SeleemUNet|ZiyaUNet> <group> <test index> <seed>
Output: img/baselines/unet/<arch>_g<g>_t<k>_s<seed>.csv (+ .parquet with test-row predictions)"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from utils.base_rf import THRS, extent_scores

PIX = 60.0
OUTD = "img/baselines/unet"
EPOCH_S, MAXEP_S, PAT_S = 50, 60, 5
EPOCH_Z, EP_Z = 200, 50
if os.environ.get("UNET_SMOKE"):
    OUTD, MAXEP_S, EP_Z = "logs/base_smoke/unet", 2, 2
torch.set_num_threads(2)


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(0.01),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.LeakyReLU(0.01))


class UNet(nn.Module):
    def __init__(self, cin, widths, rain=False, drop=0.0):
        super().__init__()
        self.enc = nn.ModuleList()
        prev = cin
        for w in widths[:-1]:
            self.enc.append(cbr(prev, w))
            prev = w
        self.pool = nn.AvgPool2d(2)
        self.mid = cbr(prev, widths[-1])
        self.drop = nn.Dropout2d(drop)
        self.rain = nn.Sequential(nn.Linear(3, 256), nn.ReLU()) if rain else None
        prev = widths[-1] + (256 if rain else 0)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(nn.ConvTranspose2d(prev, w, 2, stride=2))
            self.dec.append(cbr(2 * w, w))
            prev = w
        self.out = nn.Conv2d(prev, 1, 1)

    def forward(self, x, r=None):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = self.pool(x)
        x = self.drop(self.mid(x))
        if self.rain is not None:
            x = torch.cat([x, self.rain(r)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])], 1)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = d(torch.cat([u(x), s], 1))
        return self.out(x)[:, 0]


def area_grid(ids, lat, lng):
    import h3.api.basic_int as h3
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3083", always_xy=True).transform(lng, lat)
    x0, y1 = x.min() - 300, y.max() + 300
    W = int((x.max() + 300 - x0) / PIX) + 1
    H = int((y1 - (y.min() - 300)) / PIX) + 1
    W, H = ((W + 31) // 32) * 32, ((H + 31) // 32) * 32
    rr, cc = np.mgrid[0:H, 0:W]
    lo, la = Transformer.from_crs("EPSG:3083", "EPSG:4326", always_xy=True).transform(
        x0 + (cc.ravel() + 0.5) * PIX, y1 - (rr.ravel() + 0.5) * PIX)
    cid = np.fromiter((h3.latlng_to_cell(a, b, 10) for a, b in zip(la, lo)), "uint64", count=len(la))
    order = np.argsort(ids)
    p = np.clip(np.searchsorted(ids[order], cid), 0, len(ids) - 1)
    cell = np.where(ids[order][p] == cid, order[p], -1)
    miss = np.setdiff1d(np.arange(len(ids)), cell[cell >= 0])
    if len(miss):                                   # cells with no pixel centre: give them their centroid pixel
        cc_ = ((x[miss] - x0) / PIX).astype(int)
        rr_ = ((y1 - y[miss]) / PIX).astype(int)
        cell[rr_ * W + cc_] = miss
    return cell.reshape(H, W), len(miss)


def main(arch, g, k, seed):
    from utils.f2duel import cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.models import metrics
    from utils.newproto import EXTREME, GROUPS, PAIRS, held_list, load_inputs, split
    os.makedirs(OUTD, exist_ok=True)
    out = f"{OUTD}/{arch}_g{g}_t{k}_s{seed}.csv"
    assert not os.path.exists(out), out
    try:                                            # second queue (run_unet2.sh) may already have taken this job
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
    base, _ = load_inputs(blocks, sa)
    idx = cell_rows(blocks, sa)
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
    hs = np.asarray(c11["h3_l10_id"])[idx].astype(str)
    import h3.api.basic_int as h3
    rain3 = feature_matrix(blocks, np.ones(len(ylog), bool), cols=("rain3",))[:, -3:]
    X = np.column_stack([base["C raw_new13"], rain3]).astype("float32")
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    held, held_events, kind = tests[k]
    tr, va, te = split(blocks, group, held_events, seed)
    mu, sd = X[tr].mean(0), X[tr].std(0)
    X = (X - mu) / np.where(sd == 0, 1, sd)
    s_area, s_event = np.asarray(blocks["s_area"]), np.asarray(blocks["s_event"]).astype(str)
    # blocks: contiguous (area, event) runs
    starts = np.r_[0, np.where((s_area[1:] != s_area[:-1]) | (s_event[1:] != s_event[:-1]))[0] + 1]
    grids, imgs, tests_img = {}, [], []
    ends = np.r_[starts[1:], len(s_area)]
    for s, e_ in zip(starts, ends):
        a = int(s_area[s])
        if a not in group:
            continue
        m = int(e_ - s)
        rows = np.arange(s, s + m)
        if not (tr[rows].any() or va[rows].any() or te[rows].any()):
            continue
        if a not in grids:
            ids = np.array([int(v) if v.isdigit() else h3.str_to_int(v) for v in hs[rows]], "uint64")
            grids[a] = area_grid(ids, blocks["lat"][rows], blocks["lng"][rows])
            log(f"area {a}: grid {grids[a][0].shape}, cells without a pixel centre {grids[a][1]}")
        cell = grids[a][0]
        v = cell >= 0
        r = np.where(v, s + np.maximum(cell, 0), 0)
        img = dict(X=np.where(v[None], X[r].transpose(2, 0, 1), 0).astype("float32"), y=yft[r].astype("float32"),
                   mtr=v & tr[r], mva=v & va[r], cell=cell, rows=rows, s=s)
        if te[rows].any():
            tests_img.append(img)
        elif img["mtr"].any() or img["mva"].any():
            imgs.append(img)
    ntr = sum(int(i["mtr"].sum()) for i in imgs)
    log(f"{arch} g{g} test {k} ({held}, {kind}) seed {seed}: {len(imgs)} training images, {ntr:,} training pixels, "
        f"{len(tests_img)} test images; prep {time.time()-t0:.0f}s")
    dev = "cuda"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if arch == "SeleemUNet":
        net, size, bs, lr, cin = UNet(16, [32, 64, 128, 256, 512], drop=0.5), 256, 10, 1e-3, 16
    else:
        net, size, bs, lr, cin = UNet(13, [16, 32, 64, 128, 256, 512], rain=True), 32, 16, 1e-4, 13
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    wts = np.array([i["mtr"].sum() for i in imgs], float)
    wts /= wts.sum()

    def batch():
        xb, yb, mb = [], [], []
        while len(xb) < bs:
            im = imgs[rng.choice(len(imgs), p=wts)]
            H, W = im["y"].shape
            r0, c0 = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
            m = im["mtr"][r0:r0 + size, c0:c0 + size]
            if m.mean() < 0.05:
                continue
            xb.append(im["X"][:, r0:r0 + size, c0:c0 + size])
            yb.append(im["y"][r0:r0 + size, c0:c0 + size])
            mb.append(m)
        return [torch.from_numpy(np.stack(a)).to(dev) for a in (xb, yb, mb)]

    def rain_of(x):                                  # patch mean of the rain3 channels (13:16) over valid pixels
        return x[:, 13:16].mean((2, 3))

    @torch.no_grad()
    def predict(im):
        net.eval()
        x = torch.from_numpy(im["X"]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if arch == "SeleemUNet":
                p = net(x[None]).float()[0]
            else:
                C, H, W = x.shape
                acc = torch.zeros(H, W, device=dev)
                cnt = torch.zeros(H, W, device=dev)
                pos = [(r, c) for r in range(0, H - 31, 16) for c in range(0, W - 31, 16)]
                for j in range(0, len(pos), 1024):
                    pp = pos[j:j + 1024]
                    xb = torch.stack([x[:, r:r + 32, c:c + 32] for r, c in pp])
                    pr = net(xb[:, :13], rain_of(xb)).float()
                    for (r, c), q in zip(pp, pr):
                        acc[r:r + 32, c:c + 32] += q
                        cnt[r:r + 32, c:c + 32] += 1
                p = acc / cnt.clamp(min=1)
        net.train()
        return p.cpu().numpy()

    def step():
        xb, yb, mb = batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(xb[:, :cin], rain_of(xb)) if arch == "ZiyaUNet" else net(xb)
        loss = ((p.float() - yb) ** 2)[mb].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        return float(loss)

    net.train()
    if arch == "SeleemUNet":
        best, bad, best_state = np.inf, 0, None
        for ep in range(MAXEP_S):
            tl = np.mean([step() for _ in range(EPOCH_S)])
            num = den = 0.0
            for im in imgs:
                if im["mva"].any():
                    p = predict(im)
                    num += float(((p - im["y"])[im["mva"]] ** 2).sum())
                    den += im["mva"].sum()
            vl = num / max(den, 1)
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
    else:
        for ep in range(EP_Z):
            tl = np.mean([step() for _ in range(EPOCH_Z)])
            if ep % 10 == 0 or ep == EP_Z - 1:
                log(f"  epoch {ep} train {tl:.3f}")
    pred = np.full(len(ylog), np.nan)
    for im in tests_img:
        p = predict(im)
        cell = im["cell"]
        v = cell >= 0
        n_c = len(im["rows"])
        s_ = np.bincount(cell[v], weights=p[v], minlength=n_c)
        c_ = np.bincount(cell[v], minlength=n_c)
        pc = np.clip(s_ / np.maximum(c_, 1), 0, None)
        rows = im["rows"]
        m = te[rows]
        pred[rows[m]] = np.log1p(pc[m])
    assert np.isfinite(pred[te]).all(), "missing test predictions"
    mt = metrics(pred, ylog, te)
    p_ft = np.expm1(pred[te])
    row = dict(group=g, held=held, kind=kind, seed=seed, arm=arch, n=int(te.sum()), n_fit=ntr,
               r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
    for thr in THRS:
        row.update(extent_scores(p_ft, yft[te], thr))
    pd.DataFrame([row]).to_csv(out, index=False)
    pd.DataFrame(dict(h3=hs[te], area=s_area[te], event=s_event[te], y=ylog[te], pred=pred[te])).to_parquet(
        out.replace(".csv", ".parquet"), index=False)
    log(f"RESULT {row}  ({time.time()-t0:.0f}s)")
    log("UNET_END")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
