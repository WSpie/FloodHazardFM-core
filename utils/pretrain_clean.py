"""Clean label ablation for Flood2Vec. One factor changes between arms: the source of the
six return-period labels. Everything else is fixed:
  - recipe: from scratch, 200 epochs, lr 1e-3, 35 % clustered masking, 11 channels, GraphSAGE 4 x 128;
  - hold-out: the label loss skips every H3 L5 tile with a study-area cell or a line-3 RBFS cell;
  - label scale: log1p(depth) is z-standardised per flood type (one mean / SD for the three return periods of that
    type, computed on the supervised hexes), so every label set pushes the trunk equally hard; the order penalty
    stays valid because the transform is the same monotone map for 1in10, 1in100 and 1in500 of a type;
  - seeds 0, 1, 2 (same seed -> same masks and tile order in every arm).
Arms:  A0 masked reconstruction only (no label loss, no order loss)
       A2 ROG60 pluvial + NWMRPG fluvial (GEV flows)  src/tx_pubhaz6.npz
       A3 ROG60 pluvial + FLU2D60 fluvial             src/tx_pubhaz5.npz
Every checkpoint stores arm, label file, label layers, z parameters and the recipe; each run adds a row to
src/f2v_registry.csv.
Usage (from the project root):  python -m utils.pretrain_clean ARM SEED [epochs]
  -> src/f2v11_abl_<ARM>_s<SEED>_h128_L4.pt, src/c11_abl_<ARM>_s<SEED>_cells.npz
"""
import csv
import fcntl
import hashlib
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
from utils.pretrain import EDGES, Flood2Vec, normalize, _batch, encode, raw_channels

ORDER = ((0, 1), (1, 2), (3, 4), (4, 5))     # 1in10 <= 1in100 <= 1in500 within each flood type


def study_nodes(keys):
    """Cells of the six study areas and their row in the statewide hex table."""
    sa = pd.read_parquet("src/study_area_cells.parquet", columns=["h3_l10_id", "study_area"])
    ids = sa.h3_l10_id.to_numpy().astype("uint64")
    ksort = np.argsort(keys)
    ks = keys[ksort]
    p = np.clip(np.searchsorted(ks, ids), 0, len(ks) - 1)
    found = ks[p] == ids
    return ids, sa.study_area.to_numpy(), ksort[p], found


def held_nodes(keys):
    """Study cells plus every line-3 cell: their L5 tiles are left out of the hazard loss."""
    ids_s, area_s, _, _ = study_nodes(keys)
    ids3 = np.load("src/line3_cells.npz", allow_pickle=True)["h3"].astype("uint64")
    ids = np.concatenate([ids_s, ids3])
    area = np.concatenate([area_s, np.zeros(len(ids3), area_s.dtype)])
    ksort = np.argsort(keys)
    ks = keys[ksort]
    p = np.clip(np.searchsorted(ks, ids), 0, len(ks) - 1)
    return ids, area, ksort[p], ks[p] == ids

TABLE = "src/tx_hex11_3dep.npz"
ARMS = {"A0": None,
        "A2": "src/tx_pubhaz6.npz",
        "A3": "src/tx_pubhaz5.npz"}
SOURCES = {"src/tx_pubhaz5.npz": ["ROG60_RP10/100/500", "FLU2D60_RP10/100/500"]}
REGISTRY = "src/f2v_registry.csv"
REG_COLS = ["ckpt", "cells", "arm", "seed", "label_file", "label_sources", "z_mu", "z_sd", "recipe", "holdout",
            "epochs", "final_masked_mse", "final_label_huber", "code_sha256", "created"]


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def code_hash():
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]


def label_sources(path):
    if path is None:
        return []
    z = np.load(path, allow_pickle=True)
    if "sources" in z.files:
        return [str(s) for s in z["sources"]]
    return SOURCES.get(path, ["unknown"])


def register(row):
    new = not os.path.exists(REGISTRY)
    with open(REGISTRY, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, fieldnames=REG_COLS)
        if new or os.path.getsize(REGISTRY) == 0:
            w.writeheader()
        w.writerow(row)
        fcntl.flock(f, fcntl.LOCK_UN)


def standardise(T, SUP):
    """z per flood type over its three maps (pooled supervised hexes); returns Tz, mu[6], sd[6]."""
    mu, sd = np.zeros(6, "float32"), np.ones(6, "float32")
    for cols in ((0, 1, 2), (3, 4, 5)):
        v = np.concatenate([T[SUP[:, j], j] for j in cols])
        if v.size:
            mu[list(cols)], sd[list(cols)] = v.mean(), max(v.std(), 1e-6)
    return ((T - mu) / sd).astype("float32"), mu, sd


def pretrain_clean(arm, seed, out, epochs=200, tiles_per_batch=32, mask_frac=0.35, hidden=128, layers=4, lr=1e-3,
                   device="cuda", log_every=25):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = np.load(TABLE, allow_pickle=True)
    e = np.load(EDGES)
    lab = ARMS[arm]
    Xn, mu, sd = normalize(d["X"], d["log_mask"])
    node_start, edge_start, tile = d["node_start"], e["edge_start"], d["tile"]
    n_tiles = len(node_start) - 1
    _, _, node, found = held_nodes(d["keys"])
    held_tiles = np.unique(tile[node[found]])
    held = np.isin(tile, held_tiles)
    if lab is not None:
        fz = np.load(lab, allow_pickle=True)
        assert (fz["keys"] == d["keys"]).all(), f"{lab} and the hex table are not in the same order"
        maps = [str(m) for m in fz["maps"]]
        T = np.log1p(np.clip(fz["D"], 0, None)).astype("float32")
        SUP = fz["valid"] & ~held[:, None]
        Tz, z_mu, z_sd = standardise(T, SUP)
        log(f"{arm}: labels {lab} {label_sources(lab)}; held-out L5 tiles {len(held_tiles)}/{n_tiles}; "
            f"supervised hexes per map {SUP.sum(0).tolist()}")
        log(f"{arm}: z per type: pluvial mu {z_mu[0]:.3f} sd {z_sd[0]:.3f}, fluvial mu {z_mu[3]:.3f} sd {z_sd[3]:.3f}; "
            f"z-label SD per map {[round(float(Tz[SUP[:, j], j].std()), 3) for j in range(6)]}")
        del T
    else:
        maps, z_mu, z_sd = [], np.zeros(6, "float32"), np.ones(6, "float32")
        Tz = np.zeros((len(d["keys"]), 6), "float32")
        SUP = np.zeros((len(d["keys"]), 6), bool)
        log(f"{arm}: masked reconstruction only")

    X = torch.as_tensor(Xn).to(device)
    Tt = torch.as_tensor(Tz).to(device)
    St = torch.as_tensor(SUP).to(device)
    del Tz
    src = torch.as_tensor(e["src"]).to(device)
    dst = torch.as_tensor(e["dst"]).to(device)
    model = Flood2Vec(X.shape[1], hidden, layers, False).to(device)
    head = nn.Linear(hidden, 6).to(device)          # created in every arm so all arms draw the same random numbers
    use_lab = lab is not None
    opt = torch.optim.Adam(list(model.parameters()) + (list(head.parameters()) if use_lab else []), lr=lr)
    huber = nn.HuberLoss(delta=1.0)
    p_seed = 1.0 - (1.0 - mask_frac) ** (1.0 / 7.0)
    steps = max(1, n_tiles // tiles_per_batch)
    log(f"pretrain[{arm} s{seed}]: {X.shape[0]:,} hexes, {len(src):,} edges, {n_tiles:,} tiles, {steps} steps/epoch")

    hist = []
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(n_tiles)
        a_m = a_r = a_o = 0.0
        k = 0
        for s in range(steps):
            tiles = perm[s * tiles_per_batch:(s + 1) * tiles_per_batch]
            idx, eidx, shift, n = _batch(node_start, edge_start, tiles, device)
            xb = X[idx]
            ei = torch.stack([src[eidx] + shift, dst[eidx] + shift])
            m = torch.rand(n, device=device) < p_seed
            m = m | torch.zeros(n, dtype=torch.bool, device=device).index_put_(
                (ei[1][m[ei[0]]],), torch.ones(int(m[ei[0]].sum()), dtype=torch.bool, device=device))
            if not m.any():
                continue
            xin = torch.where(m[:, None], model.mask_token.expand(n, -1), xb)
            h, rec = model(xin, ei)
            l_mask = torch.nn.functional.mse_loss(rec[m], xb[m])
            loss = l_mask
            if use_lab:
                pred = head(h)
                sup = St[idx] & ~m[:, None]                  # only hexes whose own input was visible
                l_rp = huber(pred[sup], Tt[idx][sup]) if sup.any() else pred.sum() * 0
                vis = ~m
                l_ord = sum(torch.relu(pred[vis, a] - pred[vis, b]).mean() for a, b in ORDER) / len(ORDER)
                loss = loss + l_rp + l_ord
                a_r += float(l_rp); a_o += float(l_ord)
            opt.zero_grad()
            loss.backward()
            opt.step()
            a_m += float(l_mask); k += 1
        hist.append((a_m / max(k, 1), a_r / max(k, 1), a_o / max(k, 1)))
        if ep % log_every == 0 or ep == epochs - 1:
            log(f"  epoch {ep:4d}  masked-MSE {hist[-1][0]:.4f}  label-huber(z) {hist[-1][1]:.4f}  "
                f"order {hist[-1][2]:.5f}  {time.time() - t0:6.0f}s")

    recipe = dict(epochs=epochs, lr=lr, tiles_per_batch=tiles_per_batch, mask_frac=mask_frac, hidden=hidden,
                  layers=layers, loss="masked MSE" + (" + Huber(z log1p depth, delta 1) + order" if use_lab else ""),
                  init="scratch")
    torch.save({"state": model.state_dict(), "rp_head": head.state_dict() if use_lab else None, "hidden": hidden,
                "layers": layers, "residual": False, "channels": d["channels"], "log_mask": d["log_mask"],
                "mu": mu, "sd": sd, "hist": np.array(hist), "mask_frac": mask_frac,
                "objective": f"clean ablation {arm}", "arm": arm, "seed": seed, "label_file": lab,
                "label_sources": label_sources(lab), "maps": np.array(maps), "z_mu": z_mu, "z_sd": z_sd,
                "recipe": recipe, "holdout": "L5 tiles with study-area or line-3 cells", "held_tiles": held_tiles,
                "code_sha256": code_hash()}, out + ".part")
    os.replace(out + ".part", out)
    log(f"saved {out} after {time.time() - t0:.0f}s")
    return dict(arm=arm, seed=seed, label_file=lab or "", label_sources=" | ".join(label_sources(lab)),
                z_mu=" ".join(f"{x:.4f}" for x in z_mu[[0, 3]]), z_sd=" ".join(f"{x:.4f}" for x in z_sd[[0, 3]]),
                recipe=str(recipe), holdout="study areas and line-3 cells", epochs=epochs, final_masked_mse=round(hist[-1][0], 5),
                final_label_huber=round(hist[-1][1], 5), code_sha256=code_hash())


def cache_cells(ckpt, cache, device="cuda"):
    """Study-area cell cache in the layout lines 1-2 read (h3_l10_id, study_area, vec, raw, found)."""
    d = np.load(TABLE, allow_pickle=True)
    ids, area, node, _ = study_nodes(d["keys"])
    vec, fv = encode(ids, table=TABLE, edges=EDGES, ckpt=ckpt, device=device)
    raw, _, ch = raw_channels(ids, table=TABLE)
    live = vec[fv]
    dead = int((live.std(0) < 1e-6).sum())
    sv = np.linalg.svd(live[::50] - live[::50].mean(0), compute_uv=False)
    rank = int((sv > sv[0] * 1e-3).sum())
    log(f"encoded {fv.sum():,}/{len(ids):,} study cells; dead dims {dead}/{vec.shape[1]}, effective rank {rank}")
    c = torch.load(ckpt, weights_only=False)
    extra = {}
    if c["rp_head"] is not None:                          # how well does the trunk infer its own (z) label where unseen
        W, b = c["rp_head"]["weight"].cpu().numpy(), c["rp_head"]["bias"].cpu().numpy()
        pred = vec @ W.T + b
        fz = np.load(c["label_file"], allow_pickle=True)
        T = (np.log1p(np.clip(fz["D"][node], 0, None)) - c["z_mu"]) / c["z_sd"]
        V = fz["valid"][node] & fv[:, None]
        for j, mname in enumerate(c["maps"]):
            ok = V[:, j]
            if ok.sum() > 100 and T[ok, j].var() > 1e-9:
                r2 = 1 - ((pred[ok, j] - T[ok, j]) ** 2).sum() / ((T[ok, j] - T[ok, j].mean()) ** 2).sum()
                log(f"  own-label transfer to the (never labelled) study areas {mname:15s} R2 {r2:+.3f}")
        extra["rp_pred"] = pred.astype("float32")
    np.savez(cache + ".part.npz", h3_l10_id=ids, study_area=area, vec=vec, raw=raw, found=fv, channels=np.array(ch),
             **extra)
    os.replace(cache + ".part.npz", cache)
    log(f"saved {cache}")


if __name__ == "__main__":
    os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
    arm, seed = sys.argv[1], int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    tag = f"abl_{arm}_s{seed}" if epochs == 200 else f"ablsmoke_{arm}_s{seed}"
    ckpt, cache = f"src/f2v11_{tag}_h128_L4.pt", f"src/c11_{tag}_cells.npz"
    if os.path.exists(ckpt) and os.path.exists(cache):
        log(f"{ckpt} and {cache} exist, nothing to do; PRETRAIN_CLEAN_END {tag}")
        sys.exit(0)
    assert ARMS[arm] is None or os.path.exists(ARMS[arm]), f"label file {ARMS[arm]} missing"
    if not os.path.exists(ckpt):
        log(f"pretraining {ckpt} (arm {arm}, seed {seed}, {epochs} epochs)")
        row = pretrain_clean(arm, seed, ckpt, epochs=epochs, log_every=25 if epochs == 200 else 1)
        torch.cuda.empty_cache()
        cache_cells(ckpt, cache)
        if epochs == 200:
            register(dict(row, ckpt=ckpt, cells=cache, created=time.strftime("%Y-%m-%d %H:%M")))
    else:
        cache_cells(ckpt, cache)
    log(f"PRETRAIN_CLEAN_END {tag}")
