"""Statewide self-supervised pretraining (Flood2Vec, route A: scalar hex tokens).

One token per H3 L10 hex carrying nine aggregated terrain channels. The trunk is a GraphSAGE
that reconstructs masked hexes from their neighbours, so what it learns is spatial context:
XGBoost only ever sees a cell's own features, the trunk sees neighbours of neighbours.
Patch tokens are not used because the statewide DEM is quantized to whole metres
(see docs/fm_token_design.md section 0 and img/macro/patch_variance_check.csv).

Pipeline: build_hex_table -> build_tile_edges -> pretrain -> encode.
Tiles are H3 L5 parents (7^5 = 16,807 children each), which give a natural contiguous
partition for Cluster-GCN style batching.
"""
import time

import h3
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv

H3L10_DIR = "/path/to/TX_features/H3L10/"
# statewide layer -> (file, column). LC is skipped on purpose: a mean of land-cover class
# codes is meaningless, the multiband version would be needed instead.
CHANNELS = {
    "elevation":    ("TX_Elevation_H3_L10.parquet", "Elevation_mean"),
    "hand":         ("TX_HAND_H3_L10.parquet", "HAND_mean"),
    "twi":          ("TX_TWI_H3_L10.parquet", "TWI_mean"),
    "d2coast":      ("TX_D2Coast_H3_L10.parquet", "D2Coast_mean"),
    "d2stream_so0": ("TX_D2Stream_so0_H3_L10.parquet", "D2Stream_so0_mean"),
    "d2stream_so4": ("TX_D2Stream_so4_H3_L10.parquet", "D2Stream_so4_mean"),
    "imp":          ("TX_IMP_2023_H3_L10.parquet", "IMP_2023_mean"),
    "rd500":        ("TX_RD500_H3_L10.parquet", "RD500_mean"),
    "bd":           ("TX_BD_H3_L10.parquet", "BD_mean"),
}
LOG_CHANNELS = ["elevation", "hand", "d2coast", "d2stream_so0", "imp", "rd500", "bd"]
ZERO_FILL = ["bd"]  # absent from the layer means no buildings, not unknown
# The statewide H3 aggregation averaged nodata (-9999) pixels into the mean, so hexes that only
# partly overlap a layer come out as physical nonsense (elevation down to -10,000 m). Statewide
# that is 0.02% of hexes, but they sit on the coast, which is exactly where the study areas are.
# Anything outside these ranges is treated as missing and refilled.
VALID = {"elevation": (-50.0, 3000.0), "hand": (-0.5, 2000.0), "twi": (-50.0, 60.0),
         "d2coast": (0.0, 1.2e6), "d2stream_so0": (0.0, 5e5), "d2stream_so4": (0.0, 5e5),
         "imp": (0.0, 100.0), "rd500": (0.0, 1e4), "bd": (0.0, 50.0)}
FILL_RES = (8, 6)  # fill a gap with its H3 L8 parent mean, then L6, then the statewide median
TILE_RES = 5
TABLE = "src/tx_hex.npz"
EDGES = "src/tx_hex_edges.npz"
CKPT = "src/flood2vec.pt"


def _hex_to_uint64(s):
    # the statewide parquets store H3 ids as 15-char hex strings, plus one bogus '0' row
    # (the out-of-grid pixel tally) that has to go
    ok = np.array([len(x) == 15 for x in s])
    return np.array([int(x, 16) for x in s[ok]], dtype="uint64"), ok


def build_hex_table(out=TABLE, channels=CHANNELS, verbose=True):
    # merge the nine statewide layers into one hex table, keyed by uint64 H3 id sorted by tile
    import pandas as pd
    names = list(channels)
    f, col = channels[names[0]]
    t = time.time()
    base = pd.read_parquet(H3L10_DIR + f, columns=["h3_l10", col])
    keys, ok = _hex_to_uint64(base.h3_l10.to_numpy())
    X = np.full((len(keys), len(names)), np.nan, "float32")
    X[:, 0] = base[col].to_numpy()[ok]
    order = np.argsort(keys)
    keys, X = keys[order], X[order]
    if verbose:
        print(f"base {names[0]}: {len(keys):,} hexes ({time.time()-t:.0f}s)", flush=True)

    for j, name in enumerate(names[1:], start=1):
        f, col = channels[name]
        t = time.time()
        o = pd.read_parquet(H3L10_DIR + f, columns=["h3_l10", col])
        k2, ok2 = _hex_to_uint64(o.h3_l10.to_numpy())
        p = np.clip(np.searchsorted(keys, k2), 0, len(keys) - 1)
        hit = keys[p] == k2
        X[p[hit], j] = o[col].to_numpy()[ok2][hit]
        if verbose:
            print(f"  + {name:13s} {time.time()-t:5.1f}s  present {100*np.isfinite(X[:, j]).mean():5.1f}%",
                  flush=True)

    for j, name in enumerate(names):  # nodata-contaminated means are not data
        lo, hi = VALID[name]
        X[(X[:, j] < lo) | (X[:, j] > hi), j] = np.nan
    for name in ZERO_FILL:
        if name not in names:   # channel left out of this build
            continue
        j = names.index(name)
        X[~np.isfinite(X[:, j]), j] = 0.0

    t = time.time()
    parents = {}
    for res in (TILE_RES,) + FILL_RES:
        p = np.array([h3.str_to_int(h3.cell_to_parent(h3.int_to_str(int(k)), res)) for k in keys],
                     dtype="uint64")
        parents[res] = np.unique(p, return_inverse=True)[1]
    if verbose:
        print(f"H3 parents at L{(TILE_RES,) + FILL_RES}: {time.time()-t:.0f}s", flush=True)

    for res in FILL_RES:  # local fill: a gap takes the mean of its parent cell, coarsening if needed
        g = parents[res]
        for j in range(X.shape[1]):
            miss = ~np.isfinite(X[:, j])
            if not miss.any():
                continue
            ok = ~miss
            s = np.bincount(g[ok], weights=X[ok, j], minlength=g.max() + 1)
            c = np.bincount(g[ok], minlength=g.max() + 1)
            mean = np.divide(s, c, out=np.full_like(s, np.nan), where=c > 0)
            X[miss, j] = mean[g[miss]]
            if verbose:
                print(f"  fill {names[j]:13s} L{res}: {miss.sum():>9,} gaps -> "
                      f"{int(np.isnan(X[:, j]).sum()):,} left", flush=True)
    med = np.nanmedian(X, axis=0)
    miss = ~np.isfinite(X)
    X[miss] = np.take(med, np.where(miss)[1])

    t = time.time()
    tile = parents[TILE_RES]
    perm = np.argsort(tile, kind="stable")  # group nodes by tile so each tile is a contiguous range
    keys, X, tile = keys[perm], X[perm], tile[perm].astype("int32")
    counts = np.bincount(tile)
    node_start = np.concatenate([[0], np.cumsum(counts)]).astype("int64")
    if verbose:
        print(f"tiles: {len(counts):,} L{TILE_RES} parents, median {int(np.median(counts)):,} hexes "
              f"({time.time()-t:.0f}s)", flush=True)

    np.savez(out, keys=keys, X=X, tile=tile, node_start=node_start,
             channels=np.array(names), log_mask=np.array([n in LOG_CHANNELS for n in names]))
    if verbose:
        print(f"saved {out}: {X.shape[0]:,} x {X.shape[1]}", flush=True)
    return out


def build_tile_edges(table=TABLE, out=EDGES, chunk=2_000_000, verbose=True):
    # six-neighbour edges, keeping only the intra-tile ones so a tile is a self-contained subgraph
    d = np.load(table, allow_pickle=True)
    keys, tile = d["keys"], d["tile"]
    ksort = np.argsort(keys)          # keys are tile-ordered, so lookups need their own index
    ks = keys[ksort]
    src_all, dst_all, dropped = [], [], 0
    t0 = time.time()
    for s in range(0, len(keys), chunk):
        e = min(s + chunk, len(keys))
        cells = keys[s:e]
        nb = [h3.grid_disk(h3.int_to_str(int(c)), 1) for c in cells]
        cnt = np.fromiter((len(x) for x in nb), "int64", count=len(nb))
        src = np.repeat(np.arange(s, e), cnt)
        dst_h3 = np.fromiter((h3.str_to_int(v) for x in nb for v in x), "uint64", count=int(cnt.sum()))
        p = np.clip(np.searchsorted(ks, dst_h3), 0, len(ks) - 1)
        inside = ks[p] == dst_h3
        src, dst = src[inside], ksort[p[inside]]
        keep = src != dst
        src, dst = src[keep], dst[keep]
        same = tile[src] == tile[dst]
        dropped += int((~same).sum())
        src_all.append(src[same].astype("int64"))
        dst_all.append(dst[same].astype("int64"))
        if verbose:
            print(f"  edges {e:>11,}/{len(keys):,}  {time.time()-t0:5.0f}s", flush=True)
    src = np.concatenate(src_all)
    dst = np.concatenate(dst_all)

    o = np.argsort(tile[src], kind="stable")  # sort edges by tile so each tile is a contiguous slice
    src, dst = src[o], dst[o]
    ecount = np.bincount(tile[src], minlength=len(d["node_start"]) - 1)
    edge_start = np.concatenate([[0], np.cumsum(ecount)]).astype("int64")
    np.savez(out, src=src, dst=dst, edge_start=edge_start)
    if verbose:
        print(f"saved {out}: {len(src):,} intra-tile edges, dropped {dropped:,} crossing tiles "
              f"({100*dropped/(len(src)+dropped):.1f}%)", flush=True)
    return out


def normalize(X, log_mask):
    # signed log1p on the long-tailed channels, then z-score with statewide stats (frozen constants)
    X = X.astype("float32").copy()
    X[:, log_mask] = np.sign(X[:, log_mask]) * np.log1p(np.abs(X[:, log_mask]))
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


class Flood2Vec(nn.Module):
    # GraphSAGE trunk plus a linear decoder used only during pretraining.
    # residual=True adds a skip around every layer after the first, which is what lets the trunk
    # go deeper than ~4 layers without the node vectors collapsing onto each other (oversmoothing).
    def __init__(self, in_dim, hidden=64, layers=4, residual=False):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(in_dim if k == 0 else hidden, hidden) for k in range(layers)])
        self.decoder = nn.Linear(hidden, in_dim)
        self.mask_token = nn.Parameter(torch.zeros(in_dim))
        self.residual = residual

    def trunk(self, x, edge_index):
        for k, c in enumerate(self.convs):
            h = torch.relu(c(x, edge_index))
            x = x + h if (self.residual and k > 0) else h
        return x

    def forward(self, x, edge_index):
        h = self.trunk(x, edge_index)
        return h, self.decoder(h)


def _batch(nodes_start, edge_start, tiles, dev):
    # gather a batch of tiles: global node indices, and edges remapped to batch-local indices
    sizes = (nodes_start[tiles + 1] - nodes_start[tiles]).astype("int64")
    off = np.concatenate([[0], np.cumsum(sizes)])
    idx = np.concatenate([np.arange(nodes_start[t], nodes_start[t + 1]) for t in tiles])
    ecnt = (edge_start[tiles + 1] - edge_start[tiles]).astype("int64")
    eidx = np.concatenate([np.arange(edge_start[t], edge_start[t + 1]) for t in tiles])
    # every edge of tile t stays inside tile t, so both endpoints shift by the same amount
    shift = np.repeat(off[:-1] - nodes_start[tiles], ecnt)
    return (torch.as_tensor(idx).to(dev), torch.as_tensor(eidx).to(dev),
            torch.as_tensor(shift).to(dev), int(off[-1]))


def pretrain(table=TABLE, edges=EDGES, out=CKPT, epochs=200, tiles_per_batch=32, mask_frac=0.35,
             hidden=64, layers=4, lr=1e-3, device="cuda", seed=0, log_every=10, verbose=True,
             residual=False):
    # masked hex modelling: hide a block of hexes, rebuild their channels from the neighbourhood
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = np.load(table, allow_pickle=True)
    e = np.load(edges)
    Xn, mu, sd = normalize(d["X"], d["log_mask"])
    node_start, edge_start = d["node_start"], e["edge_start"]
    n_tiles = len(node_start) - 1

    X = torch.as_tensor(Xn).to(device)
    src = torch.as_tensor(e["src"]).to(device)
    dst = torch.as_tensor(e["dst"]).to(device)
    model = Flood2Vec(X.shape[1], hidden, layers, residual).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # a seed hex plus its six neighbours get masked together, so p_seed hits mask_frac after one hop
    p_seed = 1.0 - (1.0 - mask_frac) ** (1.0 / 7.0)
    steps = max(1, n_tiles // tiles_per_batch)
    if verbose:
        print(f"pretrain: {X.shape[0]:,} hexes, {len(src):,} edges, {n_tiles:,} tiles, "
              f"{steps} steps/epoch, p_seed={p_seed:.3f}", flush=True)

    hist = []
    t0 = time.time()
    for ep in range(epochs):
        perm = rng.permutation(n_tiles)
        tot, seen = 0.0, 0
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
            _, rec = model(xin, ei)
            loss = torch.nn.functional.mse_loss(rec[m], xb[m])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * int(m.sum()); seen += int(m.sum())
        hist.append(tot / max(seen, 1))
        if verbose and (ep % log_every == 0 or ep == epochs - 1):
            print(f"  epoch {ep:4d}  masked-MSE {hist[-1]:.4f}  {time.time()-t0:6.0f}s", flush=True)

    torch.save({"state": model.state_dict(), "hidden": hidden, "layers": layers,
                "residual": residual, "channels": d["channels"], "log_mask": d["log_mask"],
                "mu": mu, "sd": sd, "hist": np.array(hist), "mask_frac": mask_frac}, out)
    if verbose:
        print(f"saved {out} after {time.time()-t0:.0f}s", flush=True)
    return out, hist


def interp_baseline(table=TABLE, edges=EDGES, batches=80, tiles_per_batch=32, mask_frac=0.35,
                    device="cuda", seed=0):
    # the floor the trunk has to beat: fill a masked hex with the mean of its unmasked neighbours.
    # Features are z-scored, so predicting the statewide mean scores 1.0.
    rng = np.random.default_rng(seed)
    d = np.load(table, allow_pickle=True)
    e = np.load(edges)
    Xn, _, _ = normalize(d["X"], d["log_mask"])
    X = torch.as_tensor(Xn).to(device)
    src = torch.as_tensor(e["src"]).to(device)
    dst = torch.as_tensor(e["dst"]).to(device)
    node_start, edge_start = d["node_start"], e["edge_start"]
    n_tiles = len(node_start) - 1
    p_seed = 1.0 - (1.0 - mask_frac) ** (1.0 / 7.0)
    perm = rng.permutation(n_tiles)
    tot_i = tot_m = seen = 0.0
    for s in range(batches):
        tiles = perm[s * tiles_per_batch:(s + 1) * tiles_per_batch]
        idx, eidx, shift, n = _batch(node_start, edge_start, tiles, device)
        xb = X[idx]
        ei = torch.stack([src[eidx] + shift, dst[eidx] + shift])
        m = torch.rand(n, device=device) < p_seed
        hit = m[ei[0]]
        m = m | torch.zeros(n, dtype=torch.bool, device=device).index_put_(
            (ei[1][hit],), torch.ones(int(hit.sum()), dtype=torch.bool, device=device))
        keep = ~m[ei[0]]                        # messages from unmasked neighbours only
        num = torch.zeros_like(xb).index_add_(0, ei[1][keep], xb[ei[0]][keep])
        den = torch.zeros(n, device=device).index_add_(
            0, ei[1][keep], torch.ones(int(keep.sum()), device=device))
        pred = num / den.clamp(min=1)[:, None]  # no unmasked neighbour -> 0, the channel mean
        tot_i += float(((pred[m] - xb[m]) ** 2).mean()) * int(m.sum())
        tot_m += float((xb[m] ** 2).mean()) * int(m.sum())
        seen += int(m.sum())
    return {"neighbor_mean_mse": tot_i / seen, "global_mean_mse": tot_m / seen,
            "masked_hexes": int(seen)}


def raw_channels(h3_ids, table=TABLE):
    # the trunk's own input channels for a set of hexes, so the F2 baseline can be given exactly
    # the same information the trunk saw (otherwise the trunk wins just by having an extra column)
    d = np.load(table, allow_pickle=True)
    keys = d["keys"]
    ksort = np.argsort(keys); ks = keys[ksort]
    want = np.asarray([int(k) for k in h3_ids], dtype="uint64")
    p = np.clip(np.searchsorted(ks, want), 0, len(ks) - 1)
    found = ks[p] == want
    out = np.full((len(want), d["X"].shape[1]), np.nan, "float32")
    out[found] = d["X"][ksort[p[found]]]
    return out, found, list(d["channels"])


def encode(h3_ids, table=TABLE, edges=EDGES, ckpt=CKPT, tiles_per_batch=32, device="cuda"):
    # frozen-trunk inference: return one Flood2Vec row per requested hex, in the given order.
    # Runs inside the statewide tiles so each hex keeps the neighbourhood the trunk was trained on.
    d = np.load(table, allow_pickle=True)
    e = np.load(edges)
    c = torch.load(ckpt, weights_only=False)
    Xn = ((np.sign(d["X"]) * np.log1p(np.abs(d["X"]))) * d["log_mask"]
          + d["X"] * ~d["log_mask"] - c["mu"]) / c["sd"]
    X = torch.as_tensor(Xn.astype("float32")).to(device)
    src = torch.as_tensor(e["src"]).to(device)
    dst = torch.as_tensor(e["dst"]).to(device)
    model = Flood2Vec(X.shape[1], c["hidden"], c["layers"], bool(c.get("residual", False))).to(device)
    model.load_state_dict(c["state"]); model.eval()

    keys, tile = d["keys"], d["tile"]
    ksort = np.argsort(keys); ks = keys[ksort]
    want = np.asarray([int(k) for k in h3_ids], dtype="uint64")
    p = np.clip(np.searchsorted(ks, want), 0, len(ks) - 1)
    found = ks[p] == want
    node = ksort[p]                                    # node index of each requested hex
    out = np.full((len(want), c["hidden"]), np.nan, "float32")
    todo = np.unique(tile[node[found]])
    with torch.no_grad():
        for s in range(0, len(todo), tiles_per_batch):
            tiles = todo[s:s + tiles_per_batch]
            idx, eidx, shift, n = _batch(d["node_start"], e["edge_start"], tiles, device)
            ei = torch.stack([src[eidx] + shift, dst[eidx] + shift])
            h = model.trunk(X[idx], ei).cpu().numpy()
            local = {int(g): i for i, g in enumerate(idx.cpu().numpy())}
            sel = found & np.isin(tile[node], tiles)
            rows = np.where(sel)[0]
            out[rows] = h[[local[int(g)] for g in node[rows]]]
    return out, found
