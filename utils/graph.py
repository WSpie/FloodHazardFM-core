"""Build the H3 graph for one study area: nodes, normalized static features, six-neighbor edges, downslope edge features."""
import numpy as np
import h3

# storms (target columns) and the eight static node features
EVENTS = ["Harvey 2017", "Imelda 2019", "Ike 2008", "Beta 2020"]
FEATURES = ["d2coast", "d2stream_so0", "d2stream_so4", "elevation", "hand", "imp", "twi", "rd500"]
# long-tailed ones get log1p before standardize; the rest are standardized only
LOG_FEATURES = ["d2coast", "d2stream_so0", "elevation", "hand", "imp", "rd500"]


def normalize_features(df, features=FEATURES, log_features=LOG_FEATURES):
    # log1p the long-tailed features, then z-score every feature; return X and the per-feature mean/std
    # signed log1p: same as log1p for x >= 0, and safe for below-sea-level elevation (negative values)
    X = df[features].to_numpy(dtype="float64").copy()
    log_mask = np.array([f in log_features for f in features])
    X[:, log_mask] = np.sign(X[:, log_mask]) * np.log1p(np.abs(X[:, log_mask]))
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0  # guard a constant feature
    X = (X - mean) / std
    stats = {"features": list(features), "log_features": list(log_features), "mean": mean, "std": std}
    return X.astype("float32"), stats


def build_edges(h3_ids):
    # H3 six-neighbor edges, both directions; returns edge_index (2, E) and the h3_id -> row index map
    idx = {int(c): i for i, c in enumerate(h3_ids)}
    src, dst = [], []
    for c in h3_ids:
        i = idx[int(c)]
        for nb in h3.grid_disk(h3.int_to_str(int(c)), 1):  # the cell plus its 6 neighbors
            j = idx.get(h3.str_to_int(nb))
            if j is not None and j != i:  # keep neighbors that are inside this study area
                src.append(i)
                dst.append(j)
    return np.array([src, dst], dtype="int64"), idx


def edge_slopes(edge_index, df, cols=("elevation", "hand")):
    # per directed edge: value[dst] - value[src], scaled by std only so it stays antisymmetric (downhill one way, uphill the other)
    attrs = []
    for col in cols:
        v = df[col].to_numpy(dtype="float64")
        d = v[edge_index[1]] - v[edge_index[0]]
        s = d.std()
        attrs.append(d / (s if s > 0 else 1.0))
    return np.stack(attrs, axis=1).astype("float32")


def build_graph(sa, study_area=1, events=None):
    # assemble one study area into plain arrays: x, edge_index, edge_attr, y=log1p(depth), dry mask
    # events: storm columns for this area (default the 4 main-area storms)
    events = list(events) if events is not None else EVENTS
    g = sa[sa["study_area"] == study_area].reset_index(drop=True)
    h3_ids = g["h3_l10_id"].to_numpy()
    x, stats = normalize_features(g)
    edge_index, _ = build_edges(h3_ids)
    edge_attr = edge_slopes(edge_index, g)
    depth = g[events].to_numpy(dtype="float32")
    return {
        "x": x,                       # (N, 8) normalized static features
        "edge_index": edge_index,     # (2, E) both directions
        "edge_attr": edge_attr,       # (E, 2) standardized elevation / HAND drop
        "y": np.log1p(depth),         # (N, 4) target in log space, one column per storm
        "dry_mask": (depth == 0),     # (N, 4) True where the cell was dry
        "h3_ids": h3_ids,             # (N,) original H3 ids, for mapping back / plotting
        "events": events,
        "feature_stats": stats,       # mean/std (post-log) so the same scaler can be reused elsewhere
    }


def sanity_check(graph):
    # quick checks: counts, degree, isolated nodes, every edge has its reverse, no NaNs
    x, ei, ea = graph["x"], graph["edge_index"], graph["edge_attr"]
    n = x.shape[0]
    deg = np.bincount(ei[0], minlength=n)
    edges = set(map(tuple, ei.T.tolist()))
    missing_rev = sum(1 for i, j in edges if (j, i) not in edges)
    print(f"nodes: {n:,} | edges: {ei.shape[1]:,} | mean degree: {deg.mean():.2f} | max degree: {int(deg.max())}")
    print(f"isolated nodes: {int((deg == 0).sum())} (want 0)")
    print(f"edges missing their reverse: {missing_rev} (want 0)")
    print(f"feature NaNs: {int(np.isnan(x).sum())} | edge_attr NaNs: {int(np.isnan(ea).sum())} (want 0)")
    print(f"x: {x.shape} | edge_attr: {ea.shape} | y: {graph['y'].shape}")


def feature_values(graph, name):
    # invert the normalization to get a feature back in its real units (undo z-score, then undo log1p if it was logged)
    s = graph["feature_stats"]
    j = s["features"].index(name)
    col = graph["x"][:, j].astype("float64") * s["std"][j] + s["mean"][j]
    if name in s["log_features"]:
        col = np.sign(col) * np.expm1(np.abs(col))
    return col


def node_coords(graph):
    # lat / lng of every node, recovered from its H3 id
    ll = [h3.cell_to_latlng(h3.int_to_str(int(c))) for c in graph["h3_ids"]]
    ll = np.array(ll)
    return ll[:, 0], ll[:, 1]  # lat, lng


def verify_graph(graph, sample=50000):
    # deeper checks: one connected block, and every edge really joins H3 neighbors (grid distance 1)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ei = graph["edge_index"]
    n = graph["x"].shape[0]
    A = coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))
    ncomp, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels)
    # check a stride sample of edges: H3 grid distance must be exactly 1
    ids = graph["h3_ids"]
    step = max(1, ei.shape[1] // sample)
    bad = 0
    for k in range(0, ei.shape[1], step):
        a = h3.int_to_str(int(ids[ei[0, k]]))
        b = h3.int_to_str(int(ids[ei[1, k]]))
        if h3.grid_distance(a, b) != 1:
            bad += 1
    print(f"connected components: {ncomp} (want 1) | largest block: {sizes.max():,}/{n:,}")
    print(f"edges checked: {len(range(0, ei.shape[1], step)):,} | not H3-adjacent: {bad} (want 0)")


def plot_graph(graph, out="img/graph/graph_area1_check.png", zoom_frac=0.06):
    # two-panel proof: nodes colored by elevation (row alignment) + a zoom of the actual edges (hex mesh)
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    lat, lng = node_coords(graph)
    elev = feature_values(graph, "elevation")
    ei = graph["edge_index"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    # left: whole area, colored by elevation -> shape and pattern must match the static elevation map
    p = ax1.scatter(lng, lat, c=elev, s=2, cmap="coolwarm_r")
    plt.colorbar(p, ax=ax1, shrink=0.7, label="Elevation (m)")
    ax1.set_aspect("equal"); ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("Nodes by elevation (alignment check)")

    # right: zoom to a small window and draw every edge as a segment -> should be a clean hex mesh, no long jumps
    cx, cy = lng.mean(), lat.mean()
    w = (lng.max() - lng.min()) * zoom_frac
    h = (lat.max() - lat.min()) * zoom_frac
    inwin = (np.abs(lng - cx) < w) & (np.abs(lat - cy) < h)
    keep = inwin[ei[0]] & inwin[ei[1]]
    segs = [[(lng[i], lat[i]), (lng[j], lat[j])] for i, j in ei[:, keep].T]
    ax2.add_collection(LineCollection(segs, colors="0.6", linewidths=0.5))
    ax2.scatter(lng[inwin], lat[inwin], s=8, c="tab:blue")
    ax2.set_aspect("equal"); ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title(f"Edge mesh, center zoom ({int(inwin.sum())} nodes)")

    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def to_pyg_data(graph, device=None):
    # wrap the arrays into a torch_geometric Data; torch is imported here so the build above runs without it
    import torch
    from torch_geometric.data import Data
    data = Data(
        x=torch.as_tensor(graph["x"]),
        edge_index=torch.as_tensor(graph["edge_index"]),
        edge_attr=torch.as_tensor(graph["edge_attr"]),
        y=torch.as_tensor(graph["y"]),
    )
    data.dry_mask = torch.as_tensor(graph["dry_mask"])
    if device is not None:
        data = data.to(device)
    return data
