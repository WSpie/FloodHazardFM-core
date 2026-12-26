"""Event-pool machinery for the MICRO experiments: load the pool, build (area, event) blocks
with all forcing channels, normalize, and run leave-storm-out. Used by micro.ipynb."""
import numpy as np
import pandas as pd
import torch

from utils.preprocess import AREAS, AREA_STORMS, VALID_EVENTS, build_atlas14
from utils.graph import build_edges, edge_slopes, FEATURES, LOG_FEATURES

RAIN_PREFIX = {"Harvey 2017": "harvey", "Ike 2008": "ike", "Imelda 2019": "imelda",
               "Beta 2020": "beta", "TaxDay 2016": "taxday",
               "Rita 2005": "rita", "May 2021": "may2021", "May 2024": "may2024",
               "MemorialDay 2015": "memorial2015", "Jan 2019": "jan2019", "May 2019": "may2019",
               "Halloween 2015": "halloween2015"}
RAIN_COLS = ["total_in", "peak_inhr", "dur_hr"]
M2FT = 3.28084
L_COAST, L_HAND = 20000.0, 2.0  # modulation scales: 20 km inland surge decay, 2 m backwater gate
ATLAS_DIR = "/path/to/TX_features/rasters/atlas14"

# named forcing columns in Xr, in order
XR_COLS = ["rain_total", "rain_peak", "rain_dur", "srg", "flw", "srg_cell", "flw_cell"]
# how each group is normalized: True = signed log1p before z-score
XR_GROUPS = {"rain3": (slice(0, 3), True), "srg": (slice(3, 4), False), "flw": (slice(4, 5), True),
             "srg_cell": (slice(5, 6), True), "flw_cell": (slice(6, 7), True)}


def znorm(X, train_mask, log=False):
    # z-score with stats from the training samples only; optional signed log1p first
    X = np.log1p(np.abs(X)) * np.sign(X) if log else X.copy()
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0)
    sd = np.where(sd == 0, 1.0, sd)
    return (X - mu) / sd


def load_pool(atlas_dir=ATLAS_DIR):
    # everything the block builder needs, straight from src/
    sa = pd.read_parquet("src/study_area_cells.parquet")
    pool = {
        "sa": sa,
        "rain": pd.read_parquet("src/storm_rain.parquet"),
        "design": pd.read_parquet("src/design_100yr24hr.parquet"),
        "valid": pd.read_parquet("src/valid_events.parquet"),
        "peaks": pd.read_parquet("src/storm_peaks.parquet").set_index(["study_area", "storm"]),
        "at24": np.concatenate([pd.read_parquet(f"src/atlas14_area{i}.parquet")["atlas14_24hr_100yr"].to_numpy()
                                for i in AREAS]),
        "peak60": build_atlas14(sa, atlas_dir, durations=("60m",), rps=(100,),
                                progress=False).iloc[:, 1].to_numpy(),
    }
    vba = {}
    for ev, (a, _) in VALID_EVENTS.items():
        vba.setdefault(a, []).append(ev)
    pool["valid_by_area"] = vba
    return pool


def build_blocks(pool, include_valid=True):
    # one block per (area, event); events are the area's storms, its validation events, and its design map
    # Xr always carries all 7 forcing columns (XR_COLS); experiments pick columns at normalize time
    sa, rain = pool["sa"], pool["rain"]
    Xs, Xr, ys, s_area, s_event, s_kind, lats, lngs = [], [], [], [], [], [], [], []
    ei_parts, ea_parts, off = [], [], 0
    for i in AREAS:
        m = (sa["study_area"] == i).to_numpy()
        g = sa[m].reset_index(drop=True)
        r = rain[m].reset_index(drop=True)
        elev_ft = g["elevation"].to_numpy(dtype="float64") * M2FT
        coast_decay = np.exp(-g["d2coast"].to_numpy(dtype="float64") / L_COAST)
        hand_gate = np.exp(-g["hand"].to_numpy(dtype="float64") / L_HAND)
        ei, _ = build_edges(g["h3_l10_id"].to_numpy())
        ea = edge_slopes(ei, g)

        def forcing(s):
            rain3 = r[[f"{RAIN_PREFIX[s]}_{c}" for c in RAIN_COLS]].to_numpy(dtype="float64")
            sv = float(pool["peaks"].loc[(i, s), "surge_peak_ft"])
            fv = float(pool["peaks"].loc[(i, s), "flow_peak_cfs"])
            srg_cell = np.maximum(0.0, sv - elev_ft) * coast_decay
            flw_cell = fv * hand_gate
            return np.column_stack([rain3, np.full(m.sum(), sv), np.full(m.sum(), fv),
                                    srg_cell, flw_cell])

        events = [(s, "storm", forcing(s), g[s].to_numpy()) for s in AREA_STORMS[i]]
        if include_valid:
            events += [(s, "valid", forcing(s), pool["valid"].loc[m, s].to_numpy())
                       for s in pool["valid_by_area"].get(i, [])]
        d7 = np.column_stack([pool["at24"][m], pool["peak60"][m], np.full(m.sum(), 24.0),
                              np.zeros((m.sum(), 4))])
        events.append(("design", "design", d7, pool["design"].loc[m, "design_depth_ft"].to_numpy()))

        for name, kind, xr, depth in events:
            Xs.append(g[FEATURES].to_numpy(dtype="float64"))
            Xr.append(xr)
            ys.append(np.log1p(depth.astype("float32")))
            s_area.append(np.full(len(g), i)); s_event += [name] * len(g); s_kind += [kind] * len(g)
            lats.append(g["lat"].to_numpy()); lngs.append(g["lng"].to_numpy())
            ei_parts.append(ei + off); ea_parts.append(ea)
            off += len(g)

    return {
        "Xs": np.concatenate(Xs), "Xr": np.concatenate(Xr),
        "y": torch.as_tensor(np.concatenate(ys)),
        "s_area": np.concatenate(s_area), "s_event": np.array(s_event), "s_kind": np.array(s_kind),
        "lat": np.concatenate(lats), "lng": np.concatenate(lngs),
        "edge_index": np.concatenate(ei_parts, axis=1),
        "edge_attr": np.concatenate(ea_parts, axis=0),
        "log_mask": np.array([f in LOG_FEATURES for f in FEATURES]),
    }


def lso_split(blocks, held, keep=None, k=5, seed=0):
    # leave-storm-out masks; `keep` restricts the pool (e.g. drop design or valid blocks)
    from utils.models import spatial_folds
    keep = np.ones(len(blocks["y"]), bool) if keep is None else keep
    tr = keep & (blocks["s_event"] != held)
    test_mask = blocks["s_event"] == held
    vf = spatial_folds(blocks["lat"][tr], blocks["lng"][tr], k=k, grid=10, seed=seed)
    val_mask = np.zeros(len(blocks["y"]), bool)
    val_mask[np.where(tr)[0][vf == 0]] = True
    return tr & ~val_mask, val_mask, test_mask


def feature_matrix(blocks, train_mask, cols=("rain3", "srg", "flw")):
    # static features plus the requested forcing groups, each normalized on the training samples
    X = blocks["Xs"].copy()
    lm = blocks["log_mask"]
    X[:, lm] = np.sign(X[:, lm]) * np.log1p(np.abs(X[:, lm]))
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0)
    sd = np.where(sd == 0, 1.0, sd)
    parts = [(X - mu) / sd]
    for c in cols:
        sl, log = XR_GROUPS[c]
        parts.append(znorm(blocks["Xr"][:, sl], train_mask, log=log))
    return np.column_stack(parts)


def run_lso(blocks, held, cols=("rain3", "srg", "flw"), keep=None, device=None,
            conv="sage", layers=4, hidden=64, lr=1e-3, epochs=200, seed=0):
    # one leave-storm-out run; excluded blocks are cut out of the graph so they contribute nothing
    from torch_geometric.data import Data
    from utils.models import train_eval
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_mask, val_mask, test_mask = lso_split(blocks, held, keep=keep, seed=seed)
    X = feature_matrix(blocks, train_mask, cols=cols)

    node_keep = (np.ones(len(blocks["y"]), bool) if keep is None else keep) | test_mask
    idx = np.full(len(blocks["y"]), -1)
    idx[node_keep] = np.arange(node_keep.sum())
    ei_all = blocks["edge_index"]
    emask = node_keep[ei_all[0]] & node_keep[ei_all[1]]
    ei = torch.as_tensor(idx[ei_all[:, emask]])

    data = Data(x=torch.as_tensor(X[node_keep].astype("float32")), edge_index=ei,
                y=blocks["y"][node_keep]).to(device)
    data.edge_attr = (torch.as_tensor(blocks["edge_attr"][emask]).to(device)
                      if conv == "gat" else None)
    pred, _ = train_eval(data, blocks["y"][node_keep], train_mask[node_keep], val_mask[node_keep],
                         conv=conv, layers=layers, hidden=hidden, lr=lr, epochs=epochs, seed=seed)
    full_pred = np.full(len(blocks["y"]), np.nan)
    full_pred[node_keep] = pred.numpy()
    return full_pred, test_mask


def metrics_rows(pred, blocks, test_mask, **tags):
    # ALL + per-area metric rows for one run
    from utils.models import metrics
    y = blocks["y"].numpy()
    rows = [{**tags, "area": "ALL", **{k: round(v, 3) for k, v in metrics(pred, y, test_mask).items()}}]
    for i, name in AREAS.items():
        m = test_mask & (blocks["s_area"] == i)
        if m.any():
            rows.append({**tags, "area": f"{i}. {name}",
                         **{k: round(v, 3) for k, v in metrics(pred, y, m).items()}})
    return rows
