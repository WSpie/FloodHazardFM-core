"""New-protocol comparison: old vs new materials, old vs new Flood2Vec, raw vs raw+vec.
Two groups run separately:  G1 coastal lowland = areas 1,2,4,5;  G2 inland pasture = areas 3,6.
Protocol
  * Harvey 2017 is never trained. It is scored once per group as the EXTREME test, with the model
    trained on every other usable event of the group.
  * Every other historical storm is a leave-one-storm-out (LOSO) test; MemorialDay 2015 and
    May 2019 are held out together (same cells, half a year apart).
  * Jan 2019 (Big Creek, Brazos backwater) is excluded from the pool entirely.
  * Design maps (100-yr 24-h) and the dated validation events are always in the training pool
    (except when they are the held storm).
Arms, same XGBoost (f2duel.XGB on GPU), same rain3 forcing, 3 seeds:
  A raw_old12   old statewide elevation/TWI + hand, d2coast, d2stream_so0/so4, imp, rd500 + 4 LC
  B raw_new12   same twelve, elevation and TWI from 3DEP
  C raw_new13   B + depression (DEPR)
  D f2v_old     frozen f2v16 (128)
  E f2v_new     frozen f2v11_3dep (128)
  F f2v_new+id  E + d2coast + d2stream_so4 at the head (the channels moved out of the encoder)
  G raw13+f2v   C + E in parallel (StefaLand-style)
Scores: ALL, per area, and inside the HAND < 2 m floodplain.
Usage (from the project root):  python -m utils.newproto 1 | 2
"""
import sys
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from utils.f2duel import XGB, cell_rows
from utils.micro import build_blocks, feature_matrix, load_pool
from utils.models import metrics, spatial_folds
from utils.preprocess import AREAS

GROUPS = {1: (1, 2, 4, 5), 2: (3, 6)}
EXTREME = "Harvey 2017"
EXCLUDE = ("Jan 2019",)
PAIRS = {"MemorialDay 2015": ("MemorialDay 2015", "May 2019")}
NEVER_HELD = {"design", EXTREME, "May 2019"} | set(EXCLUDE)
HAND_FP = 2.0
LOG11 = ("elevation", "hand", "depression", "d2stream_so0", "imp", "rd500")
SEEDS = (0, 1, 2)


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def fill(M):
    bad = ~np.isfinite(M).all(1)
    if bad.any():
        M[bad] = np.nanmedian(M[~bad], axis=0)
    return M


def load_inputs(blocks, sa):
    idx = cell_rows(blocks, sa)
    c16 = np.load("src/c16_cells.npz", allow_pickle=True)       # raw already signed-log1p'd (fewshot.prep)
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)  # raw untransformed (pretrain11_3dep.cache_cells)
    ch16 = [str(c) for c in c16["channels"]]
    ch11 = [str(c) for c in c11["channels"]]
    raw16 = fill(c16["raw"].astype("float64").copy())
    raw11 = fill(c11["raw"].astype("float64").copy())
    lm = np.array([c in LOG11 for c in ch11])
    raw11[:, lm] = np.sign(raw11[:, lm]) * np.log1p(np.abs(raw11[:, lm]))
    vec16 = fill(c16["vec"].astype("float64").copy())
    vec11 = fill(c11["vec"].astype("float64").copy())
    col16 = {c: raw16[:, i] for i, c in enumerate(ch16)}
    col11 = {c: raw11[:, i] for i, c in enumerate(ch11)}
    ids = np.column_stack([col16["d2coast"], col16["d2stream_so4"]])
    lc = np.column_stack([col16[c] for c in ("lc_pasture", "lc_developed", "lc_crops", "lc_wetland")])
    shared = np.column_stack([col16["hand"], col16["d2stream_so0"], col16["imp"], col16["rd500"]])
    raw_old12 = np.column_stack([col16["elevation"], col16["twi"], shared, ids, lc])
    raw_new12 = np.column_stack([col11["elevation"], col11["twi"], shared, ids, lc])
    raw_new13 = np.column_stack([raw_new12, col11["depression"]])
    arms = {
        "A raw_old12": raw_old12,
        "B raw_new12": raw_new12,
        "C raw_new13": raw_new13,
        "D f2v_old": vec16,
        "E f2v_new": vec11,
        "F f2v_new+id": np.column_stack([vec11, ids]),
        "G raw13+f2v": np.column_stack([raw_new13, vec11]),
    }
    for k in arms:
        arms[k] = arms[k][idx]
    log(f"inputs: {[(k, v.shape[1]) for k, v in arms.items()]}; "
        f"c11 found {int(c11['found'].sum()):,}/{len(c11['found']):,}")
    hand_m = sa["hand"].to_numpy(dtype="float64")[idx]
    return arms, hand_m


def held_list(blocks, group):
    ev = pd.unique(blocks["s_event"][np.isin(blocks["s_area"], group)])
    return [e for e in ev if e not in NEVER_HELD]


def split(blocks, group, held_events, seed):
    in_g = np.isin(blocks["s_area"], group)
    usable = in_g & ~np.isin(blocks["s_event"], list(EXCLUDE))
    test = usable & np.isin(blocks["s_event"], held_events)
    tr_all = usable & ~test & (blocks["s_event"] != EXTREME)
    vf = spatial_folds(blocks["lat"][tr_all], blocks["lng"][tr_all], k=5, grid=10, seed=seed)
    va = np.zeros(len(tr_all), bool)
    va[np.where(tr_all)[0][vf == 0]] = True
    return tr_all & ~va, va, test


def score_rows(pred, y, blocks, test, hand_m, **tags):
    rows = []
    scopes = [("all", test), ("in_fp", test & (hand_m < HAND_FP)), ("out_fp", test & (hand_m >= HAND_FP))]
    for scope, msk in scopes:
        if msk.sum() >= 100:
            rows.append({**tags, "area": "ALL", "scope": scope, "n_test": int(msk.sum()),
                         **{k: round(v, 4) for k, v in metrics(pred, y, msk).items()}})
    for i, name in AREAS.items():
        m_area = test & (blocks["s_area"] == i)
        if not m_area.any():
            continue
        for scope, msk in [("all", m_area), ("in_fp", m_area & (hand_m < HAND_FP))]:
            if msk.sum() >= 100:
                rows.append({**tags, "area": f"{i}. {name}", "scope": scope, "n_test": int(msk.sum()),
                             **{k: round(v, 4) for k, v in metrics(pred, y, msk).items()}})
    return rows


def run(group_id, device="cuda"):
    group = GROUPS[group_id]
    out = f"img/macro/newproto_g{group_id}.csv"
    pool = load_pool()
    blocks = build_blocks(pool)
    sa = pool["sa"]
    y = blocks["y"].numpy()
    arms, hand_m = load_inputs(blocks, sa)
    rain3 = feature_matrix(blocks, np.ones(len(y), bool), cols=("rain3",))[:, -3:]
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    log(f"group {group_id} areas {group}: tests {[(t[0], t[2]) for t in tests]}")
    cfg = dict(XGB, device=device, n_jobs=8)
    rows = []
    for held, held_events, kind in tests:
        for seed in SEEDS:
            tr, va, te = split(blocks, group, held_events, seed)
            for tag, M in arms.items():
                t0 = time.time()
                mu, sd = M[tr].mean(0), M[tr].std(0)
                sd = np.where(sd == 0, 1.0, sd)
                X = np.column_stack([(M - mu) / sd, rain3]).astype("float32")
                m = xgb.XGBRegressor(**cfg, random_state=seed)
                m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
                pred = np.full(len(y), np.nan)
                pred[te] = m.predict(X[te])
                new = score_rows(pred, y, blocks, te, hand_m, group=group_id, held=held, kind=kind,
                                 seed=seed, arm=tag, n_features=X.shape[1], n_train=int(tr.sum()),
                                 best_iter=int(m.best_iteration))
                rows += new
                r_all = next(r["r2_ft"] for r in new if r["area"] == "ALL" and r["scope"] == "all")
                r_fp = next((r["r2_ft"] for r in new if r["area"] == "ALL" and r["scope"] == "in_fp"), float("nan"))
                log(f"g{group_id} {kind:7s} held {held:16s} seed {seed} {tag:13s} "
                    f"r2_ft all={r_all:+.3f} in_fp={r_fp:+.3f} iters={m.best_iteration} ({time.time()-t0:.0f}s)")
                pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    a = df[(df.area == "ALL") & (df.scope == "all")]
    log(f"saved {out}\nmean r2_ft (ALL, all cells) over seeds:\n"
        + a.pivot_table(index=["kind", "held"], columns="arm", values="r2_ft", aggfunc="mean").round(3).to_string())
    a = df[(df.area == "ALL") & (df.scope == "in_fp")]
    log("mean r2_ft inside HAND<2m:\n"
        + a.pivot_table(index=["kind", "held"], columns="arm", values="r2_ft", aggfunc="mean").round(3).to_string())
    log("DONE")


if __name__ == "__main__":
    run(int(sys.argv[1]))
