"""Ziya, Sushama & Almansour 2026 (Environ. Model. Softw., doi 10.1016/j.envsoft.2026.107246; code Zenodo
10.5281/zenodo.17536893, "depth - without" scripts) random forest and XGBoost, run under our storm4 / line 1 split.

Published settings, copied from their RF_tuned_model.py / XGBoost_tuned_model.py:
  RF : n_estimators 100, max_depth 10, min_samples_split 2, min_samples_leaf 4, max_features 'log2'
  XGB: learning_rate 0.01, n_estimators 100, max_depth 7, min_child_weight 1, subsample 0.7, colsample_bytree 0.9
  trained on wet cells only (depth > 0), inputs standardised, target = depth, negative predictions set to 0.
Inputs here: our 13 raw channels + rain3 (they use terrain features + 3 rainfall summaries). No Flood2Vec / AE.
Scored for line 2 (r2_ft, rmse_ft) and line 1 (predicted depth > thr ft).
Outputs (never overwritten): img/baselines/l12_ziya_g<g>.csv, img/baselines/pred_l12_ziya/g<g>_<held>.parquet
Usage (from the project root):  python -m utils.base_ziya 1|2 [smoke]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from utils.base_rf import THRS, extent_scores, log

OUT = "img/baselines"
RF = dict(n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=4, max_features="log2")
XG = dict(learning_rate=0.01, n_estimators=100, max_depth=7, min_child_weight=1, subsample=0.7, colsample_bytree=0.9,
          objective="reg:squarederror")


def run(group_id, smoke=False):
    from utils.f2duel import cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.models import metrics
    from utils.newproto import GROUPS, EXTREME, PAIRS, SEEDS, held_list, load_inputs, split
    group = GROUPS[group_id]
    outdir = "logs/base_smoke" if smoke else f"{OUT}/pred_l12_ziya"
    out = f"{outdir}/l12_ziya_g{group_id}.csv" if smoke else f"{OUT}/l12_ziya_g{group_id}.csv"
    os.makedirs(outdir, exist_ok=True)
    assert smoke or not os.path.exists(out), f"{out} exists, not overwriting"
    pool = load_pool()
    blocks = build_blocks(pool)
    sa = pool["sa"]
    ylog = blocks["y"].numpy()
    yft = np.expm1(ylog)
    base, _ = load_inputs(blocks, sa)
    idx = cell_rows(blocks, sa)
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
    h3 = np.asarray(c11["h3_l10_id"])[idx].astype(str)
    raw = base["C raw_new13"]
    rain3 = feature_matrix(blocks, np.ones(len(ylog), bool), cols=("rain3",))[:, -3:]
    X0 = np.column_stack([raw, rain3]).astype("float64")
    assert np.isfinite(X0).all(), "non-finite inputs"
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    s_area, s_event = np.asarray(blocks["s_area"]), np.asarray(blocks["s_event"])
    rows = []
    for held, held_events, kind in tests[:1] if smoke else tests:
        part = f"{outdir}/g{group_id}_{str(held).replace(' ', '_')}.parquet"
        assert smoke or not os.path.exists(part), f"{part} exists, not overwriting"
        frames = []
        for seed in SEEDS[:1] if smoke else SEEDS:
            tr, va, te = split(blocks, group, held_events, seed)
            fit = np.where((tr | va) & (yft > 0))[0]          # wet training cells only, as in the paper
            mu, sd = X0[fit].mean(0), X0[fit].std(0)
            X = ((X0 - mu) / np.where(sd == 0, 1, sd)).astype("float32")
            f = pd.DataFrame(dict(group=group_id, held=str(held), kind=kind, seed=seed, h3_l10_id=h3[te], area=s_area[te],
                                  event=s_event[te].astype(str), y=ylog[te].astype("float32")))
            for arm in ("ZiyaRF", "ZiyaXGB"):
                t0 = time.time()
                if arm == "ZiyaRF":
                    m = RandomForestRegressor(**RF, random_state=seed, n_jobs=8)
                else:
                    m = xgb.XGBRegressor(**XG, random_state=seed, n_jobs=8, tree_method="hist", device="cuda")
                m.fit(X[fit], yft[fit])
                p_ft = np.clip(m.predict(X[te]), 0, None)
                pred = np.full(len(ylog), np.nan)
                pred[te] = np.log1p(p_ft)
                f[f"pred {arm}"] = pred[te].astype("float32")
                mt = metrics(pred, ylog, te)
                row = dict(group=group_id, held=held, kind=kind, seed=seed, arm=arm, n=int(te.sum()), n_fit=len(fit),
                           r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
                for thr in THRS:
                    row.update(extent_scores(p_ft, yft[te], thr))
                rows.append(row)
                log(f"g{group_id} {kind:7s} held {str(held):16s} seed {seed} {arm:8s} r2={mt['r2_ft']:+.3f} "
                    f"csi0.5={row['csi_0.5']:.3f} csi1={row['csi_1.0']:.3f} ({time.time()-t0:.0f}s, fit rows {len(fit):,})")
                pd.DataFrame(rows).to_csv(out, index=False)
            frames.append(f)
        pd.concat(frames, ignore_index=True).to_parquet(part, index=False)
    log(f"saved {out}")
    log(f"BASE_ZIYA_END g{group_id}")


if __name__ == "__main__":
    run(int(sys.argv[1]), smoke=len(sys.argv) > 2 and sys.argv[2] == "smoke")
