"""F2, the feature-versus-feature duel that decides whether Flood2Vec is worth the name.

Same XGBoost, same leave-storm-out splits, three input sets:
  A  raw 8   the published static features + rain3
  B  raw 9   exactly the channels the trunk was pretrained on (adds bd) + rain3
  C  vec 64  frozen Flood2Vec + rain3
C has to beat B, not just A: otherwise the trunk only won by seeing an extra column.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from utils.preprocess import AREAS
from utils.micro import lso_split, feature_matrix, metrics_rows
from utils.pretrain import encode, raw_channels

# the same settings the published rain-only baseline used (utils/macro.py xgb_fold), so arm A
# reproduces img/macro/micro_rainonly6.csv and the duel is read against a known number
XGB = dict(n_estimators=2000, max_depth=8, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.8, early_stopping_rounds=50, n_jobs=32,
           tree_method="hist", verbosity=0)

# Patience of 50 is the published setting, kept above so arm A still reproduces the baseline.
# It is also the largest single source of noise in the duel: over ten seeds the Flood2Vec arm
# stopped anywhere between round 42 and round 1680, and its stopping round correlates with its
# score at rho=+0.64 (p<0.001), meaning the run-to-run spread of 0.080 is mostly folds that quit
# too early rather than a genuinely unstable model. A 128-column input flattens the validation
# curve, so 50 rounds of no improvement is easy to hit by chance. No fold reached the 2000-tree
# cap, so widening the patience is safe.
XGB_PATIENT = {**XGB, "early_stopping_rounds": 300}


def cell_rows(blocks, sa):
    # every (area, event) block holds that area's cells in order, so map each pool sample
    # back to its row in the study-area cell table
    area_idx = {i: np.where(sa["study_area"].to_numpy() == i)[0] for i in AREAS}
    rows, i, n = [], 0, len(blocks["y"])
    while i < n:
        a = int(blocks["s_area"][i])
        rows.append(area_idx[a])
        i += len(area_idx[a])
    return np.concatenate(rows)


def build_inputs(blocks, sa, device="cuda", table=None, edges=None, ckpt=None):
    # the three per-sample input matrices, before normalization
    from utils.pretrain import TABLE, EDGES, CKPT
    table, edges, ckpt = table or TABLE, edges or EDGES, ckpt or CKPT
    h3_ids = sa["h3_l10_id"].to_numpy()
    vec, found_v = encode(h3_ids, table=table, edges=edges, ckpt=ckpt, device=device)
    raw, found_r, channels = raw_channels(h3_ids, table=table)
    # an eleven-channel table would silently turn arm B into "raw11"; B must stay the published
    # eight channels for the comparison to mean anything
    base = ("elevation", "hand", "twi", "d2coast", "d2stream_so0", "d2stream_so4", "imp", "rd500")
    if len(channels) > len(base):
        keep = [i for i, c in enumerate(channels) if c in base]
        raw, channels = raw[:, keep], [channels[i] for i in keep]
        print(f"trimmed raw channels to the published eight: {channels}", flush=True)
    print(f"encoded {found_v.sum():,}/{len(h3_ids):,} cells; raw channels {channels}", flush=True)
    # a ReLU trunk can collapse; if most dims are dead there is nothing for the head to use
    live = vec[found_v]
    dead = int((live.std(0) < 1e-6).sum())
    sv = np.linalg.svd(live[::50] - live[::50].mean(0), compute_uv=False)
    rank = int((sv > sv[0] * 1e-3).sum())
    print(f"Flood2Vec health: {dead}/{vec.shape[1]} dead dims, effective rank {rank}, "
          f"mean activation {live.mean():.3f}", flush=True)
    for M in (vec, raw):
        bad = ~np.isfinite(M).all(1)
        if bad.any():
            M[bad] = np.nanmedian(M[~bad], axis=0)
    idx = cell_rows(blocks, sa)
    return vec[idx], raw[idx], channels


def run(blocks, sa, storms=("Harvey 2017", "Imelda 2019", "Ike 2008"), seeds=(0, 1, 2),
        out="img/macro/f2_duel.csv", device="cuda", table=None, edges=None, ckpt=None,
        tag_suffix=""):
    # leave-storm-out scores swing a lot with the validation fold, so every arm runs on several
    # seeds and the verdict is read off the mean, not a single run
    vec, raw, channels = build_inputs(blocks, sa, device=device, table=table, edges=edges, ckpt=ckpt)
    y = blocks["y"].numpy()
    log_mask = np.array([c in ("elevation", "hand", "d2coast", "d2stream_so0", "imp", "rd500", "bd")
                         for c in channels])
    rows = []
    for held in storms:
        for seed in seeds:
            tr, va, te = lso_split(blocks, held, seed=seed)
            base = feature_matrix(blocks, tr, cols=("rain3",))   # 8 static + 3 rain, as published
            rain3 = base[:, -3:]

            r = raw.copy()
            r[:, log_mask] = np.sign(r[:, log_mask]) * np.log1p(np.abs(r[:, log_mask]))
            mu, sd = r[tr].mean(0), r[tr].std(0); sd[sd == 0] = 1.0
            raw_sw = np.column_stack([(r - mu) / sd, rain3])

            mu, sd = vec[tr].mean(0), vec[tr].std(0); sd[sd == 0] = 1.0
            vecX = np.column_stack([(vec - mu) / sd, rain3])

            # B carries the same channel names as A once bd is dropped, but the values come from
            # the statewide pipeline (nodata refilled from H3 parents), so it separates "different
            # source values" from "learned representation". C still has to beat B, not just A.
            arms = [(f"A raw8{tag_suffix}", base),
                    (f"B raw{len(channels)}sw{tag_suffix}", raw_sw),
                    (f"C vec{vec.shape[1]}{tag_suffix}", vecX)]
            for tag, X in arms:
                m = xgb.XGBRegressor(**XGB, random_state=seed)
                m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
                pred = np.full(len(y), np.nan)
                pred[te] = m.predict(X[te])
                new = metrics_rows(pred, blocks, te, held=held, inputs=tag, seed=seed,
                                   n_features=X.shape[1])
                rows += new
                print(f"held {held:12s} seed {seed} {tag:8s} r2_ft={new[0]['r2_ft']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    a = df[df.area == "ALL"]
    print(f"\nsaved {out}\nmean r2_ft over seeds {list(seeds)}:")
    print(a.pivot_table(index="held", columns="inputs", values="r2_ft", aggfunc="mean").round(3).to_string())
    print("\nspread (max - min across seeds):")
    print(a.pivot_table(index="held", columns="inputs", values="r2_ft",
                        aggfunc=lambda s: s.max() - s.min()).round(3).to_string())
    return df
