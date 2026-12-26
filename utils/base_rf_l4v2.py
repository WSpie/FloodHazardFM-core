# label-v2 copy of utils/base_rf.py made by diag/l4v2/make_v2_copies.py; only paths changed.
"""Published random-forest baselines, run under our own splits. No Flood2Vec, no AlphaEarth.

l12  Seleem et al. 2023 (NHESS 23:809, doi 10.5194/nhess-23-809-2023), point-based random forest for flood water depth:
     sklearn RandomForestRegressor with default hyper-parameters, 10 trees, trained on a random 10 % of the training rows,
     target = water depth (not log), inputs = topographic features + rainfall. Here: our 13 raw channels + rain3, the
     storm4 / line 1 protocol unchanged (same pool, same split, Harvey never trained, 3 split seeds).
     Rows: "SeleemRF 10" (published setting) and "SeleemRF 300" (the largest forest they tried).
     Scored for line 2 (depth: r2_ft, rmse_ft) and line 1 (extent: predicted depth > thr ft, CSI / F1 / PR-AUC).
l4   Mobley et al. 2021 (NHESS 21:807, doi 10.5194/nhess-21-807-2021), random forest on flood insurance claims:
     RandomForestClassifier, 200 trees, max depth 90, trained on claims plus an equal number of sampled non-claim
     locations, static topographic / hydrologic inputs only. Here: line 4 cells, the same 5 folds by H3 L5 tile.
     Rows: "MobleyRF static" (13 raw channels) and "MobleyRF static+micro" (same inputs as our raw row).

Outputs (never overwritten): img/baselines/l12_g<g>.csv, img/baselines/pred_l12/g<g>_<held>.parquet,
                             img/baselines/l4_metrics.csv, img/baselines/l4_oof.parquet
Usage (from the project root):  python -m utils.base_rf l12 1|2 [smoke]   |   python -m utils.base_rf l4 [smoke]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = "img/baselines_l4v2"
THRS = (0.5, 1.0)
N_JOBS = 8


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def extent_scores(pred_ft, true_ft, thr):
    t, hat = true_ft > thr, pred_ft > thr
    tp, fp, fn = int((hat & t).sum()), int((hat & ~t).sum()), int((~hat & t).sum())
    out = {f"wet_frac_{thr}": round(float(t.mean()), 4),
           f"csi_{thr}": round(tp / (tp + fp + fn), 4) if tp + fp + fn else np.nan,
           f"f1_{thr}": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else np.nan}
    if 0 < t.sum() < len(t):
        out[f"pr_auc_{thr}"] = round(average_precision_score(t, pred_ft), 4)
        out[f"roc_auc_{thr}"] = round(roc_auc_score(t, pred_ft), 4)
    return out


def run_l12(group_id, smoke=False):
    from utils.f2duel import cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.models import metrics
    from utils.newproto import GROUPS, EXTREME, PAIRS, SEEDS, held_list, load_inputs, split
    group = GROUPS[group_id]
    outdir = "logs/base_smoke" if smoke else f"{OUT}/pred_l12"
    out = f"{outdir}/l12_g{group_id}.csv" if smoke else f"{OUT}/l12_g{group_id}.csv"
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
    X = np.column_stack([raw, rain3]).astype("float32")
    assert np.isfinite(X).all(), "non-finite inputs"
    log(f"inputs: raw {raw.shape[1]} + rain3 = {X.shape[1]} columns, {len(X):,} rows")
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    arms = {"SeleemRF 10": 10, "SeleemRF 300": 300}
    s_area, s_event = np.asarray(blocks["s_area"]), np.asarray(blocks["s_event"])
    rows = []
    for held, held_events, kind in tests[:1] if smoke else tests:
        part = f"{outdir}/g{group_id}_{str(held).replace(' ', '_')}.parquet"
        assert smoke or not os.path.exists(part), f"{part} exists, not overwriting"
        frames = []
        for seed in SEEDS[:1] if smoke else SEEDS:
            tr, va, te = split(blocks, group, held_events, seed)
            fit = np.where(tr | va)[0]              # a forest needs no early-stopping fold, so it gets those rows too
            sub = np.random.default_rng(seed).choice(fit, size=max(1, len(fit) // 10), replace=False)
            f = pd.DataFrame(dict(group=group_id, held=str(held), kind=kind, seed=seed, h3_l10_id=h3[te], area=s_area[te],
                                  event=s_event[te].astype(str), y=ylog[te].astype("float32")))
            for arm, trees in arms.items():
                t0 = time.time()
                m = RandomForestRegressor(n_estimators=trees, random_state=seed, n_jobs=N_JOBS)
                m.fit(X[sub], yft[sub])
                p_ft = np.clip(m.predict(X[te]), 0, None)
                pred = np.full(len(ylog), np.nan)
                pred[te] = np.log1p(p_ft)
                f[f"pred {arm}"] = pred[te].astype("float32")
                mt = metrics(pred, ylog, te)
                row = dict(group=group_id, held=held, kind=kind, seed=seed, arm=arm, n=int(te.sum()), n_fit=len(sub),
                           r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
                for thr in THRS:
                    row.update(extent_scores(p_ft, yft[te], thr))
                rows.append(row)
                log(f"g{group_id} {kind:7s} held {str(held):16s} seed {seed} {arm:13s} r2={mt['r2_ft']:+.3f} "
                    f"csi0.5={row['csi_0.5']:.3f} csi1={row['csi_1.0']:.3f} ({time.time()-t0:.0f}s, fit rows {len(sub):,})")
                pd.DataFrame(rows).to_csv(out, index=False)
            frames.append(f)
        pd.concat(frames, ignore_index=True).to_parquet(part, index=False)
    log(f"saved {out}")
    log(f"BASE_L12_END g{group_id}")


def run_l4(smoke=False, folds=5):
    outdir = "logs/base_smoke" if smoke else OUT
    os.makedirs(outdir, exist_ok=True)
    out_csv = f"{outdir}/l4_metrics.csv"
    assert smoke or not os.path.exists(out_csv), f"{out_csv} exists, not overwriting"
    d = np.load("src/line4_cells_v2.npz", allow_pickle=True)
    ok = d["found"]
    y, tile, unseen = d["y"][ok], d["tile"][ok], d["label_unseen"][ok]
    raw, micro = d["raw"][ok], d["micro"][ok]
    rows = {"MobleyRF static": raw, "MobleyRF static+micro": np.column_stack([raw, micro])}
    rng = np.random.default_rng(0)                  # same fold assignment as utils.line4_claims.stage_head
    ut = np.unique(tile)
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    log(f"l4: {len(y):,} cells, positive rate {y.mean():.4f}, {len(ut)} L5 tiles; unseen subset {unseen.sum():,}")
    res, oof_all = [], {"h3": d["h3"][ok], "y": y, "fold": fold, "label_unseen": unseen}
    for name, X in rows.items():
        X = np.nan_to_num(X.astype("float32"), nan=0.0)
        oof = np.zeros(len(y), "float32")
        for k in range(1 if smoke else folds):
            t0 = time.time()
            tr, te = np.where(fold != k)[0], fold == k
            pos = tr[y[tr] == 1]
            neg = np.random.default_rng(k).choice(tr[y[tr] == 0], size=len(pos), replace=False)   # 1:1, as in the paper
            fit = np.concatenate([pos, neg])
            m = RandomForestClassifier(n_estimators=200, max_depth=90, random_state=k, n_jobs=N_JOBS)
            m.fit(X[fit], y[fit])
            oof[te] = m.predict_proba(X[te])[:, 1]
            res.append(dict(row=name, fold=k, subset="fold", n=int(te.sum()), pos=int(y[te].sum()),
                            roc_auc=roc_auc_score(y[te], oof[te]), pr_auc=average_precision_score(y[te], oof[te])))
            log(f"l4: {name:22s} fold {k} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f} "
                f"({time.time()-t0:.0f}s, fit rows {len(fit):,})")
        if not smoke:
            for sub, m_ in (("all", np.ones(len(y), bool)), ("label_unseen", unseen)):
                res.append(dict(row=name, fold=-1, subset=sub, n=int(m_.sum()), pos=int(y[m_].sum()),
                                roc_auc=roc_auc_score(y[m_], oof[m_]), pr_auc=average_precision_score(y[m_], oof[m_])))
                log(f"l4: {name:22s} {sub:14s} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f}")
        oof_all[f"pred {name}"] = oof
        pd.DataFrame(res).to_csv(out_csv, index=False)
    if not smoke:
        pd.DataFrame(oof_all).to_parquet(f"{outdir}/l4_oof.parquet", index=False)
    log(f"saved {out_csv}")
    log("BASE_L4_END")


if __name__ == "__main__":
    smoke = sys.argv[-1] == "smoke"
    if sys.argv[1] == "l12":
        run_l12(int(sys.argv[2]), smoke=smoke)
    elif sys.argv[1] == "l4":
        run_l4(smoke=smoke)
