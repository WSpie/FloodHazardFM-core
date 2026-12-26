# label-v2 copy of utils/base_mobley.py made by diag/l4v2/make_v2_copies.py; only paths changed.
"""Mobley et al. 2021 (NHESS 21:807, doi 10.5194/nhess-21-807-2021) on line 4, with their own predictor set.
Their 7 static predictors, on our H3 L10 cells:
  elevation, HAND, distance to coast, distance to stream (d2stream_so0, all NHD streams), imperviousness
  (from src/line4_cells.npz, same values as our raw row), plus upstream-averaged saturated hydraulic conductivity
  (TX_KSATUP_H3_L10) and upstream-averaged Manning n (TX_MANNUP_H3_L10), both from utils/upstream_mean.py.
Model and protocol exactly as utils.base_rf run_l4: RandomForestClassifier 200 trees, max depth 90, claims + an equal
number of sampled non-claim cells per training fold, the same 5 folds by H3 L5 tile, scored on all cells and on the
label-unseen subset. Missing upstream values (no soil data upstream, water) are set to -1 (valid values are >= 0).
Rows: "MobleyRF 7var" (their predictors) and "MobleyRF 7var+micro" (+ the 5 micro channels of our raw row).
Outputs (never overwritten): img/baselines/l4_mobley7_metrics.csv, img/baselines/l4_mobley7_oof.parquet
Usage (from the project root):  python -m utils.base_mobley [smoke]
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

H3D = "/path/to/TX_features/H3L10"
OUT = "img/baselines_l4v2"
N_JOBS = int(os.environ.get("N_JOBS", 8))
RAW7 = ["elevation", "hand", "d2coast", "d2stream_so0", "imp"]


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def upstream(ids, feat):
    import h3.api.basic_int as h3
    t = pd.read_parquet(f"{H3D}/TX_{feat}_H3_L10.parquet", columns=["h3_l10", f"{feat}_mean"])
    keys = t.h3_l10.map(h3.str_to_int).to_numpy().astype("uint64")
    s = pd.Series(t[f"{feat}_mean"].to_numpy(), index=keys)
    v = s.reindex(ids).to_numpy().astype("float32")
    log(f"{feat}: {np.isfinite(v).mean():.4f} of line 4 cells have a value; median {np.nanmedian(v):.4f}")
    return v


def main(smoke=False, folds=5):
    outdir = "logs/base_smoke" if smoke else OUT
    os.makedirs(outdir, exist_ok=True)
    out_csv = f"{outdir}/l4_mobley7_metrics.csv"
    assert smoke or not os.path.exists(out_csv), f"{out_csv} exists, not overwriting"
    d = np.load("src/line4_cells_v2.npz", allow_pickle=True)
    ok = d["found"]
    y, tile, unseen = d["y"][ok], d["tile"][ok], d["label_unseen"][ok]
    ids = d["h3"][ok].astype("uint64")
    names = [str(c) for c in d["raw_names"]]
    raw7 = d["raw"][ok][:, [names.index(c) for c in RAW7]]
    up = np.column_stack([upstream(ids, "KSATUP"), upstream(ids, "MANNUP")])
    up = np.where(np.isfinite(up), up, -1.0)
    X7 = np.column_stack([np.nan_to_num(raw7.astype("float32"), nan=0.0), up]).astype("float32")
    rows = {"MobleyRF 7var": X7,
            "MobleyRF 7var+micro": np.column_stack([X7, np.nan_to_num(d["micro"][ok].astype("float32"), nan=0.0)])}
    rng = np.random.default_rng(0)                  # same fold assignment as utils.line4_claims / utils.base_rf
    ut = np.unique(tile)
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    log(f"l4 mobley7: {len(y):,} cells, positive rate {y.mean():.4f}, {len(ut)} L5 tiles; unseen {unseen.sum():,}")
    res, oof_all = [], {"h3": ids, "y": y, "fold": fold, "label_unseen": unseen}
    for name, X in rows.items():
        oof = np.zeros(len(y), "float32")
        imp = []
        for k in range(1 if smoke else folds):
            t0 = time.time()
            tr, te = np.where(fold != k)[0], fold == k
            pos = tr[y[tr] == 1]
            neg = np.random.default_rng(k).choice(tr[y[tr] == 0], size=len(pos), replace=False)   # 1:1, as in the paper
            fit = np.concatenate([pos, neg])
            m = RandomForestClassifier(n_estimators=200, max_depth=90, random_state=k, n_jobs=N_JOBS)
            m.fit(X[fit], y[fit])
            oof[te] = m.predict_proba(X[te])[:, 1]
            imp.append(m.feature_importances_)
            res.append(dict(row=name, fold=k, subset="fold", n=int(te.sum()), pos=int(y[te].sum()),
                            roc_auc=roc_auc_score(y[te], oof[te]), pr_auc=average_precision_score(y[te], oof[te])))
            log(f"{name:20s} fold {k} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f} "
                f"({time.time()-t0:.0f}s, fit rows {len(fit):,})")
        if name == "MobleyRF 7var":
            log("impurity importance (mean over folds): " + ", ".join(
                f"{c} {v:.3f}" for c, v in zip(RAW7 + ["ksat_up", "mann_up"], np.mean(imp, 0))))
        if not smoke:
            for sub, m_ in (("all", np.ones(len(y), bool)), ("label_unseen", unseen)):
                res.append(dict(row=name, fold=-1, subset=sub, n=int(m_.sum()), pos=int(y[m_].sum()),
                                roc_auc=roc_auc_score(y[m_], oof[m_]), pr_auc=average_precision_score(y[m_], oof[m_])))
                log(f"{name:20s} {sub:14s} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f}")
        oof_all[f"pred {name}"] = oof
        pd.DataFrame(res).to_csv(out_csv, index=False)
    if not smoke:
        pd.DataFrame(oof_all).to_parquet(f"{outdir}/l4_mobley7_oof.parquet", index=False)
    log(f"saved {out_csv}")
    log("BASE_MOBLEY7_END")


if __name__ == "__main__":
    main(smoke=sys.argv[-1] == "smoke")
