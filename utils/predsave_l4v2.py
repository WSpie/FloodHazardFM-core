# label-v2 copy of utils/predsave_l4.py made by diag/l4v2/make_v2_copies.py; only paths changed.
"""Line 4 (claims) for the main model A3, same protocol as utils/abl_heads.run_l4, but SAVES the out-of-fold
probabilities. Output: img/preds/l4_v2/<l4|l4ae>_A3.parquet with h3, y, fold, held, and one column per row.
Usage (from the project root): python -m utils.predsave_l4 l4|l4ae
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
from utils.abl_heads import arm_name, ckpt, tags  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def run(stage, arm="A3", folds=5):
    import torch
    import xgboost as xgb
    from sklearn.metrics import average_precision_score
    sample_ae = stage == "l4ae"
    os.makedirs("img/preds/l4_v2", exist_ok=True)
    out = f"img/preds/l4_v2/{stage}_{arm}.parquet"
    assert not os.path.exists(out), out
    d = np.load("src/line4_cells_v2.npz", allow_pickle=True)
    e = np.load(f"src/line4_cells_abl_{arm}.npz", allow_pickle=True)
    assert (e["h3"] == d["h3"].astype("uint64")).all()
    if sample_ae:
        ae = np.load("src/line4_ae2023.npz", allow_pickle=True)
        ids = d["h3"]
        p = np.clip(np.searchsorted(ae["h3"], ids), 0, len(ae["h3"]) - 1)
        inn = (ae["h3"][p] == ids) & d["found"]
        inn[inn] = ae["found"][p[inn]]
        idx = np.where(inn)[0]
        A = ae["vec"][p[idx]]
    else:
        idx = np.where(d["found"])[0]
    y, tile = d["y"][idx], d["tile"][idx]
    held = np.isin(tile, torch.load(ckpt(tags(arm)[0]), weights_only=False)["held_tiles"])
    base = np.column_stack([d["raw"][idx], d["micro"][idx]])
    rows = {"raw": base}
    if sample_ae:
        rows["raw+AE"] = np.column_stack([base, A])
    for tag in tags(arm):
        V = e[f"vec_{tag}"][idx]
        rows[arm_name(tag, False)] = np.column_stack([base, V])
        if sample_ae:
            rows[arm_name(tag, True)] = np.column_stack([base, V, A])
    rng = np.random.default_rng(0)
    ut = np.unique(d["tile"][d["found"]])
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cuda",
                  max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
    df = pd.DataFrame(dict(h3=d["h3"][idx], y=y, fold=fold, held=held))
    for name, X in rows.items():
        oof = np.full(len(y), np.nan, "float32")
        for kf in range(folds):
            tr, te = fold != kf, fold == kf
            if te.sum() == 0 or y[te].sum() == 0:
                continue
            m = xgb.train(params, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=400)
            oof[te] = m.predict(xgb.DMatrix(X[te]))
        ok = ~np.isnan(oof)
        log(f"{stage} {name}: PR-AUC {average_precision_score(y[ok], oof[ok]):.4f}")
        df[f"pred {name}"] = oof
    df.to_parquet(out + ".part.parquet", index=False)
    os.replace(out + ".part.parquet", out)
    log(f"PREDSAVE_L4_END {stage}")


if __name__ == "__main__":
    run(sys.argv[1])
