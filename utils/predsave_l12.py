"""Refit the tuned lines 1-2 models with their chosen configuration and SAVE per-cell test predictions.
Same data, splits, inputs and fitting code as utils/tune_l12.py; the config is the one tune_l12 chose (lowest mean
validation loss over the seed-0 search). Runs every (encoder, split seed) pair, seed 0 included, so the predictions
cover exactly the runs behind the final table's tuned rows.
  OursL1  -> probability of wet (depth > 0.5 ft)      OursL2 / baselines -> depth in ft (baselines clipped at 0)
Output (never overwritten): img/preds/l12/<model>_g<g>.parquet
  columns model, group, enc, seed, held, kind, row, y_ft, pred
Usage (from the project root): [TUNE_ENC=A3] python -m utils.predsave_l12 <model> <group>
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
import utils.tune_l12 as T  # noqa: E402  (reads TUNE_ENC at import)

OUTD = "img/preds/l12"


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def fit_pred(model, cfg, X, ylog, tr, va, te, seed):
    import xgboost as xgb
    from sklearn.ensemble import RandomForestRegressor
    from utils.f2duel import XGB
    yft = np.expm1(ylog)
    if model.startswith("Ours"):
        p = dict(XGB, device="cuda", n_jobs=8, **cfg)
        if model == "OursL1":
            y = (yft > 0.5).astype("int8")
            p.update(objective="binary:logistic", eval_metric="logloss")
            m = xgb.XGBClassifier(**p, random_state=seed)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            return m.predict_proba(X[te])[:, 1]
        m = xgb.XGBRegressor(**p, random_state=seed)
        m.fit(X[tr], ylog[tr], eval_set=[(X[va], ylog[va])], verbose=False)
        return np.expm1(m.predict(X[te]))
    cfg = dict(cfg)
    if model == "SeleemRF":
        frac = cfg.pop("frac")
        fit = np.where(tr)[0]
        fit = np.random.default_rng(seed).choice(fit, size=max(1, int(len(fit) * frac)), replace=False)
        m = RandomForestRegressor(**cfg, random_state=seed, n_jobs=T.N_JOBS)
    else:
        fit = np.where(tr & (yft > 0))[0]
        m = (RandomForestRegressor(**cfg, random_state=seed, n_jobs=T.N_JOBS) if model == "ZiyaRF" else
             xgb.XGBRegressor(**cfg, objective="reg:squarederror", random_state=seed, n_jobs=8,
                              tree_method="hist", device="cuda"))
    m.fit(X[fit], yft[fit])
    return np.clip(m.predict(X[te]), 0, None)


def run(model, g):
    from utils.newproto import GROUPS, SEEDS, split
    os.makedirs(OUTD, exist_ok=True)
    out = f"{OUTD}/{model}_g{g}.parquet"
    assert not os.path.exists(out), f"{out} exists, not overwriting"
    ours = model.startswith("Ours")
    s = pd.read_csv(f"{T.OUT}/{model}_g{g}_search.csv")
    best = int(s.groupby("config").val_loss.mean().idxmin())
    f = pd.read_csv(f"{T.OUT}/{model}_g{g}_final.csv")
    assert int(f.config.iloc[0]) == best, (best, f.config.iloc[0])
    cfg = T.config(model, best)
    log(f"{model} g{g}: config {best} {cfg}")
    blocks, ylog, M, rain3, tests = T.load(g, ours)
    yft = np.expm1(ylog)
    group = GROUPS[g]
    encs = list(T.CELLS) if ours else ["base"]
    parts = []
    for enc in encs:
        for seed in SEEDS:
            for held, held_events, kind in tests:
                t0 = time.time()
                tr, va, te = split(blocks, group, held_events, seed)
                Mx = M[enc]
                mu, sd = np.nanmean(Mx[tr], 0), np.nanstd(Mx[tr], 0)
                X = np.column_stack([(Mx - mu) / np.where(sd == 0, 1.0, sd), rain3]).astype("float32")
                pr = fit_pred(model, cfg, X, ylog, tr, va, te, seed)
                rows = np.where(te)[0]
                parts.append(pd.DataFrame(dict(model=model, group=g, enc=enc, seed=seed, held=str(held), kind=kind,
                                               row=rows.astype("int32"), y_ft=yft[rows].astype("float32"),
                                               pred=pr.astype("float32"))))
                t = yft[rows]
                if model == "OursL1":
                    hat, w = pr >= 0.5, t > 0.5
                    tp, fp, fn = (hat & w).sum(), (hat & ~w).sum(), (~hat & w).sum()
                    msg = f"csi {tp / max(tp + fp + fn, 1):.4f}"
                else:
                    msg = f"r2_ft {1 - ((pr - t) ** 2).sum() / ((t - t.mean()) ** 2).sum():.4f}"
                log(f"{model} g{g} {enc} s{seed} {kind:7s} {str(held):16s} {msg} ({time.time() - t0:.0f}s)")
    pd.concat(parts, ignore_index=True).to_parquet(out + ".part.parquet", index=False)
    os.replace(out + ".part.parquet", out)
    log(f"saved {out}")
    log(f"PREDSAVE_END {model} g{g}")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
