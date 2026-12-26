"""Equal-budget hyper-parameter search, lines 1-2. Every model gets the same budget: 10 configurations
(config 0 = its published / current setting, configs 1-9 drawn at random from a fixed space), compared on the
validation cells of the TRAINING storms (newproto `va`), never on the held-out storm. The U-Nets follow the same rule
in utils/unet30_l12.py.

Models (inputs = 13 raw channels + rain3 unless noted):
  SeleemRF   sklearn RandomForestRegressor on depth (ft), fitted on a random fraction of the training rows
  ZiyaRF     RandomForestRegressor on depth (ft), wet training rows only (their protocol)
  ZiyaXGB    XGBRegressor on depth (ft), wet training rows only
  OursL1     our head for line 1: XGBClassifier (wet = depth > 0.5 ft) on [raw + clean F2V (12 ch) + AE, rain3]
  OursL2     our head for line 2: XGBRegressor on log1p depth, same inputs
Selection score = each model's own loss on the validation cells (depth MSE in ft for the baselines, log-depth MSE for
OursL2, log loss for OursL1), averaged over all held-out tests of the group with split seed 0.
Phases: search = configs 0-9, seed 0 (ours: encoder k0); final = the best config, the remaining seeds
(ours: encoders k0-k2 x split seeds 0-2, as in the main table). Test metrics are written in both phases.
Outputs (never overwritten): img/tune/<model>_g<g>_<phase>.csv
Usage (from the project root):  python -m utils.tune_l12 <model> <group> search|final
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
OUT = "img/tune"
NCFG = 10
N_JOBS = int(os.environ.get("TUNE_JOBS", "16"))
CELLS = {"k0": "src/c12_ksat_s0_cells.npz", "k1": "src/c12_ksat_s1_cells.npz", "k2": "src/c12_ksat_s2_cells.npz"}
ENC = os.environ.get("TUNE_ENC")          # TUNE_ENC=A3 -> main model (utils/pretrain_clean A3, seeds 0-2)
if ENC:
    CELLS = {f"{ENC}s{s}": f"src/c11_abl_{ENC}_s{s}_cells.npz" for s in range(3)}
    OUT = f"img/tune/{ENC}"
FIRST = next(iter(CELLS))

SPACE = {
    "SeleemRF": (dict(n_estimators=10, max_features=1.0, min_samples_leaf=1, max_depth=None, frac=0.1),
                 dict(n_estimators=[10, 100, 300], max_features=[1.0, "sqrt", 0.5], min_samples_leaf=[1, 5, 20],
                      max_depth=[None, 20], frac=[0.1, 0.3])),
    "ZiyaRF": (dict(n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=4, max_features="log2"),
               dict(n_estimators=[100, 300], max_depth=[10, 20, None], min_samples_split=[2], min_samples_leaf=[1, 4, 10],
                    max_features=["log2", "sqrt", 0.5])),
    "ZiyaXGB": (dict(learning_rate=0.01, n_estimators=100, max_depth=7, min_child_weight=1, subsample=0.7,
                     colsample_bytree=0.9),
                dict(learning_rate=[0.01, 0.05, 0.1], n_estimators=[100, 300, 1000], max_depth=[5, 7, 9],
                     min_child_weight=[1, 5], subsample=[0.7, 0.9], colsample_bytree=[0.6, 0.9])),
    "Ours": (dict(max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                  reg_lambda=1.0),
             dict(max_depth=[6, 8, 10], learning_rate=[0.03, 0.05, 0.1], subsample=[0.7, 0.8, 1.0],
                  colsample_bytree=[0.5, 0.8, 1.0], min_child_weight=[1, 5, 20], reg_lambda=[1.0, 5.0])),
}


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def config(model, i):
    fam = "Ours" if model.startswith("Ours") else model
    c, space = SPACE[fam]
    if i > 0:
        rng = np.random.default_rng(104729 * i + sum(map(ord, fam)))
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
    return dict(c)


def load(group_id, ours):
    from utils.f2duel import cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.newproto import EXTREME, GROUPS, PAIRS, fill, held_list, load_inputs
    pool = load_pool()
    blocks = build_blocks(pool)
    sa = pool["sa"]
    ylog = blocks["y"].numpy()
    base, _ = load_inputs(blocks, sa)
    idx = cell_rows(blocks, sa)
    raw = base["C raw_new13"]
    rain3 = feature_matrix(blocks, np.ones(len(ylog), bool), cols=("rain3",))[:, -3:]
    M = {"base": raw}
    if ours:
        c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
        ae = np.load("src/c_ae2023_cells.npz", allow_pickle=True)
        assert (ae["h3_l10_id"] == c11["h3_l10_id"]).all()
        aev = fill(ae["vec"].astype("float64").copy())[idx]
        M = {}
        for tag, path in CELLS.items():
            c = np.load(path, allow_pickle=True)
            assert (c["h3_l10_id"] == c11["h3_l10_id"]).all(), path
            M[tag] = np.column_stack([raw, fill(c["vec"].astype("float64").copy())[idx], aev])
    group = GROUPS[group_id]
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    return blocks, ylog, M, rain3, tests


def fit_eval(model, cfg, Xall, ylog, tr, va, te, seed):
    """Returns (validation loss, test-row metrics dict)."""
    import xgboost as xgb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import average_precision_score, log_loss
    from utils.base_rf import THRS, extent_scores
    from utils.f2duel import XGB
    from utils.models import metrics
    yft = np.expm1(ylog)
    out = {}
    if model.startswith("Ours"):
        p = dict(XGB, device="cuda", n_jobs=8, **cfg)
        if model == "OursL1":
            y = (yft > 0.5).astype("int8")
            p.update(objective="binary:logistic", eval_metric="logloss")
            m = xgb.XGBClassifier(**p, random_state=seed)
            m.fit(Xall[tr], y[tr], eval_set=[(Xall[va], y[va])], verbose=False)
            vloss = float(log_loss(y[va], m.predict_proba(Xall[va])[:, 1], labels=[0, 1]))
            pt = m.predict_proba(Xall[te])[:, 1]
            t = y[te].astype(bool)
            hat = pt >= 0.5
            tp, fp, fn = int((hat & t).sum()), int((hat & ~t).sum()), int((~hat & t).sum())
            out.update(csi=round(tp / max(tp + fp + fn, 1), 4),
                       pr_auc=round(average_precision_score(t, pt), 4) if 0 < t.sum() < len(t) else np.nan)
        else:
            m = xgb.XGBRegressor(**p, random_state=seed)
            m.fit(Xall[tr], ylog[tr], eval_set=[(Xall[va], ylog[va])], verbose=False)
            vloss = float(((m.predict(Xall[va]) - ylog[va]) ** 2).mean())
            pred = np.full(len(ylog), np.nan)
            pred[te] = m.predict(Xall[te])
            mt = metrics(pred, ylog, te)
            out.update(r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
        return vloss, out
    cfg = dict(cfg)
    if model == "SeleemRF":
        frac = cfg.pop("frac")
        fit = np.where(tr)[0]
        fit = np.random.default_rng(seed).choice(fit, size=max(1, int(len(fit) * frac)), replace=False)
        m = RandomForestRegressor(**cfg, random_state=seed, n_jobs=N_JOBS)
    else:
        fit = np.where(tr & (yft > 0))[0]                      # wet training rows only (Ziya et al.)
        m = (RandomForestRegressor(**cfg, random_state=seed, n_jobs=N_JOBS) if model == "ZiyaRF" else
             xgb.XGBRegressor(**cfg, objective="reg:squarederror", random_state=seed, n_jobs=8,
                              tree_method="hist", device="cuda"))
    m.fit(Xall[fit], yft[fit])
    vloss = float(((np.clip(m.predict(Xall[va]), 0, None) - yft[va]) ** 2).mean())
    p_ft = np.clip(m.predict(Xall[te]), 0, None)
    pred = np.full(len(ylog), np.nan)
    pred[te] = np.log1p(p_ft)
    mt = metrics(pred, ylog, te)
    out.update(r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
    for thr in THRS:
        out.update(extent_scores(p_ft, yft[te], thr))
    return vloss, out


def run(model, group_id, phase):
    from utils.newproto import GROUPS, SEEDS, split
    os.makedirs(OUT, exist_ok=True)
    out = f"{OUT}/{model}_g{group_id}_{phase}.csv"
    assert not os.path.exists(out), f"{out} exists, not overwriting"
    ours = model.startswith("Ours")
    blocks, ylog, M, rain3, tests = load(group_id, ours)
    group = GROUPS[group_id]
    if phase == "search":
        plan = [(ci, 0, FIRST if ours else "base") for ci in range(NCFG)]
    else:
        s = pd.read_csv(f"{OUT}/{model}_g{group_id}_search.csv")
        best = int(s.groupby("config").val_loss.mean().idxmin())
        log(f"{model} g{group_id}: best config {best} {config(model, best)} "
            f"(mean val loss {s.groupby('config').val_loss.mean().min():.5f}, config 0: "
            f"{s[s.config == 0].val_loss.mean():.5f})")
        encs = list(CELLS) if ours else ["base"]
        plan = [(best, sd, e) for e in encs for sd in SEEDS if not (sd == 0 and e in (FIRST, "base"))]
    rows = []
    for ci, seed, enc in plan:
        cfg = config(model, ci)
        for held, held_events, kind in tests:
            t0 = time.time()
            tr, va, te = split(blocks, group, held_events, seed)
            Mx = M[enc]
            mu, sd = np.nanmean(Mx[tr], 0), np.nanstd(Mx[tr], 0)
            X = np.column_stack([(Mx - mu) / np.where(sd == 0, 1.0, sd), rain3]).astype("float32")
            vloss, res = fit_eval(model, cfg, X, ylog, tr, va, te, seed)
            rows.append(dict(model=model, group=group_id, phase=phase, config=ci, cfg=str(cfg), enc=enc, seed=seed,
                             held=held, kind=kind, n=int(te.sum()), val_loss=round(vloss, 6), **res))
            log(f"{model} g{group_id} {phase} c{ci} {enc} s{seed} {kind:7s} {str(held):16s} val {vloss:.5f} "
                f"{ {k: v for k, v in res.items() if k in ('r2_ft', 'csi', 'csi_0.5')} } ({time.time()-t0:.0f}s)")
            pd.DataFrame(rows).to_csv(out, index=False)
    log(f"saved {out}")
    log(f"TUNE_END {model} g{group_id} {phase}")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
