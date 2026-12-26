# label-v2 copy of utils/shap_heads.py made by diag/l4v2/make_v2_copies.py; only paths changed.
"""Feature-group importance of the three FloodHazard2Vec heads.
One encoder seed (A3s0) and split seed 0; every head is refit with exactly the protocol and configuration behind the
saved predictions, its test score is checked against the saved one, and the model is SAVED (img/shap/models/).
TreeSHAP (XGBoost pred_contribs, path-dependent) on held-out test cells only (random subsample, at most NSUB per test).
Group SHAP per cell = signed sum of the members' SHAP values; importance = mean |group SHAP| over cells.
Stages:
  l12 <g>   subtasks 1-2 depth head (log1p target), g = 1 coast / 2 inland, every LOSO storm + Harvey (auxiliary)
            groups: raw13 | FloodHazard2Vec 128 | AlphaEarth 128 (64 mean + 64 sd) | rain3
  l3        subtask 3 head (log1p target, AE variant), leave one package out over 13 packages
            groups: raw13 | FloodHazard2Vec | AlphaEarth | design rain (Atlas 14 6/12/24 h + log return period)
  l4 <full|ae>  subtask 4 claims head (logit), 5 tile folds; full sample has no AE
            groups: raw13 | Atlas 14 rain climate (aaprec x4) | buildings (bd) | FloodHazard2Vec | AlphaEarth
  probe     ridge probes on the subtask-3 cells (all inside the pretraining hold-out tiles), leave one package out:
            what FloodHazard2Vec vs AlphaEarth vs raw (target column removed) encode
  expo      subtask 4 exposure check from the saved out-of-fold predictions: PR-AUC on cells with buildings only
Outputs (never overwritten): img/shap/<stage>*.parquet, img/shap/<stage>*_check.csv, img/shap/models/*.ubj,
  diag/shap/probe.csv, diag/shap/expo.txt
Usage (from the project root): python -m utils.shap_heads <stage> [arg]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("FLOODHAZARDFM_ROOT", ".")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("TUNE_ENC", "A3")
ENC, SEED, NSUB = "A3s0", 0, 100_000
OD, MD, DD = "img/shap_l4v2", "img/shap_l4v2/models", "diag/shap_l4v2"
for d in (OD, MD, DD):
    os.makedirs(d, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def r2(p, t):
    return float(1 - ((p - t) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-12))


def fresh(path):
    assert not os.path.exists(path), f"{path} exists, not overwriting"
    return path


def contribs(booster, X, ntree=None):
    """ntree: number of trees the sklearn predict() uses (best_iteration + 1 under early stopping); Booster.predict
    would otherwise use every tree that was grown."""
    import xgboost as xgb
    booster.set_param({"device": "cuda"})
    kw = dict(iteration_range=(0, ntree)) if ntree else {}
    return booster.predict(xgb.DMatrix(X), pred_contribs=True, **kw)  # (n, p + 1), last = bias


def group_frame(C, groups, raw_names):
    """C: contributions (n, p+1). Returns per-cell signed group SHAP + per raw feature SHAP."""
    out = {f"g_{k}": C[:, a:b].sum(1).astype("float32") for k, (a, b) in groups.items()}
    for i, n in enumerate(raw_names):
        out[f"r_{n}"] = C[:, i].astype("float32")
    out["bias"] = C[:, -1].astype("float32")
    return pd.DataFrame(out)


def sub(idx, n, seed=0):
    if len(idx) <= n:
        return idx
    return np.sort(np.random.default_rng(seed).choice(idx, n, replace=False))


# ---------------------------------------------------------------- subtasks 1-2
def run_l12(g):
    import xgboost as xgb
    import utils.tune_l12 as T
    from utils.f2duel import XGB, cell_rows
    from utils.micro import load_pool
    from utils.newproto import GROUPS, split
    out = fresh(f"{OD}/l12_g{g}.parquet")
    s = pd.read_csv(f"{T.OUT}/OursL2_g{g}_search.csv")
    best = int(s.groupby("config").val_loss.mean().idxmin())
    cfg = T.config("OursL2", best)
    log(f"l12 g{g}: OursL2 config {best} {cfg}")
    blocks, ylog, M, rain3, tests = T.load(g, True)
    pool = load_pool()
    cidx = cell_rows(blocks, pool["sa"])
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
    h3all = c11["h3_l10_id"].astype("uint64")
    yft = np.expm1(ylog)
    saved = pd.read_parquet(f"img/preds/l12_target/OursL2_log1p_g{g}.parquet")
    saved = saved[(saved.enc == ENC) & (saved.seed == SEED)]
    raw_names = ["elevation", "twi", "hand", "d2stream_so0", "imp", "rd500", "d2coast", "d2stream_so4",
                 "lc_pasture", "lc_developed", "lc_crops", "lc_wetland", "depression"]
    Mx = M[ENC]
    assert Mx.shape[1] == 13 + 128 + 128, Mx.shape
    groups = {"raw": (0, 13), "F2V": (13, 141), "AE": (141, 269), "rain": (269, 272)}
    parts, checks = [], []
    for held, held_events, kind in tests:
        t0 = time.time()
        tr, va, te = split(blocks, GROUPS[g], held_events, SEED)
        mu, sd = np.nanmean(Mx[tr], 0), np.nanstd(Mx[tr], 0)
        X = np.column_stack([(Mx - mu) / np.where(sd == 0, 1.0, sd), rain3]).astype("float32")
        m = xgb.XGBRegressor(**dict(XGB, device="cuda", n_jobs=8, **cfg), random_state=SEED)
        m.fit(X[tr], ylog[tr], eval_set=[(X[va], ylog[va])], verbose=False)
        rows = np.where(te)[0]
        pr = np.expm1(m.predict(X[rows]))
        sv = saved[saved.held == str(held)].sort_values("row")
        assert (sv.row.to_numpy() == rows).all(), "test rows differ from saved"
        r_new, r_old = r2(pr, yft[rows]), r2(sv.pred.to_numpy().astype("float64"), yft[rows])
        checks.append(dict(stage=f"l12_g{g}", test=str(held), kind=kind, metric="r2_ft", refit=r_new, saved=r_old,
                           trees=int(m.best_iteration) + 1))
        m.save_model(f"{MD}/l12_g{g}_{str(held).replace(' ', '_')}.ubj")
        s_rows = sub(rows, NSUB)
        C = contribs(m.get_booster(), X[s_rows], int(m.best_iteration) + 1)
        assert np.allclose(C.sum(1), m.predict(X[s_rows]), atol=1e-3), "SHAP does not add up"
        df = group_frame(C, groups, raw_names)
        df.insert(0, "h3", h3all[cidx[s_rows]])
        df.insert(1, "held", str(held))
        df.insert(2, "kind", kind)
        df.insert(3, "y_ft", yft[s_rows].astype("float32"))
        df.insert(4, "pred_ft", np.expm1(m.predict(X[s_rows])).astype("float32"))
        parts.append(df)
        log(f"l12 g{g} {kind:7s} {str(held):16s} r2 refit {r_new:.4f} saved {r_old:.4f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(checks).to_csv(f"{OD}/l12_g{g}_check.csv", index=False)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    log(f"SHAP_L12_END g{g}")


# ---------------------------------------------------------------- subtask 3
def run_l3():
    import h3
    import xgboost as xgb
    from utils.f2duel import XGB
    from utils.line3_rp import AE_NPZ, CELLS_NPZ, TABLE_PQ
    out = fresh(f"{OD}/l3.parquet")
    rows = pd.read_parquet(TABLE_PQ)
    c = np.load(CELLS_NPZ, allow_pickle=True)
    e = np.load("src/line3_cells_abl_A3.npz", allow_pickle=True)
    cells = c["h3"].astype("uint64")
    assert (e["h3"] == cells).all()
    ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
    ok = c["found"][ci] & rows.atlas_24h.notna().to_numpy() & (rows.package != "b3_central_dd6d19a5").to_numpy()
    rows, ci = rows[ok].reset_index(drop=True), ci[ok]
    yft = rows.depth_ft.to_numpy().astype("float64")
    y = np.log1p(yft)
    micro = np.column_stack([rows[["atlas_06h", "atlas_12h", "atlas_24h"]].to_numpy(), np.log(rows.rp.to_numpy())])
    ae = np.load(AE_NPZ, allow_pickle=True)
    assert (ae["h3"].astype("uint64") == cells).all()
    X = np.column_stack([c["raw"][ci], e[f"vec_{ENC}"][ci], ae["vec"][ci], micro]).astype("float32")
    assert X.shape[1] == 13 + 128 + 128 + 4, X.shape
    raw_names = [str(x) for x in c["raw_names"]]
    groups = {"raw": (0, 13), "F2V": (13, 141), "AE": (141, 269), "design_rain": (269, 273)}
    pkg = rows.package.to_numpy()
    p7 = np.array([h3.cell_to_parent(h3.int_to_str(int(x)), 7) for x in cells])
    up, inv7 = np.unique(p7, return_inverse=True)
    val_cell = (np.random.default_rng(0).random(len(up)) < 0.1)[inv7][ci]
    parts, checks = [], []
    for held in sorted(np.unique(pkg)):
        t0 = time.time()
        te = pkg == held
        tr, va = ~te & ~val_cell, ~te & val_cell
        m = xgb.XGBRegressor(**dict(XGB, device="cuda", n_jobs=8), random_state=0)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        cap = yft[tr].max()
        idx = np.where(te)[0]
        q = np.clip(np.expm1(m.predict(X[idx]).astype(float)), 0, cap)
        old = pd.read_csv(f"diag/l3/target_pred/log1p/{ENC}_AE_parts/{held}.csv").iloc[-1]
        r_new = r2(q, yft[idx])
        checks.append(dict(stage="l3", test=held, kind="package", metric="r2_ft", refit=r_new, saved=float(old.r2),
                           trees=int(m.best_iteration) + 1))
        m.save_model(f"{MD}/l3_{held}.ubj")
        s_rows = sub(idx, NSUB)
        C = contribs(m.get_booster(), X[s_rows], int(m.best_iteration) + 1)
        assert np.allclose(C.sum(1), m.predict(X[s_rows]), atol=1e-3), "SHAP does not add up"
        df = group_frame(C, groups, raw_names)
        df.insert(0, "h3", rows.h3_l10_id.to_numpy()[s_rows].astype("uint64"))
        df.insert(1, "held", held)
        df.insert(2, "rp", rows.rp.to_numpy()[s_rows])
        df.insert(3, "y_ft", yft[s_rows].astype("float32"))
        df.insert(4, "pred_ft", np.clip(np.expm1(m.predict(X[s_rows])), 0, cap).astype("float32"))
        parts.append(df)
        log(f"l3 {held:34s} r2 refit {r_new:+.4f} saved {float(old.r2):+.4f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(checks).to_csv(f"{OD}/l3_check.csv", index=False)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    log("SHAP_L3_END")


# ---------------------------------------------------------------- subtask 4
def l4_data(sample_ae):
    d = np.load("src/line4_cells_v2.npz", allow_pickle=True)
    e = np.load("src/line4_cells_abl_A3.npz", allow_pickle=True)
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
        idx, A = np.where(d["found"])[0], None
    rng = np.random.default_rng(0)
    ut = np.unique(d["tile"][d["found"]])
    fold_of_tile = dict(zip(ut, rng.integers(0, 5, len(ut))))
    fold = np.array([fold_of_tile[t] for t in d["tile"][idx]])
    parts = [d["raw"][idx], d["micro"][idx], e[f"vec_{ENC}"][idx]] + ([A] if sample_ae else [])
    return d, idx, np.column_stack(parts), fold


def run_l4(which):
    import xgboost as xgb
    from sklearn.metrics import average_precision_score
    sample_ae = which == "ae"
    out = fresh(f"{OD}/l4_{which}.parquet")
    d, idx, X, fold = l4_data(sample_ae)
    y = d["y"][idx]
    raw_names = [str(x) for x in d["raw_names"]]
    groups = {"raw": (0, 13), "rain_climate": (13, 17), "buildings": (17, 18), "F2V": (18, 146)}
    if sample_ae:
        groups["AE"] = (146, 274)
    assert X.shape[1] == max(b for _, b in groups.values()), X.shape
    saved = pd.read_parquet(f"img/preds/l4_v2/{'l4ae' if sample_ae else 'l4'}_A3.parquet")
    col = f"pred raw+F2V+AE {ENC}" if sample_ae else f"pred raw+F2V {ENC}"
    assert (saved.h3.to_numpy() == d["h3"][idx]).all()
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cuda",
                  max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
    parts, checks = [], []
    for kf in range(5):
        t0 = time.time()
        tr, te = fold != kf, fold == kf
        if te.sum() == 0 or y[te].sum() == 0:
            continue
        m = xgb.train(params, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=400)
        ti = np.where(te)[0]
        p = m.predict(xgb.DMatrix(X[ti]))
        a_new = average_precision_score(y[ti], p)
        a_old = average_precision_score(y[ti], saved[col].to_numpy()[ti])
        checks.append(dict(stage=f"l4_{which}", test=f"fold {kf}", kind="fold", metric="pr_auc", refit=a_new,
                           saved=a_old, trees=400))
        m.save_model(f"{MD}/l4_{which}_fold{kf}.ubj")
        s_rows = sub(ti, NSUB)
        C = contribs(m, X[s_rows])
        assert np.allclose(C.sum(1), m.predict(xgb.DMatrix(X[s_rows]), output_margin=True), atol=1e-3), "SHAP sum"
        df = group_frame(C, groups, raw_names)
        df.insert(0, "h3", d["h3"][idx][s_rows].astype("uint64"))
        df.insert(1, "held", f"fold {kf}")
        df.insert(2, "y", y[s_rows].astype("int8"))
        df.insert(3, "pred", m.predict(xgb.DMatrix(X[s_rows])).astype("float32"))
        df.insert(4, "bd", X[s_rows, 17].astype("float32"))
        parts.append(df)
        log(f"l4 {which} fold {kf}: PR-AUC refit {a_new:.4f} saved {a_old:.4f} ({time.time() - t0:.0f}s)")
    pd.DataFrame(checks).to_csv(f"{OD}/l4_{which}_check.csv", index=False)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    log(f"SHAP_L4_END {which}")


# ---------------------------------------------------------------- exposure check (saved predictions only)
def run_expo():
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = fresh(f"{DD}/expo.txt")
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(str(s))

    d = np.load("src/line4_cells_v2.npz", allow_pickle=True)
    bd_all = pd.Series(d["micro"][:, 4], index=d["h3"])
    base = {}
    for f, cols in (("img/baselines_l4v2/l4_tabpfn_oof.parquet", {"pred TabPFNv2 static+micro": "TabPFN v2"}),
                    ("img/baselines_l4v2/l4_mobley7_oof.parquet", {"pred MobleyRF 7var": "Mobley RF 7var",
                                                              "pred MobleyRF 7var+micro": "Mobley RF 7var+micro"}),
                    ("img/baselines_l4v2/l4_oof.parquet", {"pred MobleyRF static": "RF static",
                                                      "pred MobleyRF static+micro": "RF static+micro"})):
        b = pd.read_parquet(f).set_index("h3")
        for c, n in cols.items():
            base[n] = b[c]
    for name, f, pat in (("all cells", "img/preds/l4_v2/l4_A3.parquet", "pred raw+F2V A3"),
                         ("AE cells", "img/preds/l4_v2/l4ae_A3.parquet", "pred raw+F2V+AE A3")):
        D = pd.read_parquet(f).set_index("h3")
        oc = [c for c in D.columns if c.startswith(pat)]
        bd = bd_all.reindex(D.index).to_numpy()
        y = D.y.to_numpy().astype(int)
        say(f"\n######## {name}: n {len(D):,}, positives {y.sum():,}; cells with bd > 0: {(bd > 0).mean():.1%}, "
            f"holding {y[bd > 0].sum() / max(y.sum(), 1):.1%} of positives")
        q = np.nanquantile(bd[bd > 0], [0.5]) if (bd > 0).any() else [np.inf]
        for sname, m in (("all", np.ones(len(y), bool)), ("bd > 0", bd > 0), ("bd above its median (of bd>0)", bd > q[0]),
                         ("bd == 0", bd == 0)):
            if y[m].sum() == 0:
                say(f"--- {sname}: no positives")
                continue
            res = {}
            for k in np.unique(D.fold):
                mk = m & (D.fold.to_numpy() == k)
                if y[mk].sum() == 0:
                    continue
                res.setdefault("FloodHazard2Vec", []).append(np.mean([average_precision_score(y[mk], D[c].to_numpy()[mk]) for c in oc]))
                for n, s in base.items():
                    p = s.reindex(D.index).to_numpy()[mk]
                    ok = ~np.isnan(p)
                    res.setdefault(n, []).append(average_precision_score(y[mk][ok], p[ok]))
            mean = {n: float(np.mean(v)) for n, v in res.items()}
            order = sorted(mean, key=lambda n: -mean[n])
            say(f"--- {sname}: n {m.sum():,}, base rate {y[m].mean():.4f}; PR-AUC mean over folds (ours = mean of 3 seeds)")
            for n in order:
                say(f"   {n:24s} {mean[n]:.4f}   folds " + " ".join(f"{v:.3f}" for v in res[n]))
            ours = np.array(res["FloodHazard2Vec"])
            for n in order:
                if n != "FloodHazard2Vec":
                    say(f"   ours vs {n:22s} {100 * (mean['FloodHazard2Vec'] / mean[n] - 1):+.1f}%, folds won "
                        f"{(ours > np.array(res[n])).sum()}/{len(ours)}")
    open(out, "w").write("\n".join(lines) + "\nEXPO_END\n")
    log("SHAP_EXPO_END")


# ---------------------------------------------------------------- probes
def run_probe():
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from utils.line3_rp import AE_NPZ, CELLS_NPZ, TABLE_PQ
    out = fresh(f"{DD}/probe.csv")
    c = np.load(CELLS_NPZ, allow_pickle=True)
    e = np.load("src/line3_cells_abl_A3.npz", allow_pickle=True)
    ae = np.load(AE_NPZ, allow_pickle=True)
    cells = c["h3"].astype("uint64")
    rows = pd.read_parquet(TABLE_PQ, columns=["h3_l10_id", "package", "rp", "depth_ft"])
    rows = rows[(rows.package != "b3_central_dd6d19a5") & (rows.rp == 100)]
    r100 = rows.groupby("h3_l10_id").agg(package=("package", "first"), depth=("depth_ft", "max"))
    ci = np.searchsorted(cells, r100.index.to_numpy().astype("uint64"))
    keep = (cells[np.clip(ci, 0, len(cells) - 1)] == r100.index.to_numpy().astype("uint64"))
    keep &= c["found"][ci] & e[f"found_{ENC}"][ci] & (ae["count"][ci] > 0)
    r100, ci = r100[keep], ci[keep]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(ci), min(200_000, len(ci)), replace=False))
    r100, ci = r100.iloc[pick], ci[pick]
    pkg = r100.package.to_numpy()
    raw_names = [str(x) for x in c["raw_names"]]
    RAW = c["raw"][ci].astype("float64")
    F = e[f"vec_{ENC}"][ci].astype("float64")
    A = ae["vec"][ci].astype("float64")
    pub = np.load("src/tx_pubhaz5.npz", allow_pickle=True)
    pk = pub["keys"]
    pp = np.searchsorted(pk, cells[ci])
    assert (pk[pp] == cells[ci]).all()
    maps = [str(x) for x in pub["maps"]]

    def slog(v):
        return np.sign(v) * np.log1p(np.abs(v))

    targets = {"RBFS 100-yr depth (log1p ft)": (np.log1p(r100.depth.to_numpy()), None)}
    for mname in ("Pluvial_1in100", "Fluvial_1in100"):
        j = maps.index(mname)
        v = pub["D"][pp, j].astype("float64")
        ok = pub["valid"][pp, j]
        targets[f"public {mname} (log1p)"] = (np.where(ok, np.log1p(np.clip(v, 0, None)), np.nan), None)
    for rn in ("hand", "d2stream_so0", "elevation", "imp", "lc_developed", "lc_wetland", "lc_crops"):
        j = raw_names.index(rn)
        v = RAW[:, j]
        targets[rn + (" (signed log1p)" if rn in ("hand", "d2stream_so0") else "")] = (
            slog(v) if rn in ("hand", "d2stream_so0") else v, j)
    res = []
    for tname, (t, j) in targets.items():
        ok = np.isfinite(t)
        raw_in = np.delete(RAW, j, axis=1) if j is not None else RAW
        inputs = {"FloodHazard2Vec": F, "AlphaEarth": A, "raw (target removed)": raw_in,
                  "FloodHazard2Vec + AlphaEarth": np.column_stack([F, A])}
        for iname, Xi in inputs.items():
            Xi = np.nan_to_num(Xi)
            oof = np.full(len(t), np.nan)
            for h in np.unique(pkg):
                te = (pkg == h) & ok
                tr = (pkg != h) & ok
                if te.sum() < 10:
                    continue
                sc = StandardScaler().fit(Xi[tr])
                m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(sc.transform(Xi[tr]), t[tr])
                oof[te] = m.predict(sc.transform(Xi[te]))
            per = [r2(oof[(pkg == h) & ok], t[(pkg == h) & ok]) for h in np.unique(pkg) if ((pkg == h) & ok).sum() >= 10]
            m_ok = ok & np.isfinite(oof)
            res.append(dict(target=tname, input=iname, n=int(m_ok.sum()), r2_pooled=r2(oof[m_ok], t[m_ok]),
                            r2_median_pkg=float(np.median(per))))
            log(f"probe {tname:34s} {iname:30s} pooled {res[-1]['r2_pooled']:.3f} median pkg {res[-1]['r2_median_pkg']:.3f}")
    pd.DataFrame(res).to_csv(out, index=False)
    log("SHAP_PROBE_END")


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "l12":
        run_l12(int(sys.argv[2]))
    elif st == "l3":
        run_l3()
    elif st == "l4":
        run_l4(sys.argv[2])
    elif st == "expo":
        run_expo()
    elif st == "probe":
        run_probe()
    else:
        raise SystemExit(st)
