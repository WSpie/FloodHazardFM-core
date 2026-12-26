"""Heads on the CLEAN Flood2Vec: 12 channels (11 + KSAT), masked reconstruction only.

Same protocols and scoring as utils/ksat_test.py (which reproduces the main-table numbers):
  l1 / l2  storm4 / newproto split, LOSO + Harvey, split seeds 0-2, XGB head on [Macro z-scored, rain3]
  l3       leave one RBFS package out, XGB on [Macro, Atlas 14 micro]
  l4       5 folds by H3 L5 tile, XGB on [raw+micro (+F2V)]; l4ae = the 312k AlphaEarth sample (+AE rows)
Arms (Macro):
  raw                 13 raw channels
  raw+AE              + AlphaEarth 2023 (128)
  raw+F2Vk+AE kN      + clean 12-channel Flood2Vec, pretraining seed N (0, 1, 2)  <- the new combined model
  raw+F2V11+AE pN     + pure 11-channel Flood2Vec (f2v11_3dep, f2v11_s1): the no-KSAT control
Line 4 full sample has no AlphaEarth, so there the arms are raw, raw+F2Vk kN, raw+F2V11 pN.

Outputs (never overwritten): img/clean/<stage>.csv; encodings src/line3_cells_clean.npz, src/line4_cells_clean.npz
Usage (from the project root):  python -m utils.clean_heads encode | l1 1|2 | l2 1|2 | l3 [arm-substring] | l4 | l4ae
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
OUT = "img/clean"
T12, T11 = "src/tx_hex12_ksat.npz", "src/tx_hex11_3dep.npz"
ENC = {"k0": (T12, "src/f2v12_ksat_s0_h128_L4.pt"), "k1": (T12, "src/f2v12_ksat_s1_h128_L4.pt"),
       "k2": (T12, "src/f2v12_ksat_s2_h128_L4.pt"),
       "p0": (T11, "src/f2v11_3dep_h128_L4.pt"), "p1": (T11, "src/f2v11_s1_h128_L4.pt")}
CELLS = {"k0": "src/c12_ksat_s0_cells.npz", "k1": "src/c12_ksat_s1_cells.npz", "k2": "src/c12_ksat_s2_cells.npz",
         "p0": "src/c11_3dep_cells.npz", "p1": "src/c11_s1_cells.npz"}
L3_NPZ, L4_NPZ = "src/line3_cells_clean.npz", "src/line4_cells_clean.npz"


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def arm_name(tag, ae=True):
    fam = "F2Vk" if tag[0] == "k" else "F2V11"
    return f"raw+{fam}+AE {tag}" if ae else f"raw+{fam} {tag}"


def out_path(name, suffix=""):
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{name}{suffix}.csv"
    assert not os.path.exists(p), f"{p} exists, not overwriting"
    return p


# ------------------------------------------------------------------ encodings for line 3 and line 4 cells
def stage_encode():
    import torch
    from utils.line3_rp import CELLS_NPZ
    from utils.pretrain import EDGES, encode
    for src, dst in ((CELLS_NPZ, L3_NPZ), ("src/line4_cells.npz", L4_NPZ)):
        assert not os.path.exists(dst), f"{dst} exists"
        ids = np.load(src, allow_pickle=True)["h3"].astype("uint64")
        vecs = {}
        for tag, (table, ckpt) in ENC.items():
            t0 = time.time()
            v, fv = encode(ids, table=table, edges=EDGES, ckpt=ckpt)
            vecs[f"vec_{tag}"] = v.astype("float32")
            vecs[f"found_{tag}"] = fv
            log(f"encode {dst} {tag}: {fv.sum():,}/{len(ids):,} cells ({time.time()-t0:.0f}s)")
            torch.cuda.empty_cache()
        np.savez(dst, h3=ids, **vecs)
        log(f"saved {dst}")
    log("ENCODE_END")


# ------------------------------------------------------------------ lines 1 and 2
def run_l12(line, group_id, device="cuda"):
    import xgboost as xgb
    from sklearn.metrics import average_precision_score
    from utils.f2duel import XGB, cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.models import metrics
    from utils.newproto import GROUPS, EXTREME, PAIRS, SEEDS, fill, held_list, load_inputs, split
    out = out_path(f"{line}_g{group_id}")
    group = GROUPS[group_id]
    pool = load_pool()
    blocks = build_blocks(pool)
    sa = pool["sa"]
    ylog = blocks["y"].numpy()
    y = ylog if line == "l2" else (np.expm1(ylog) > 0.5).astype("int8")
    base, _ = load_inputs(blocks, sa)
    idx = cell_rows(blocks, sa)
    c11 = np.load("src/c11_3dep_cells.npz", allow_pickle=True)
    ae = np.load("src/c_ae2023_cells.npz", allow_pickle=True)
    assert (ae["h3_l10_id"] == c11["h3_l10_id"]).all(), "cell order differs: AlphaEarth cache"
    aev = fill(ae["vec"].astype("float64").copy())[idx]
    raw = base["C raw_new13"]
    arms = {"raw": raw, "raw+AE": np.column_stack([raw, aev])}
    for tag, path in CELLS.items():
        c = np.load(path, allow_pickle=True)
        assert (c["h3_l10_id"] == c11["h3_l10_id"]).all(), f"cell order differs: {path}"
        v = fill(c["vec"].astype("float64").copy())[idx]
        arms[arm_name(tag)] = np.column_stack([raw, v, aev])
    log(f"{line} g{group_id}: arms {[(a, M.shape[1]) for a, M in arms.items()]}")
    rain3 = feature_matrix(blocks, np.ones(len(y), bool), cols=("rain3",))[:, -3:]
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    cfg = dict(XGB, device=device, n_jobs=8)
    if line == "l1":
        cfg.update(objective="binary:logistic", eval_metric="logloss")
    rows = []
    for held, held_events, kind in tests:
        for seed in SEEDS:
            tr, va, te = split(blocks, group, held_events, seed)
            for arm, M in arms.items():
                t0 = time.time()
                mu, sd = np.nanmean(M[tr], 0), np.nanstd(M[tr], 0)
                sd = np.where(sd == 0, 1.0, sd)
                X = np.column_stack([(M - mu) / sd, rain3]).astype("float32")
                row = dict(line=line, group=group_id, held=held, kind=kind, seed=seed, arm=arm, n=int(te.sum()))
                if line == "l2":
                    m = xgb.XGBRegressor(**cfg, random_state=seed)
                    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
                    pred = np.full(len(y), np.nan)
                    pred[te] = m.predict(X[te])
                    mt = metrics(pred, y, te)
                    row.update(r2_ft=round(mt["r2_ft"], 4), rmse_ft=round(mt["rmse_ft"], 4))
                    msg = f"r2={row['r2_ft']:+.3f}"
                else:
                    m = xgb.XGBClassifier(**cfg, random_state=seed)
                    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
                    p = m.predict_proba(X[te])[:, 1]
                    t = y[te].astype(bool)
                    hat = p >= 0.5
                    tp, fp, fn = int((hat & t).sum()), int((hat & ~t).sum()), int((~hat & t).sum())
                    row.update(csi=round(tp / max(tp + fp + fn, 1), 4),
                               pr_auc=round(average_precision_score(t, p), 4) if 0 < t.sum() < len(t) else np.nan)
                    msg = f"csi={row['csi']:.3f} pr={row['pr_auc']:.3f}"
                rows.append(row)
                log(f"{line} g{group_id} {kind:7s} {str(held):16s} seed {seed} {arm:20s} {msg} ({time.time()-t0:.0f}s)")
                pd.DataFrame(rows).to_csv(out, index=False)
    log(f"saved {out}")
    log(f"CLEAN_{line.upper()}_G{group_id}_END")


# ------------------------------------------------------------------ line 3
def run_l3(only=None, device="cuda"):
    import h3
    import xgboost as xgb
    from utils.f2duel import XGB
    from utils.line3_rp import AE_NPZ, CELLS_NPZ, TABLE_PQ, _r2
    rows = pd.read_parquet(TABLE_PQ)
    c = np.load(CELLS_NPZ, allow_pickle=True)
    e = np.load(L3_NPZ, allow_pickle=True)
    cells = c["h3"].astype("uint64")
    assert (e["h3"] == cells).all(), "line 3 clean encodings out of order"
    ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
    ok = c["found"][ci] & rows.atlas_24h.notna().to_numpy()
    rows, ci = rows[ok].reset_index(drop=True), ci[ok]
    y = np.log1p(rows.depth_ft.to_numpy().astype("float64"))
    micro = np.column_stack([rows[["atlas_06h", "atlas_12h", "atlas_24h"]].to_numpy(), np.log(rows.rp.to_numpy())])
    raw = c["raw"][ci]
    ae = np.load(AE_NPZ, allow_pickle=True)
    assert (ae["h3"].astype("uint64") == cells).all(), "AlphaEarth cell order differs"
    aev = ae["vec"][ci]
    arms = {"raw": raw, "raw+AE": np.column_stack([raw, aev])}
    for tag in ENC:
        arms[arm_name(tag)] = np.column_stack([raw, e[f"vec_{tag}"][ci], aev])
    if only:
        arms = {a: M for a, M in arms.items() if a.endswith(only) or a == only}
    out = out_path("l3", f"_{only.replace('+', '')}" if only else "")
    pkg = rows.package.to_numpy()
    parent7 = np.array([h3.cell_to_parent(h3.int_to_str(int(x)), 7) for x in cells])   # same validation rule
    up, inv7 = np.unique(parent7, return_inverse=True)
    val_cell = (np.random.default_rng(0).random(len(up)) < 0.1)[inv7][ci]
    packages = sorted(np.unique(pkg))
    log(f"l3: {len(rows):,} rows, {len(packages)} packages, arms {[(a, M.shape[1]) for a, M in arms.items()]}")
    cfg = dict(XGB, device=device, n_jobs=8)
    res = []
    for name, M in arms.items():
        X = np.column_stack([M, micro]).astype("float32")
        for held in packages:
            t0 = time.time()
            te = pkg == held
            tr, va = ~te & ~val_cell, ~te & val_cell
            m = xgb.XGBRegressor(**cfg, random_state=0)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            p, t = np.expm1(m.predict(X[te])), np.expm1(y[te])
            res.append(dict(line="l3", arm=name, held=held, n=int(te.sum()), r2_ft=round(_r2(p, t), 4)))
            log(f"l3 {name:20s} held {held:32s} r2={res[-1]['r2_ft']:+.3f} ({time.time()-t0:.0f}s)")
            pd.DataFrame(res).to_csv(out, index=False)
    log(f"saved {out}")
    log(f"CLEAN_L3_END {only or ''}")


# ------------------------------------------------------------------ line 4
def run_l4(sample_ae=False, folds=5):
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = out_path("l4ae" if sample_ae else "l4")
    d = np.load("src/line4_cells.npz", allow_pickle=True)
    e = np.load(L4_NPZ, allow_pickle=True)
    assert (e["h3"] == d["h3"].astype("uint64")).all(), "line 4 clean encodings out of order"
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
    base = np.column_stack([d["raw"][idx], d["micro"][idx]])
    rows = {"raw": base}
    if sample_ae:
        rows["raw+AE"] = np.column_stack([base, A])
    for tag in ENC:
        V = e[f"vec_{tag}"][idx]
        rows[arm_name(tag, ae=sample_ae)] = np.column_stack([base, V, A] if sample_ae else [base, V])
    rng = np.random.default_rng(0)                       # same tile -> fold map as utils/line4_claims.py
    ut = np.unique(d["tile"][d["found"]])
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cuda",
                  max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
    log(f"l4{'ae' if sample_ae else ''}: {len(y):,} cells, positive rate {y.mean():.4f}; "
        f"arms {[(a, M.shape[1]) for a, M in rows.items()]}")
    res = []
    for name, X in rows.items():
        oof = np.zeros(len(y), "float32")
        done = np.zeros(len(y), bool)
        for kf in range(folds):
            tr, te = fold != kf, fold == kf
            if te.sum() == 0 or y[te].sum() == 0:
                continue
            m = xgb.train(params, xgb.DMatrix(X[tr], label=y[tr]), num_boost_round=400)
            oof[te] = m.predict(xgb.DMatrix(X[te]))
            done |= te
            res.append(dict(line="l4ae" if sample_ae else "l4", arm=name, fold=kf, subset="fold", n=int(te.sum()),
                            roc_auc=roc_auc_score(y[te], oof[te]), pr_auc=average_precision_score(y[te], oof[te])))
        res.append(dict(line="l4ae" if sample_ae else "l4", arm=name, fold=-1, subset="all", n=int(done.sum()),
                        roc_auc=roc_auc_score(y[done], oof[done]), pr_auc=average_precision_score(y[done], oof[done])))
        log(f"l4{'ae' if sample_ae else ''} {name:20s} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f}")
        pd.DataFrame(res).to_csv(out, index=False)
    log(f"saved {out}")
    log(f"CLEAN_L4{'AE' if sample_ae else ''}_END")


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "encode":
        stage_encode()
    elif st in ("l1", "l2"):
        run_l12(st, int(sys.argv[2]))
    elif st == "l3":
        run_l3(sys.argv[2] if len(sys.argv) > 2 else None)
    elif st == "l4":
        run_l4(False)
    elif st == "l4ae":
        run_l4(True)
