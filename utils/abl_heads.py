"""Heads for the clean label ablation (utils/pretrain_clean.py, arms A0-A3 x seeds 0-2). Same protocols, splits and
XGB settings as utils/clean_heads.py / utils/rpx_heads.py; every encoder is scored twice, raw+F2V and raw+F2V+AE.
The raw and raw+AE rows of lines 1, 2 and 4 come from img/rpx/ (identical protocol), line 3 from diag/l3/v2_raw*.csv.
  encode ARM          line-3 and line-4 cell encodings -> src/line3_cells_abl_<ARM>.npz, src/line4_cells_abl_<ARM>.npz
  l1|l2 GROUP ARM     storm4 / newproto, LOSO + Harvey, split seeds 0-2   -> img/abl/<line>_g<GROUP>_<ARM>.csv
  l4 ARM | l4ae ARM   claims, 5 folds by L5 tile (l4ae = AlphaEarth sample) -> img/abl/<l4|l4ae>_<ARM>.csv
Line 3 (l3v2 protocol) is diag/l3/l3abl.py.
Usage (from the project root):  python -m utils.abl_heads <stage> ...
"""
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("FLOODHAZARDFM_ROOT", "."))
T11 = "src/tx_hex11_3dep.npz"
OUT = "img/abl"
SEEDS = (0, 1, 2)


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def tags(arm):
    return [f"{arm}s{s}" for s in SEEDS]


def ckpt(tag):
    return f"src/f2v11_abl_{tag[:2]}_s{tag[3:]}_h128_L4.pt"


def cells(tag):
    return f"src/c11_abl_{tag[:2]}_s{tag[3:]}_cells.npz"


def arm_name(tag, ae):
    return f"raw+F2V+AE {tag}" if ae else f"raw+F2V {tag}"


def out_path(name):
    os.makedirs(OUT, exist_ok=True)
    p = f"{OUT}/{name}.csv"
    assert not os.path.exists(p), f"{p} exists, not overwriting"
    return p


def stage_encode(arm):
    import torch
    from utils.line3_rp import CELLS_NPZ
    from utils.pretrain import EDGES, encode
    for src, dst in ((CELLS_NPZ, f"src/line3_cells_abl_{arm}.npz"), ("src/line4_cells.npz", f"src/line4_cells_abl_{arm}.npz")):
        if os.path.exists(dst):
            log(f"{dst} exists"); continue
        ids = np.load(src, allow_pickle=True)["h3"].astype("uint64")
        vecs = {}
        for tag in tags(arm):
            t0 = time.time()
            v, fv = encode(ids, table=T11, edges=EDGES, ckpt=ckpt(tag))
            vecs[f"vec_{tag}"] = v.astype("float32")
            vecs[f"found_{tag}"] = fv
            log(f"encode {dst} {tag}: {fv.sum():,}/{len(ids):,} cells ({time.time() - t0:.0f}s)")
            torch.cuda.empty_cache()
        np.savez(dst + ".part.npz", h3=ids, **vecs)
        os.replace(dst + ".part.npz", dst)
        log(f"saved {dst}")
    log(f"ABL_ENCODE_END {arm}")


def run_l12(line, group_id, arm, device="cuda"):
    import xgboost as xgb
    from sklearn.metrics import average_precision_score
    from utils.f2duel import XGB, cell_rows
    from utils.micro import build_blocks, feature_matrix, load_pool
    from utils.models import metrics
    from utils.newproto import GROUPS, EXTREME, PAIRS, SEEDS as SPLIT_SEEDS, fill, held_list, load_inputs, split
    out = out_path(f"{line}_g{group_id}_{arm}")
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
    arms = {}
    for tag in tags(arm):
        c = np.load(cells(tag), allow_pickle=True)
        assert (c["h3_l10_id"] == c11["h3_l10_id"]).all(), f"cell order differs: {cells(tag)}"
        v = fill(c["vec"].astype("float64").copy())[idx]
        arms[arm_name(tag, False)] = np.column_stack([raw, v])
        arms[arm_name(tag, True)] = np.column_stack([raw, v, aev])
    log(f"{line} g{group_id} {arm}: arms {[(a, M.shape[1]) for a, M in arms.items()]}")
    rain3 = feature_matrix(blocks, np.ones(len(y), bool), cols=("rain3",))[:, -3:]
    helds = held_list(blocks, group)
    tests = [(h, PAIRS.get(h, (h,)), "LOSO") for h in helds] + [(EXTREME, (EXTREME,), "EXTREME")]
    cfg = dict(XGB, device=device, n_jobs=8)
    if line == "l1":
        cfg.update(objective="binary:logistic", eval_metric="logloss")
    rows = []
    for held, held_events, kind in tests:
        for seed in SPLIT_SEEDS:
            tr, va, te = split(blocks, group, held_events, seed)
            for name, M in arms.items():
                t0 = time.time()
                mu, sd = np.nanmean(M[tr], 0), np.nanstd(M[tr], 0)
                sd = np.where(sd == 0, 1.0, sd)
                X = np.column_stack([(M - mu) / sd, rain3]).astype("float32")
                row = dict(line=line, group=group_id, held=held, kind=kind, seed=seed, arm=name, n=int(te.sum()))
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
                log(f"{line} g{group_id} {kind:7s} {str(held):16s} seed {seed} {name:18s} {msg} ({time.time()-t0:.0f}s)")
                pd.DataFrame(rows).to_csv(out + ".part", index=False)
    os.replace(out + ".part", out)
    log(f"saved {out}")
    log(f"ABL_{line.upper()}_G{group_id}_{arm}_END")


def run_l4(arm, sample_ae=False, folds=5):
    import torch
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = out_path(f"{'l4ae' if sample_ae else 'l4'}_{arm}")
    d = np.load("src/line4_cells.npz", allow_pickle=True)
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
    rows = {}
    for tag in tags(arm):
        V = e[f"vec_{tag}"][idx]
        rows[arm_name(tag, False)] = np.column_stack([base, V])
        if sample_ae:
            rows[arm_name(tag, True)] = np.column_stack([base, V, A])
    rng = np.random.default_rng(0)                       # same tile -> fold map as utils/line4_claims.py
    ut = np.unique(d["tile"][d["found"]])
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    params = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", device="cuda",
                  max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=5)
    log(f"l4{'ae' if sample_ae else ''} {arm}: {len(y):,} cells, {held.sum():,} in label-held-out tiles")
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
        for sub, msk in (("all", done), ("label_heldout", done & held)):
            if msk.sum() == 0 or y[msk].sum() == 0:
                continue
            res.append(dict(line="l4ae" if sample_ae else "l4", arm=name, subset=sub, n=int(msk.sum()),
                            roc_auc=roc_auc_score(y[msk], oof[msk]), pr_auc=average_precision_score(y[msk], oof[msk])))
            log(f"l4 {name:18s} {sub:13s} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f}")
        pd.DataFrame(res).to_csv(out + ".part", index=False)
    os.replace(out + ".part", out)
    log(f"ABL_L4{'AE' if sample_ae else ''}_{arm}_END")


if __name__ == "__main__":
    os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
    st = sys.argv[1]
    if st == "encode":
        stage_encode(sys.argv[2])
    elif st in ("l1", "l2"):
        run_l12(st, int(sys.argv[2]), sys.argv[3])
    elif st == "l4":
        run_l4(sys.argv[2], False)
    elif st == "l4ae":
        run_l4(sys.argv[2], True)
