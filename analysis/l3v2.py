"""Line 3 v2: same rows, features, XGB and leave-one-package-out as clean_heads.run_l3, plus
 - package b3_central_dd6d19a5 dropped (salvaged from a bad zip, rp500 only, truncated at 10 ft);
 - predictions clipped to [0, max training depth] (raw extrapolated to 164 ft on AyishBayou);
 - per-row predictions saved; metrics: R2, R2 after removing the package mean offset, offset, Spearman, mean per-RP R2,
   and the same on cells inside our six study areas.
Usage: python diag/l3/l3v2.py <arm>   arm in raw, raw+AE, k0, k1, k2, p0, p1 -> diag/l3/v2_<arm>.csv / _pred.parquet
"""
import sys, time
import numpy as np, pandas as pd, h3, xgboost as xgb
sys.path.insert(0, ".")
from utils.f2duel import XGB
from utils.line3_rp import AE_NPZ, CELLS_NPZ, TABLE_PQ
from utils.clean_heads import L3_NPZ
arm = sys.argv[1]
dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
rows = pd.read_parquet(TABLE_PQ)
c = np.load(CELLS_NPZ, allow_pickle=True)
import os
e = np.load(os.environ.get("L3V2_NPZ", L3_NPZ), allow_pickle=True)   # L3V2_NPZ=src/line3_cells_rpx.npz for x arms
cells = c["h3"].astype("uint64")
assert (e["h3"] == cells).all()
ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
ok = c["found"][ci] & rows.atlas_24h.notna().to_numpy() & (rows.package != "b3_central_dd6d19a5").to_numpy()
rows, ci = rows[ok].reset_index(drop=True), ci[ok]
y = np.log1p(rows.depth_ft.to_numpy().astype("float64"))
micro = np.column_stack([rows[["atlas_06h", "atlas_12h", "atlas_24h"]].to_numpy(), np.log(rows.rp.to_numpy())])
raw = c["raw"][ci]
ae = np.load(AE_NPZ, allow_pickle=True)
assert (ae["h3"].astype("uint64") == cells).all()
aev = ae["vec"][ci]
M = {"raw": lambda: raw, "raw+AE": lambda: np.column_stack([raw, aev])}.get(arm, lambda: np.column_stack([raw, e[f"vec_{arm}"][ci], aev]))()
name = arm if arm in ("raw", "raw+AE") else f"raw+{dict(k='F2Vk', p='F2V11', x='F2Vx', f='F2Vflu', q='F2Vplu')[arm[0]]}+AE {arm}"
X = np.column_stack([M, micro]).astype("float32")
area_tab = pd.concat([pd.read_parquet(f"src/atlas14_area{a}.parquet", columns=["h3_l10_id"]).assign(area=a)
                      for a in range(1, 7)]).drop_duplicates("h3_l10_id")
amap = dict(zip(area_tab.h3_l10_id.to_numpy().astype("uint64"), area_tab.area.to_numpy()))
area = np.array([amap.get(int(x), 0) for x in cells])[ci]
pkg = rows.package.to_numpy()
p7 = np.array([h3.cell_to_parent(h3.int_to_str(int(x)), 7) for x in cells])
up, inv7 = np.unique(p7, return_inverse=True)
val_cell = (np.random.default_rng(0).random(len(up)) < 0.1)[inv7][ci]
def r2(q, t): return 1 - ((q - t) ** 2).sum() / ((t - t.mean()) ** 2).sum() if len(t) > 1 else np.nan
def metrics(q, t, rp, pre=""):
    d = {pre + "r2": r2(q, t), pre + "r2_noBias": r2(q - q.mean() + t.mean(), t), pre + "bias": q.mean() - t.mean()}
    if pre == "":
        d["spearman"] = pd.Series(q).rank().corr(pd.Series(t).rank())
        d["r2_within_rp"] = np.nanmean([r2(q[rp == k], t[rp == k]) for k in np.unique(rp)])
    return d
res, preds = [], []
out = f"diag/l3/v2_{arm.replace('+', '')}"
for held in sorted(np.unique(pkg)):
    t0 = time.time()
    te = pkg == held
    tr, va = ~te & ~val_cell, ~te & val_cell
    m = xgb.XGBRegressor(**dict(XGB, device=dev, n_jobs=8), random_state=0)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    q_raw = np.expm1(m.predict(X[te])).astype(float)
    q = np.clip(q_raw, 0, np.expm1(y[tr].max()))
    t, rp = np.expm1(y[te]), rows.rp.to_numpy()[te]
    row = dict(line="l3v2", arm=name, held=held, n=int(te.sum()), trees=int(m.best_iteration) + 1,
               r2_unclipped=r2(q_raw, t), **metrics(q, t, rp))
    a6 = area[te] > 0
    if a6.sum() > 1:
        row.update(n_six=int(a6.sum()), **metrics(q[a6], t[a6], rp[a6], "six_"))
    res.append(row)
    preds.append(pd.DataFrame({"h3_l10_id": rows.h3_l10_id.to_numpy()[te], "rp": rp, "package": held,
                               "area": area[te], "depth_ft": t, "pred": q}))
    print(f"{name:20s} held {held:34s} r2 {row['r2']:+.3f} noBias {row['r2_noBias']:+.3f} bias {row['bias']:+.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(res).to_csv(out + ".csv", index=False)
pd.concat(preds).to_parquet(out + "_pred.parquet")
print("L3V2_END", flush=True)
