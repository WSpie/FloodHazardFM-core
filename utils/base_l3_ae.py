"""Line 3 baselines with the SAME inputs as our head.
As utils/base_l3.py (Seleem RF 10 / 300, Ziya RF / XGB, published settings), but the inputs are
our 13 raw channels + AlphaEarth 2023 (src/line3_ae2023.npz, the vectors raw+AE and our head use) + the line 3 micro.
Scored as the l3v2 protocol: package b3_central_dd6d19a5 dropped, predictions clipped to [0, max training depth].
Usage (from the project root): python -m utils.base_l3_ae <arm> [n_jobs]   arm in seleem10, seleem300, ziyarf, ziyaxgb
Outputs (never overwritten): img/baselines/l3ae_<arm>.csv, img/baselines/l3ae_<arm>_pred.parquet
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from utils.base_rf import log
from utils.base_ziya import RF as ZRF, XG as ZXG
from utils.line3_rp import AE_NPZ, CELLS_NPZ, TABLE_PQ, _r2

OUT = "img/baselines"
ARMS = {"seleem10": "SeleemRF 10 +AE", "seleem300": "SeleemRF 300 +AE", "ziyarf": "ZiyaRF +AE", "ziyaxgb": "ZiyaXGB +AE"}


def run(key, n_jobs):
    arm = ARMS[key]
    out_csv, out_pq = f"{OUT}/l3ae_{key}.csv", f"{OUT}/l3ae_{key}_pred.parquet"
    assert not os.path.exists(out_csv), f"{out_csv} exists, not overwriting"
    rows = pd.read_parquet(TABLE_PQ)
    c = np.load(CELLS_NPZ, allow_pickle=True)
    cells = c["h3"].astype("uint64")
    ae = np.load(AE_NPZ, allow_pickle=True)
    assert (ae["h3"].astype("uint64") == cells).all()
    ci = np.searchsorted(cells, rows.h3_l10_id.to_numpy().astype("uint64"))
    ok = c["found"][ci] & rows.atlas_24h.notna().to_numpy() & (rows.package != "b3_central_dd6d19a5").to_numpy()
    rows, ci = rows[ok].reset_index(drop=True), ci[ok]
    yft = rows.depth_ft.to_numpy().astype("float64")
    micro = np.column_stack([rows[["atlas_06h", "atlas_12h", "atlas_24h"]].to_numpy(), np.log(rows.rp.to_numpy())])
    X0 = np.nan_to_num(np.column_stack([c["raw"][ci], ae["vec"][ci], micro]).astype("float64"), nan=0.0)
    pkg, rp = rows.package.to_numpy(), rows.rp.to_numpy()
    packages = sorted(np.unique(pkg))
    log(f"l3ae {arm}: {len(rows):,} rows, {X0.shape[1]} columns, {len(packages)} held-out packages, n_jobs {n_jobs}")
    res, oof = [], np.full(len(yft), np.nan)
    for held in packages:
        t0 = time.time()
        te = pkg == held
        tr = np.where(~te)[0]
        if key.startswith("seleem"):
            fit = np.random.default_rng(0).choice(tr, size=len(tr) // 10, replace=False)
            X = X0
            m = RandomForestRegressor(n_estimators=int(arm.split()[1]), random_state=0, n_jobs=n_jobs)
        else:
            fit = tr[yft[tr] > 0]
            mu, sd = X0[fit].mean(0), X0[fit].std(0)
            X = (X0 - mu) / np.where(sd == 0, 1, sd)
            m = (RandomForestRegressor(**ZRF, random_state=0, n_jobs=n_jobs) if key == "ziyarf" else
                 xgb.XGBRegressor(**ZXG, random_state=0, n_jobs=n_jobs, tree_method="hist", device="cuda"))
        X = X.astype("float32")
        m.fit(X[fit], yft[fit])
        p = np.clip(m.predict(X[te]), 0, yft[tr].max())
        oof[te] = p
        t, rp_te = yft[te], rp[te]
        r2_rp = np.nanmean([_r2(p[rp_te == r], t[rp_te == r]) for r in np.unique(rp_te)])
        row = dict(arm=arm, held=held, n=int(te.sum()), n_fit=len(fit), r2=round(_r2(p, t), 4),
                   spearman=round(pd.Series(p).rank().corr(pd.Series(t).rank()), 4),
                   r2_within_rp=round(float(r2_rp), 4), rmse_ft=round(float(np.sqrt(np.mean((p - t) ** 2))), 4))
        res.append(row)
        log(f"l3ae: {arm:17s} held {held:34s} r2={row['r2']:+.3f} within-rp={row['r2_within_rp']:+.3f} "
            f"({time.time()-t0:.0f}s, fit rows {len(fit):,})")
        pd.DataFrame(res).to_csv(out_csv, index=False)
    pd.DataFrame({"h3_l10_id": rows.h3_l10_id.to_numpy(), "rp": rp, "package": pkg, "depth_ft": yft,
                  "pred": oof.astype("float32")}).to_parquet(out_pq, index=False)
    log(f"l3ae {arm}: median r2 over {len(res)} packages {pd.DataFrame(res).r2.median():+.3f}")
    log(f"L3AE_END {key}")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
