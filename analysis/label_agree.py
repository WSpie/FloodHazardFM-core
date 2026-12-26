"""Rank agreement of the simulated pretraining maps (src/tx_pubhaz5.npz) with the RBFS
design-storm depth, 13 packages, 10/100/500 yr. Spearman per package and return period, averaged over the return
periods of a package, then the median over packages. Output diag/l3/label_agree.csv"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", ".")); sys.path.insert(0, ".")
from utils.line3_rp import TABLE_PQ
assert not os.path.exists("diag/l3/label_agree.csv")
rows = pd.read_parquet(TABLE_PQ, columns=["h3_l10_id", "depth_ft", "rp", "package"])
rows = rows[rows.rp.isin([10, 100, 500]) & (rows.package != "b3_central_dd6d19a5")]
z = np.load("src/tx_pubhaz5.npz", allow_pickle=True); keys = z["keys"]; o = np.argsort(keys); ks = keys[o]
ids = rows.h3_l10_id.to_numpy().astype("uint64"); p = np.clip(np.searchsorted(ks, ids), 0, len(ks) - 1)
ok = ks[p] == ids; rows = rows[ok].reset_index(drop=True); D = z["D"][o[p[ok]]]
j = rows.rp.map({10: 0, 100: 1, 500: 2}).to_numpy(); i = np.arange(len(rows))
rows["pluvial"], rows["fluvial"] = D[i, j], D[i, j + 3]; rows["max"] = rows[["pluvial", "fluvial"]].max(axis=1)
r = [dict(package=k, rp=t, n=len(s), **{m: s.depth_ft.rank().corr(s[m].rank()) for m in ("pluvial", "fluvial", "max")})
     for (k, t), s in rows.groupby(["package", "rp"])]
r = pd.DataFrame(r); r.to_csv("diag/l3/label_agree.csv", index=False)
m = r.groupby("package")[["pluvial", "fluvial", "max"]].mean()
print("AGREE"); print(m.round(3).to_string()); print("median over packages", m.median().round(3).to_dict())
print("100 yr only", r[r.rp == 100][["pluvial", "fluvial", "max"]].median().round(3).to_dict())
