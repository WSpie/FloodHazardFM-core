"""Task 4 label: claims label per H3 L10 cell from the building table.
Source: the building table with matched claims (private, not distributed). Each structure has claim_y:
  '1' = NFIP claim matched to the rooftop (106,231), '0' = sampled null, i.e. stand-in for an insured building
  without a claim (2,583,386), NULL = not sampled, must stay unlabelled (5.9M). In TX_Binary_new_30m.tif the NULLs
  were burned as 0 (verified diag/shap/null_check.txt), so v1 negatives were every non-claim building.
v2 per H3 L10 cell (structure centroid -> cell): y = 1 if any claim structure; y = 0 if no claim structure and at
  least one sampled-null structure; otherwise unlabelled. Cells keep the v1 features (src/line4_cells.npz); labelled
  v2 cells outside the v1 cell list have no features and are dropped (counted below).
Outputs (never overwritten): src/line4_label_v2.parquet, src/line4_cells_v2.npz, diag/l4v2/label_v2.txt
Usage (from the project root): python analysis/build_label_v2.py
"""
import os
import time

import h3
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer

os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
G = "/path/to/buildings/structure_gdf_w_nulls_3083.gpkg"
LAB, NPZ, TXT = "src/line4_label_v2.parquet", "src/line4_cells_v2.npz", "diag/l4v2/label_v2.txt"
for p in (LAB, NPZ, TXT):
    assert not os.path.exists(p), f"{p} exists, not overwriting"
out = []


def say(s=""):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
    out.append(str(s))


g = pyogrio.read_dataframe(G, columns=["claim_y"], where="claim_y IS NOT NULL")
say(f"structures with claim_y set: {len(g):,}; values {g.claim_y.value_counts().to_dict()}")
cy = g.claim_y.astype(int).to_numpy()
c = g.geometry.centroid
lon, lat = Transformer.from_crs("EPSG:3083", "EPSG:4326", always_xy=True).transform(c.x.to_numpy(), c.y.to_numpy())
del g, c
cells = np.fromiter((h3.str_to_int(h3.latlng_to_cell(la, lo, 10)) for la, lo in zip(lat, lon)), dtype="uint64",
                    count=len(lat))
lab = pd.DataFrame(dict(h3=cells, claim=(cy == 1).astype("int32"), null=(cy == 0).astype("int32")))
lab = lab.groupby("h3")[["claim", "null"]].sum().reset_index()
lab.columns = ["h3", "n_claim", "n_null"]
lab["y"] = (lab.n_claim > 0).astype("int8")
lab.to_parquet(LAB, index=False)
say(f"v2 labelled cells {len(lab):,}; positive {int(lab.y.sum()):,} ({lab.y.mean():.4f}); "
    f"cells with both claim and null structures {int(((lab.n_claim > 0) & (lab.n_null > 0)).sum()):,}")

d = np.load("src/line4_cells.npz", allow_pickle=True)
keep = ["h3", "found", "y", "n_pos", "n_valid", "tile", "label_unseen", "raw", "raw_names", "micro", "micro_names"]
D = {k: d[k] for k in keep}
ids = D["h3"].astype("uint64")
s = lab.set_index("h3")
m = pd.Series(np.arange(len(ids)), index=ids)
inv1 = s.index.isin(m.index)
say(f"v2 labelled cells in the v1 cell list: {inv1.sum():,} / {len(s):,} ({inv1.mean():.2%}); "
    f"dropped (no features): {(~inv1).sum():,} cells, {int(s.y[~inv1].sum()):,} of them positive")
row = m.reindex(s.index[inv1]).to_numpy()
lab2 = np.zeros(len(ids), bool)
lab2[row] = True
y2 = np.zeros(len(ids), "int8")
y2[row] = s.y[inv1].to_numpy()
npos = np.zeros(len(ids), "int32")
npos[row] = s.n_claim[inv1].to_numpy()
nval = np.zeros(len(ids), "int64")
nval[row] = (s.n_claim + s.n_null)[inv1].to_numpy()
f1 = D["found"]
f2 = f1 & lab2
say(f"v1: {f1.sum():,} cells with features, positive {int(D['y'][f1].sum()):,} ({D['y'][f1].mean():.4f})")
say(f"v2: {f2.sum():,} cells with features, positive {int(y2[f2].sum()):,} ({y2[f2].mean():.4f})")
y1 = D["y"]
say("v1 -> v2 on cells with features (rows v1 label, columns v2: 0, 1, unlabelled):")
v2c = np.where(f2, y2.astype(int), -1)
say(pd.crosstab(pd.Series(y1[f1], name="v1"), pd.Series(v2c[f1], name="v2")).to_string())
D.update(found_v1=f1, y_v1=y1, found=f2, y=y2, n_pos=npos, n_valid=nval)
np.savez(NPZ.replace(".npz", ".part.npz"), **D)
os.replace(NPZ.replace(".npz", ".part.npz"), NPZ)
open(TXT, "w").write("\n".join(out) + "\nLABEL_V2_END\n")
say("LABEL_V2_END")
