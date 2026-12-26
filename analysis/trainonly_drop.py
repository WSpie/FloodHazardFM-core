"""What a training-only storm adds: the depth head of tasks 1 and 2 refitted without it in training.
Same data, splits, inputs and tuned configuration as utils/depth_target.py. Reference = saved fits img/preds/l12_target/OursL2_log1p_g*.parquet.
Usage: python diag/trainonly/drop.py <group> <encoder tag> <seed>   (group 1 drops May 2024, group 2 drops Halloween 2015)
"""
import os, sys, time
import numpy as np, pandas as pd
os.environ.setdefault("TUNE_ENC", "A3")
FF = os.environ.get("FLOODHAZARDFM_ROOT", ".")
sys.path.insert(0, FF); os.chdir(FF)
import utils.tune_l12 as T
import xgboost as xgb
from utils.f2duel import XGB
from utils.newproto import GROUPS, split
OUT = "diag/trainonly"; g, enc, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
DROP = {1: "May 2024", 2: "Halloween 2015"}[g]
def r2(p, t): return float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())
s = pd.read_csv(f"{T.OUT}/OursL2_g{g}_search.csv"); cfg = T.config("OursL2", int(s.groupby("config").val_loss.mean().idxmin()))
blocks, ylog, M, rain3, tests = T.load(g, True); yft = np.expm1(ylog); group = GROUPS[g]; Mx = M[enc]; del M
rows, parts = [], []
todo = [(h, e, k, True) for h, e, k in tests if str(h) != DROP]
if enc == "A3s0" and seed == 0: todo.append((tests[0][0], tests[0][1], tests[0][2], False))   # one refit with the storm: must reproduce the saved fit
for held, ev, kind, drop in todo:
    t0 = time.time(); tr, va, te = split(blocks, group, ev, seed)
    if drop:
        tr2, va2, te2 = split(blocks, group, list(ev) + [DROP], seed)
        n0 = int(tr.sum()); assert (tr2 & ~tr).sum() == 0 and tr2.sum() < n0; tr, va = tr2, va2
    mu, sd = np.nanmean(Mx[tr], 0), np.nanstd(Mx[tr], 0)
    X = np.column_stack([(Mx - mu) / np.where(sd == 0, 1.0, sd), rain3]).astype("float32")
    m = xgb.XGBRegressor(**dict(XGB, device="cuda", n_jobs=4, **cfg), random_state=seed); m.fit(X[tr], ylog[tr], eval_set=[(X[va], ylog[va])], verbose=False)
    pr = np.clip(np.expm1(m.predict(X[te])), 0, None); t = yft[te]; del X
    rows.append(dict(drop=drop, group=g, enc=enc, seed=seed, held=str(held), kind=kind, n_train=int(tr.sum()), r2_ft=r2(pr, t),
                     csi05=float(((pr > .5) & (t > .5)).sum() / max(1, ((pr > .5) | (t > .5)).sum()))))
    parts.append(pd.DataFrame(dict(drop=drop, enc=enc, seed=seed, held=str(held), kind=kind, row=np.where(te)[0].astype("int32"), y_ft=t.astype("float32"), pred=pr.astype("float32"))))
    print(time.strftime("%H:%M:%S"), g, enc, seed, held, "drop" if drop else "refit", round(rows[-1]["r2_ft"], 3), f"{time.time()-t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/drop_g{g}_{enc}_s{seed}.csv", index=False)
pd.concat(parts, ignore_index=True).to_parquet(f"{OUT}/drop_g{g}_{enc}_s{seed}.parquet", index=False); print("DROP_END", flush=True)
