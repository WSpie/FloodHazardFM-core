"""Final metric set per subtask: one primary metric, one guard against trivial wins,
paired statistics across storms / packages. Reads saved per-cell predictions only.
  A  subtask 2: regression target of our head (log1p / ft / sqrt), chosen on validation cells (depth MSE in ft, split
     seed 0 + first encoder seed, the tuning rule); test metrics for every target; final table with the chosen one.
  B  subtask 3: same choice; our predictions made monotone across return periods (running maximum per cell).
  C  subtask 1: CSI at 0.5 ft and 1 ft, TSS, ROC-AUC, and an "everything wet" reference row.
  D  paired statistics (ours vs every baseline) for the reported metrics.
Baselines keep the version listed in diag/metrics2/l1.csv and l2.csv.
Output: diag/metrics3/s{1,2,3}.csv, s{1,2,3}_pertest.csv, s23_targets.csv, paired_final.csv, m3_summary.txt
Usage (from the project root): python analysis/m3_fixed.py
"""
import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
FORCE = os.environ["M3_TARGET"]  # keep one target for every task instead of the validation choice
SRC, OD = "diag/metrics2", f"diag/metrics3/fixed_{FORCE}"
os.makedirs(OD, exist_ok=True)
OURS = "FloodHazard2Vec"
WET = 0.5
TARGETS = ("log1p", "ft", "sqrt")
GN = {1: "coast", 2: "inland"}
RNG = np.random.default_rng(0)
out, prow = [], []


def say(s=""):
    print(s, flush=True)
    out.append(str(s))


def r2(p, t):
    return float(1 - ((p - t) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-12))


def depth_diag(p, t):
    w = t > WET
    e = p - t
    return dict(n=len(t), r2=r2(p, t), r2_wet=r2(p[w], t[w]) if w.sum() > 2 else np.nan,
                rmse_wet=float(np.sqrt((e[w] ** 2).mean())) if w.any() else np.nan,
                bias_wet=float(e[w].mean()) if w.any() else np.nan,
                bias_deep=float(e[t > 3].mean()) if (t > 3).any() else np.nan,
                bias_shallow=float(e[t <= WET].mean()) if (t <= WET).any() else np.nan,
                spearman=float(spearmanr(p, t).correlation),
                slope=float(np.polyfit(t, p, 1)[0]) if t.std() > 0 else np.nan,
                vol_ratio=float(p.sum() / max(t.sum(), 1e-9)))


def paired(task, group, metric, wide, sign=1.0, transform=None):
    w = wide.dropna(subset=[OURS])
    v = (w if transform is None else transform(w)) * sign
    med = w.median()
    say(f"--- {task} | {group} | {metric}: n units = {len(w)}; ours median {med[OURS]:.3f}")
    for b in [c for c in w.columns if c != OURS]:
        d = (v[OURS] - v[b]).dropna().to_numpy()
        n = len(d)
        wins = int((d > 0).sum())
        boot = np.median(d[RNG.integers(0, n, (10000, n))], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        try:
            pw = float(wilcoxon(d, alternative="two-sided", method="exact" if n <= 25 else "auto").pvalue)
        except ValueError:
            pw = np.nan
        prow.append(dict(task=task, group=group, metric=metric, baseline=b, n=n, wins=wins, ours_median=med[OURS],
                         base_median=med[b], med_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p_wilcoxon=pw,
                         p_sign=float(binomtest(wins, n, 0.5).pvalue)))
        say(f"   vs {b:32s} median {med[b]:7.3f}  wins {wins:2d}/{n:2d}  diff {np.median(d):+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]  Wilcoxon p {pw:.3f}")


# ====================================================================== A. subtask 2: target of our depth head
say("=" * 30 + " A. subtask 2, regression target")
sel_rows, rows2 = [], []
sel2 = {}
for g in (1, 2):
    V = pd.concat([pd.read_csv(f"img/preds/l12_target/OursL2_{t}_g{g}.csv") for t in TARGETS], ignore_index=True)
    rule = V[(V.seed == 0) & (V.enc == "A3s0")].groupby("target").val_mse_ft.mean()
    allv = V.groupby("target").val_mse_ft.mean()
    sel2[g] = FORCE
    for t in TARGETS:
        sel_rows.append(dict(task="subtask 2", group=GN[g], target=t, val_mse_ft_rule=rule[t], val_mse_ft_all=allv[t],
                             trees_mean=V[V.target == t].trees.mean(), chosen=t == sel2[g]))
        d = pd.read_parquet(f"img/preds/l12_target/OursL2_{t}_g{g}.parquet")
        for (enc, seed, held, kind), s in d.groupby(["enc", "seed", "held", "kind"]):
            rows2.append(dict(group=GN[g], target=t, model=f"{OURS} [{t}]", held=held, kind=kind, seed=f"{enc}_{seed}",
                              **depth_diag(np.clip(s.pred.to_numpy().astype("float64"), 0, None),
                                           s.y_ft.to_numpy().astype("float64"))))
    say(f"{GN[g]}: validation depth MSE (ft^2), tuning rule (split seed 0, encoder A3s0): "
        + ", ".join(f"{t} {rule[t]:.4f}" for t in TARGETS) + f"  -> chosen {sel2[g]}   | all fits: "
        + ", ".join(f"{t} {allv[t]:.4f}" for t in TARGETS))
R2 = pd.DataFrame(rows2)
M2 = ["r2", "r2_wet", "rmse_wet", "spearman", "slope", "vol_ratio", "bias_shallow", "bias_deep"]
ph2 = R2.groupby(["group", "kind", "target", "held"])[M2].mean().reset_index()
for grp in ("coast", "inland"):
    say(f"\n{grp}: test metrics by target, median over LOSO storms (chosen on validation: {sel2[1 if grp == 'coast' else 2]})")
    say(ph2[(ph2.group == grp) & (ph2.kind == "LOSO")].groupby("target")[M2].median().round(3).to_string())
    say(f"{grp}: R2 per storm by target")
    say(ph2[(ph2.group == grp) & (ph2.kind == "LOSO")].pivot(index="held", columns="target", values="r2").round(3).to_string())
    say(f"{grp}: Harvey (auxiliary)")
    say(ph2[(ph2.group == grp) & (ph2.kind != "LOSO")].set_index("target")[M2].round(3).to_string())

# baselines, per test: deep2 (r2, r2_wet, spearman, slope, vol_ratio) + rmse_wet from l12_pertest (chosen version)
B2 = pd.read_csv(f"{SRC}/deep2_pertest.csv")
B2 = B2[B2.model != OURS]
V2 = pd.read_csv(f"{SRC}/l2.csv")
V2 = V2[V2.kind == "LOSO"][["group", "model", "version"]]
L12 = pd.read_csv(f"{SRC}/l12_pertest.csv")
L12 = L12[L12.line == 2].assign(group=lambda d: d.group.map(GN)).merge(V2, on=["group", "model", "version"])
bb = B2.groupby(["group", "kind", "model", "held"])[["r2", "r2_wet", "spearman", "slope", "vol_ratio"]].mean()
bb = bb.join(L12.groupby(["group", "kind", "model", "held"]).rmse_wet.mean()).reset_index()
S2 = []
for grp, g in (("coast", 1), ("inland", 2)):
    o = ph2[(ph2.group == grp) & (ph2.target == sel2[g])].assign(model=OURS)
    S2.append(pd.concat([o[["group", "kind", "model", "held"] + M2], bb[bb.group == grp]], ignore_index=True))
S2 = pd.concat(S2, ignore_index=True)
S2.to_csv(f"{OD}/s2_pertest.csv", index=False)
T2 = S2[S2.kind == "LOSO"].groupby(["group", "model"])[["r2", "rmse_wet", "spearman", "slope", "r2_wet", "vol_ratio"]].median()
T2["target"] = [sel2[1 if g == "coast" else 2] if m == OURS else "" for g, m in T2.index]
T2.reset_index().to_csv(f"{OD}/s2.csv", index=False)
say("\n=== subtask 2 final table (ours = validation-chosen target), median over LOSO storms")
say(T2.round(3).to_string())

# ====================================================================== B. subtask 3
say("\n" + "=" * 30 + " B. subtask 3, regression target + monotone post-processing")


def mono_tol(df, col, tol=1e-6):
    w = df.pivot_table(index="h3_l10_id", columns="rp", values=col, aggfunc="first").dropna()
    if w.shape[1] < 2 or not len(w):
        return np.nan
    return float((np.diff(w[sorted(w.columns)].to_numpy(), axis=1) >= -tol).all(axis=1).mean())


def rp_response(df, col):
    m = df.groupby("rp")[col].mean().sort_index()
    return float(m.iloc[-1] / max(m.iloc[0], 1e-9)) if len(m) > 1 else np.nan


def csi(h, t, thr=WET):
    w = t > thr
    tp, fp, fn = (h & w).sum(), (h & ~w).sum(), (~h & w).sum()
    return tp / max(tp + fp + fn, 1)


def l3_row(g, col):
    t = g.depth_ft.to_numpy().astype("float64")
    q = g[col].to_numpy().astype("float64")
    d = depth_diag(q, t)
    d.update(mono0=mono_tol(g, col), resp_pred=rp_response(g, col), resp_lab=rp_response(g, "depth_ft"))
    r100 = g.rp.to_numpy() == 100
    if r100.any():
        t1, q1 = t[r100], q[r100]
        k = int((t1 > WET).sum())
        thr = np.sort(q1)[::-1][k - 1] if k > 0 else np.inf
        d.update(csi100=csi(q1 > WET, t1), csi100_area=csi(q1 >= thr, t1), wet100_obs=float((t1 > WET).mean()),
                 wet100_pred=float((q1 > WET).mean()))
    return d


rows3, vrows = [], []
for t in TARGETS:
    for s in range(3):
        v = pd.read_csv(f"diag/l3/target_pred/{t}/A3s{s}_AE.csv")
        vrows.append(v.assign(target=t, seed=s))
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"diag/l3/target_pred/{t}/A3s{s}_AE_parts/*.parquet"))])
        for held, g in d.groupby("package"):
            g = g.sort_values(["h3_l10_id", "rp"])
            g = g.assign(pred_mono=g.groupby("h3_l10_id").pred.cummax())
            rows3.append(dict(target=t, post="raw", seed=s, package=held, **l3_row(g, "pred")))
            rows3.append(dict(target=t, post="monotone", seed=s, package=held, **l3_row(g, "pred_mono")))
V3 = pd.concat(vrows, ignore_index=True)
rule3 = V3[V3.seed == 0].groupby("target").val_mse_ft.mean()
all3 = V3.groupby("target").val_mse_ft.mean()
sel3 = FORCE
for t in TARGETS:
    sel_rows.append(dict(task="subtask 3", group="13 packages", target=t, val_mse_ft_rule=rule3[t], val_mse_ft_all=all3[t],
                         trees_mean=V3[V3.target == t].trees.mean(), chosen=t == sel3))
say("validation depth MSE (ft^2), rule (encoder A3s0): " + ", ".join(f"{t} {rule3[t]:.4f}" for t in TARGETS)
    + f"  -> chosen {sel3}   | all seeds: " + ", ".join(f"{t} {all3[t]:.4f}" for t in TARGETS))
pd.DataFrame(sel_rows).to_csv(f"{OD}/s23_targets.csv", index=False)
R3 = pd.DataFrame(rows3)
M3 = ["r2", "r2_wet", "rmse_wet", "spearman", "slope", "vol_ratio", "bias_shallow", "bias_deep", "mono0", "resp_pred",
      "resp_lab", "csi100", "csi100_area", "wet100_pred"]
pp3 = R3.groupby(["target", "post", "package"])[M3].mean().reset_index()
say("test metrics by target and post-processing, median over 13 packages")
say(pp3.groupby(["target", "post"])[M3].median().round(3).to_string())
say("R2 per package by target (monotone)")
say(pp3[pp3.post == "monotone"].pivot(index="package", columns="target", values="r2").round(3).to_string())

D3 = pd.read_csv(f"{SRC}/deep3_pertest.csv")
D3 = D3[D3.model != OURS]
L3 = pd.read_csv(f"{SRC}/l3_pertest.csv")
b3 = D3.groupby(["model", "package"])[["r2", "r2_wet", "spearman", "slope", "vol_ratio", "mono0", "resp_pred", "resp_lab",
                                       "csi100", "csi100_area", "wet100_pred"]].mean()
b3 = b3.join(L3.groupby(["model", "package"]).rmse_wet.mean()).reset_index()
o3 = pp3[(pp3.target == sel3) & (pp3.post == "monotone")].assign(model=OURS)
S3 = pd.concat([o3[["model", "package"] + M3], b3], ignore_index=True)
S3["resp_rel"] = S3.resp_pred / S3.resp_lab
S3.to_csv(f"{OD}/s3_pertest.csv", index=False)
m3 = ["r2", "spearman", "rmse_wet", "resp_rel", "resp_pred", "resp_lab", "csi100_area", "vol_ratio", "mono0", "slope"]
T3 = pd.concat([S3.groupby("model")[m3].median().add_suffix("_med"), S3.groupby("model")[m3].quantile(0.1).add_suffix("_p10"),
                S3.groupby("model")[m3].quantile(0.9).add_suffix("_p90")], axis=1)
T3["target"] = [sel3 if m == OURS else "" for m in T3.index]
T3.reset_index().to_csv(f"{OD}/s3.csv", index=False)
say("\n=== subtask 3 final table (ours = chosen target, monotone), median [P10, P90] over 13 packages")
for mdl, r in T3.iterrows():
    say(f"{mdl:32s} " + "  ".join(f"{k} {r[k + '_med']:.3f} [{r[k + '_p10']:.3f}, {r[k + '_p90']:.3f}]" for k in m3))

# ====================================================================== C. subtask 1: 0.5 ft and 1 ft
say("\n" + "=" * 30 + " C. subtask 1, thresholds 0.5 ft and 1 ft")
V1 = pd.read_csv(f"{SRC}/l1.csv")
V1 = V1[V1.kind == "LOSO"]
want = {(r.group, r.model): r.version for r in V1.itertuples()}
rows1 = []


def one(g, model, held, kind, seed, y_ft, hat, score, thr):
    y = y_ft > thr
    n = len(y)
    tp = int((hat & y).sum()); fp = int((hat & ~y).sum()); fn = int((~hat & y).sum()); tn = n - tp - fp - fn
    P, N = tp + fn, fp + tn
    rows1.append(dict(group=GN[g], model=model, held=held, kind=kind, seed=seed, thr=thr, base_rate=P / n,
                      csi=tp / max(tp + fp + fn, 1), pod=tp / max(P, 1), far=fp / max(tp + fp, 1),
                      tss=tp / max(P, 1) - fp / max(N, 1), area=(tp + fp) / max(P, 1),
                      roc_auc=roc_auc_score(y, score) if 0 < P < n else np.nan))


def base_tests(g, model, version, d, thr):
    if want.get((GN[g], model)) != version:
        return
    for (held, kind, seed), s in d.groupby(["held", "kind", "seed_key"]):
        sc = s.score.to_numpy().astype("float64")
        one(g, model, held, kind, seed, s.y_ft.to_numpy().astype("float64"), sc > thr, sc, thr)


THR2 = 1.0
for g in (1, 2):
    d = pd.read_parquet(f"img/preds/l12/OursL1t{THR2}_g{g}.parquet")
    for (enc, seed, held, kind), s in d.groupby(["enc", "seed", "held", "kind"]):
        pr = s.pred.to_numpy().astype("float64")
        one(g, OURS, held, kind, f"{enc}_{seed}", s.y_ft.to_numpy().astype("float64"), pr >= 0.5, pr, THR2)
    for mdl, name in (("SeleemRF", "RF (Seleem 2023)"), ("ZiyaRF", "RF (Ziya 2026)"), ("ZiyaXGB", "XGBoost (Ziya 2026)")):
        d = pd.read_parquet(f"img/preds/l12/{mdl}_g{g}.parquet")
        d["seed_key"] = d.seed.astype(str)
        d["score"] = d.pred.astype("float64")
        base_tests(g, name, "tuned", d, THR2)
    for pat, cols in ((f"img/baselines/pred_l12/g{g}_*.parquet",
                       {"pred SeleemRF 10": ("RF (Seleem 2023)", "published 10 trees"),
                        "pred SeleemRF 300": ("RF (Seleem 2023)", "published 300 trees")}),
                      (f"img/baselines/pred_l12_ziya/g{g}_*.parquet",
                       {"pred ZiyaRF": ("RF (Ziya 2026)", "published"),
                        "pred ZiyaXGB": ("XGBoost (Ziya 2026)", "published")})):
        for f in sorted(glob.glob(pat)):
            d = pd.read_parquet(f)
            d["seed_key"] = d.seed.astype(str)
            d["y_ft"] = np.expm1(d.y.astype("float64"))
            for col, (name, ver) in cols.items():
                d["score"] = np.expm1(d[col].astype("float64"))
                base_tests(g, name, ver, d, THR2)
    for arch, name in (("SeleemUNet", "U-Net (Seleem 2023)"), ("ZiyaUNet", "U-Net (Ziya 2026)")):
        ver = want[(GN[g], name)]
        c = ver.split("c")[-1]
        for f in sorted(glob.glob(f"img/baselines/unethex/{arch}_g{g}_t*_s*_c{c}.csv")):
            info = pd.read_csv(f).iloc[0]
            d = pd.read_parquet(f.replace(".csv", ".parquet"))
            d["held"], d["kind"], d["seed_key"] = info["held"], info["kind"], str(info["seed"])
            d["y_ft"] = np.expm1(d.y.astype("float64"))
            d["score"] = np.expm1(d.pred.astype("float64"))
            base_tests(g, name, ver, d, THR2)
A = pd.DataFrame(rows1)
m1 = ["base_rate", "csi", "pod", "far", "tss", "area", "roc_auc"]
a10 = A.groupby(["group", "kind", "model", "held"])[m1].mean().add_suffix("_10").reset_index()
D1 = pd.read_csv(f"{SRC}/l1_deep_pertest.csv")
a05 = D1.groupby(["group", "kind", "model", "held"])[m1 + ["pr_auc"]].mean().add_suffix("_05").reset_index()
S1 = a05.merge(a10, on=["group", "kind", "model", "held"], how="outer")
say("models x tests with both thresholds: "
    + S1.assign(ok=S1.csi_05.notna() & S1.csi_10.notna()).groupby(["group", "model"]).ok.agg(["sum", "size"]).to_string())
ref = S1[S1.model == OURS].assign(model="Everything wet (reference)")
ref = ref.assign(csi_05=ref.base_rate_05, csi_10=ref.base_rate_10, tss_05=0.0, tss_10=0.0, roc_auc_05=0.5, roc_auc_10=0.5,
                 pod_05=1.0, pod_10=1.0, far_05=1 - ref.base_rate_05, far_10=1 - ref.base_rate_10,
                 area_05=1 / ref.base_rate_05, area_10=1 / ref.base_rate_10, pr_auc_05=ref.base_rate_05)
S1 = pd.concat([S1, ref], ignore_index=True)
S1.to_csv(f"{OD}/s1_pertest.csv", index=False)
cols1 = [c for c in S1.columns if c not in ("group", "kind", "model", "held")]
T1 = S1[S1.kind == "LOSO"].groupby(["group", "model"])[cols1].median()
T1.reset_index().to_csv(f"{OD}/s1.csv", index=False)
say("=== subtask 1 final table, median over LOSO storms")
say(T1[["csi_05", "csi_10", "tss_05", "tss_10", "roc_auc_05", "roc_auc_10", "base_rate_05", "base_rate_10", "pod_05",
        "far_05", "area_05"]].round(3).to_string())
for grp in ("coast", "inland"):
    s = S1[(S1.group == grp) & (S1.kind == "LOSO")]
    say(f"{grp}: CSI at 1 ft per storm")
    say(s.pivot(index="held", columns="model", values="csi_10").round(3).to_string())
    say(f"{grp}: Harvey (auxiliary)")
    say(S1[(S1.group == grp) & (S1.kind != "LOSO")].set_index("model")[["csi_05", "csi_10", "tss_05", "roc_auc_05"]].round(3).to_string())

# ====================================================================== D. paired statistics for the reported metrics
say("\n" + "=" * 30 + " D. paired statistics, ours vs every baseline (positive = ours better)")
for grp in ("coast", "inland"):
    s = S1[(S1.group == grp) & (S1.kind == "LOSO") & ~S1.model.str.startswith("Everything")]
    for m in ("csi_05", "csi_10", "tss_05", "roc_auc_05"):
        paired("subtask 1", grp, m, s.pivot(index="held", columns="model", values=m))
for grp in ("coast", "inland"):
    s = S2[(S2.group == grp) & (S2.kind == "LOSO")]
    for m in ("r2", "spearman"):
        paired("subtask 2", grp, m, s.pivot(index="held", columns="model", values=m))
    paired("subtask 2", grp, "rmse_wet", s.pivot(index="held", columns="model", values="rmse_wet"), sign=-1.0)
    paired("subtask 2", grp, "slope (closeness to 1)", s.pivot(index="held", columns="model", values="slope"), sign=-1.0,
           transform=lambda w: (w - 1).abs())
for m in ("r2", "spearman", "csi100_area"):
    paired("subtask 3", "13 packages", m, S3.pivot(index="package", columns="model", values=m))
paired("subtask 3", "13 packages", "rmse_wet", S3.pivot(index="package", columns="model", values="rmse_wet"), sign=-1.0)
paired("subtask 3", "13 packages", "return-period response (closeness to label)",
       S3.pivot(index="package", columns="model", values="resp_rel"), sign=-1.0,
       transform=lambda w: np.log(w.clip(lower=1e-6)).abs())
paired("subtask 3", "13 packages", "volume ratio (closeness to 1)",
       S3.pivot(index="package", columns="model", values="vol_ratio"), sign=-1.0,
       transform=lambda w: np.log(w.clip(lower=1e-6)).abs())
pd.DataFrame(prow).to_csv(f"{OD}/paired_final.csv", index=False)
open(f"{OD}/m3_summary.txt", "w").write("\n".join(out) + "\nM3_END\n")
print("M3_END", flush=True)
