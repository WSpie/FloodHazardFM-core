""" subtask 1 with the extent map taken from the depth head (subtask 2 head, log1p target) cut at the wet
threshold, instead of a separate classifier (the choice was confirmed on validation cells). Baselines are unchanged (diag/metrics3/s1_pertest.csv).
Ours: hat = predicted depth > threshold, score for ROC-AUC = predicted depth (same as every baseline).
Output: diag/metrics3/s1cut.csv, s1cut_pertest.csv, s1cut_paired.csv, s1cut_summary.txt
Usage (from the project root): python analysis/s1_cut.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import roc_auc_score

os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
OD = "diag/metrics3"
OURS, OLD, REF = "FloodHazard2Vec", "Ours, separate extent head", "Everything wet (reference)"
GN = {1: "coast", 2: "inland"}
RNG = np.random.default_rng(0)
out, prow, rows = [], [], []
pd.set_option("display.width", 250)


def say(s=""):
    print(s, flush=True)
    out.append(str(s))


def one(g, held, kind, seed, y_ft, score, thr):
    y = y_ft > thr
    hat = score > thr
    n = len(y)
    tp = int((hat & y).sum()); fp = int((hat & ~y).sum()); fn = int((~hat & y).sum()); tn = n - tp - fp - fn
    P, N = tp + fn, fp + tn
    rows.append(dict(group=GN[g], model=OURS, held=held, kind=kind, seed=seed, thr=thr, base_rate=P / n,
                     csi=tp / max(tp + fp + fn, 1), pod=tp / max(P, 1), far=fp / max(tp + fp, 1),
                     tss=tp / max(P, 1) - fp / max(N, 1), area=(tp + fp) / max(P, 1),
                     roc_auc=roc_auc_score(y, score) if 0 < P < n else np.nan))


for g in (1, 2):
    d = pd.read_parquet(f"img/preds/l12_target/OursL2_log1p_g{g}.parquet")
    for (enc, seed, held, kind), s in d.groupby(["enc", "seed", "held", "kind"]):
        sc = np.clip(s.pred.to_numpy().astype("float64"), 0, None)
        for thr in (0.5, 1.0):
            one(g, held, kind, f"{enc}_{seed}", s.y_ft.to_numpy().astype("float64"), sc, thr)
A = pd.DataFrame(rows)
m1 = ["base_rate", "csi", "pod", "far", "tss", "area", "roc_auc"]
new = None
for thr, suf in ((0.5, "_05"), (1.0, "_10")):
    a = A[A.thr == thr].groupby(["group", "kind", "model", "held"])[m1].mean().add_suffix(suf).reset_index()
    new = a if new is None else new.merge(a, on=["group", "kind", "model", "held"])
old = pd.read_csv(f"{OD}/s1_pertest.csv")
old["model"] = old.model.replace({OURS: OLD})
S = pd.concat([new, old], ignore_index=True)
chk = S[S.model.isin([OURS, OLD])].pivot_table(index=["group", "kind", "held"], columns="model", values="base_rate_05")
assert np.allclose(chk[OURS], chk[OLD], atol=1e-6), "the two heads were scored on different cells"
S.to_csv(f"{OD}/s1cut_pertest.csv", index=False)
cols = [c for c in S.columns if c not in ("group", "kind", "model", "held")]
T = S[S.kind == "LOSO"].groupby(["group", "model"])[cols].median()
T.reset_index().to_csv(f"{OD}/s1cut.csv", index=False)
show = ["csi_05", "csi_10", "tss_05", "tss_10", "roc_auc_05", "roc_auc_10", "pod_05", "far_05", "area_05", "area_10"]
say("=== subtask 1, ours = depth head cut at the threshold; median over LOSO storms")
say(T[show].round(3).to_string())
for grp in ("coast", "inland"):
    for m in ("csi_05", "csi_10", "tss_05", "roc_auc_05"):
        say(f"\n{grp}: {m} per storm")
        say(S[(S.group == grp) & (S.kind == "LOSO")].pivot(index="held", columns="model", values=m).round(3).to_string())
    say(f"\n{grp}: Harvey (auxiliary)")
    say(S[(S.group == grp) & (S.kind != "LOSO")].set_index("model")[["csi_05", "csi_10", "tss_05", "roc_auc_05"]].round(3).to_string())


def paired(group, metric, wide):
    w = wide.dropna(subset=[OURS])
    med = w.median()
    say(f"--- {group} | {metric}: n units = {len(w)}; ours median {med[OURS]:.3f}")
    for b in [c for c in w.columns if c != OURS]:
        d = (w[OURS] - w[b]).dropna().to_numpy()
        n = len(d)
        wins = int((d > 0).sum())
        boot = np.median(d[RNG.integers(0, n, (10000, n))], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        try:
            pw = float(wilcoxon(d, alternative="two-sided", method="exact" if n <= 25 else "auto").pvalue)
        except ValueError:
            pw = np.nan
        prow.append(dict(group=group, metric=metric, baseline=b, n=n, wins=wins, ours_median=med[OURS],
                         base_median=med[b], med_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p_wilcoxon=pw,
                         p_sign=float(binomtest(wins, n, 0.5).pvalue)))
        say(f"   vs {b:32s} median {med[b]:7.3f}  wins {wins:2d}/{n:2d}  diff {np.median(d):+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]  Wilcoxon p {pw:.3f}")


say("\n=== paired statistics, ours (depth head cut) vs every other row (positive = ours better)")
for grp in ("coast", "inland"):
    s = S[(S.group == grp) & (S.kind == "LOSO") & (S.model != REF)]
    for m in ("csi_05", "csi_10", "tss_05", "roc_auc_05"):
        paired(grp, m, s.pivot(index="held", columns="model", values=m))
pd.DataFrame(prow).to_csv(f"{OD}/s1cut_paired.csv", index=False)
open(f"{OD}/s1cut_summary.txt", "w").write("\n".join(out) + "\nS1CUT_END\n")
say("S1CUT_END")
