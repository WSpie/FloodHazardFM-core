"""Paired comparison across independent test units.
Units: held-out storms (subtasks 1-2, LOSO only, Harvey excluded), held-out packages (subtask 3).
For every metric and every baseline: wins / n, median paired difference (ours minus baseline, oriented so that
positive = ours better), bootstrap 95% CI of that median (10,000 resamples of units), exact two-sided Wilcoxon
signed-rank p and sign-test p. Reads the per-test CSVs written by diag/metrics2 (no retraining).
Output: diag/metrics3/paired.csv, paired_summary.txt
Usage (from the project root): python diag/metrics3/paired.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
SRC, OD = "diag/metrics2", "diag/metrics3"
os.makedirs(OD, exist_ok=True)
OURS = "FloodHazard2Vec"
RNG = np.random.default_rng(0)
lines, rows = [], []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def paired(task, group, metric, wide, sign=1.0, transform=None):
    """wide: index = unit, columns = model, values = metric. sign=-1 for lower-is-better."""
    w = wide.dropna(subset=[OURS])
    v = w if transform is None else transform(w)
    v = v * sign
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
        ps = float(binomtest(wins, n, 0.5).pvalue)
        rows.append(dict(task=task, group=group, metric=metric, baseline=b, n=n, wins=wins, ours_median=med[OURS],
                         base_median=med[b], med_diff=float(np.median(d)), ci_lo=lo, ci_hi=hi, p_wilcoxon=pw,
                         p_sign=ps))
        say(f"   vs {b:32s} median {med[b]:7.3f}  wins {wins:2d}/{n:2d}  diff {np.median(d):+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]  Wilcoxon p {pw:.3f}  sign p {ps:.3f}")


# ---------------------------------------------------------------- subtask 1
P = pd.read_csv(f"{SRC}/l1_deep_pertest.csv")
P = P[P.kind == "LOSO"]
for g, s in P.groupby("group"):
    ph = s.groupby(["model", "version", "held"])[["csi", "tss", "roc_auc", "pr_auc", "csi_best"]].mean().reset_index()
    best = ph.groupby(["model", "version"]).csi.median().reset_index()
    best = best.loc[best.groupby("model").csi.idxmax()]
    ph = ph.merge(best[["model", "version"]], on=["model", "version"])
    for m in ("csi", "tss", "roc_auc"):
        paired("subtask 1", g, m, ph.pivot(index="held", columns="model", values=m))
say()

# ---------------------------------------------------------------- subtask 2
P = pd.read_csv(f"{SRC}/deep2_pertest.csv")
P = P[P.kind == "LOSO"]
for g, s in P.groupby("group"):
    ph = s.groupby(["model", "held"])[["r2", "r2_wet", "r2_log", "spearman", "slope"]].mean().reset_index()
    for m in ("r2", "r2_wet", "spearman"):
        paired("subtask 2", g, m, ph.pivot(index="held", columns="model", values=m))
    paired("subtask 2", g, "slope (closeness to 1)", ph.pivot(index="held", columns="model", values="slope"),
           sign=-1.0, transform=lambda w: (w - 1).abs())
say()

# ---------------------------------------------------------------- subtask 3
P = pd.read_csv(f"{SRC}/deep3_pertest.csv")
ph = P.groupby(["model", "package"])[["r2", "r2_log", "spearman", "csi100_area", "resp_pred", "resp_lab",
                                      "vol_ratio"]].mean().reset_index()
for m in ("r2", "spearman", "r2_log", "csi100_area"):
    paired("subtask 3", "13 packages", m, ph.pivot(index="package", columns="model", values=m))
lab = ph[ph.model == OURS].set_index("package").resp_lab
wide = ph.pivot(index="package", columns="model", values="resp_pred")
paired("subtask 3", "13 packages", "return-period response (|log ratio to label|)", wide, sign=-1.0,
       transform=lambda w: np.log(w.div(lab, axis=0)).abs())
paired("subtask 3", "13 packages", "volume ratio (closeness to 1)",
       ph.pivot(index="package", columns="model", values="vol_ratio"), sign=-1.0,
       transform=lambda w: np.log(w.clip(lower=1e-6)).abs())

pd.DataFrame(rows).to_csv(f"{OD}/paired.csv", index=False)
open(f"{OD}/paired_summary.txt", "w").write("\n".join(lines) + "\n")
print("PAIRED_END", flush=True)
