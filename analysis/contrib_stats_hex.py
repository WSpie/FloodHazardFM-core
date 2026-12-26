"""F2V contribution breakdown with paired robustness checks, in-range tests only (Harvey excluded, it is OOD).
Part A: decomposition AE / F2V beyond AE / masked part / label backprop, as relative %, with
  - seeds positive (median over held tests per pretraining seed, paired)
  - held tests positive (mean over seeds per held test)
  - exact sign-flip p over held tests (one-sided, H1: gain > 0)
  - two-level bootstrap 95% CI of the relative gain (resample held tests and pretraining seeds)
Part B: ours (A3 tuned head) vs first / second external method per LOSO column, per storm, paired.
Usage (from the project root): python diag/contrib_stats.py -> diag/contrib_hex/{ {decomp.csv,vs_baselines.csv,report.txt}
"""
import glob, itertools, os
import numpy as np, pandas as pd
os.chdir(os.environ.get("FLOODHAZARDFM_ROOT", "."))
os.makedirs("diag/contrib_hex", exist_ok=True)
RNG = np.random.default_rng(0)
NB = 5000
out = []


def signflip_p(d):
    d = np.asarray(d, float)
    obs = d.mean()
    stats = [np.mean(d * np.array(s)) for s in itertools.product((1, -1), repeat=len(d))]
    return float(np.mean(np.array(stats) >= obs - 1e-12))


def decomp(P, seeds, test_name, n_label):
    """P: DataFrame held x column. Columns raw, raw+AE, raw+F2V[+AE] A{0,3}s{s}."""
    col = lambda arm, ae, s: f"raw+F2V{'+AE' if ae else ''} {arm}s{s}"
    comps = [
        ("AE alone (vs raw)", lambda s: "raw+AE", lambda s: "raw", "raw"),
        ("F2V beyond AE (A3+AE vs raw+AE)", lambda s: col("A3", 1, s), lambda s: "raw+AE", "raw+AE"),
        ("  masked part (A0+AE vs raw+AE)", lambda s: col("A0", 1, s), lambda s: "raw+AE", "raw+AE"),
        ("  label backprop (A3+AE vs A0+AE)", lambda s: col("A3", 1, s), lambda s: col("A0", 1, s), "raw+AE"),
        ("F2V without AE (A3 vs raw)", lambda s: col("A3", 0, s), lambda s: "raw", "raw"),
        ("  label backprop no AE (A3 vs A0)", lambda s: col("A3", 0, s), lambda s: col("A0", 0, s), "raw"),
    ]
    for name, fa, fb, ref in comps:
        if not all(fa(s) in P and fb(s) in P for s in seeds):
            continue
        A = np.stack([P[fa(s)].values for s in seeds], 1)   # held x seed
        B = np.stack([P[fb(s)].values for s in seeds], 1)
        R = P[ref].values
        ok = np.isfinite(A).all(1) & np.isfinite(B).all(1) & np.isfinite(R)
        A, B, R = A[ok], B[ok], R[ok]
        refmed = np.median(R)
        gain = np.mean(np.median(A, 0)) - np.mean(np.median(B, 0))
        rel = gain / refmed if refmed > 0.05 else np.nan
        seed_d = np.median(A - B, 0)
        held_d = (A - B).mean(1)
        same = fa(0) == fa(1)          # AE alone: no seed dimension
        bs = []
        for _ in range(NB):
            h = RNG.integers(0, len(A), len(A))
            s = RNG.integers(0, A.shape[1], A.shape[1])
            a, b = A[h][:, s], B[h][:, s]
            g = np.mean(np.median(a, 0)) - np.mean(np.median(b, 0))
            rm = np.median(R[h])
            bs.append(g / rm if rm > 0.05 else np.nan)
        bs = np.array(bs)
        lo, hi = (np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(rel) else (np.nan, np.nan))
        out.append(dict(test=test_name, step=name.strip(), n_held=len(A), ref_level=round(refmed, 3),
                        gain=round(gain, 4), rel_pct=round(100 * rel, 1) if np.isfinite(rel) else np.nan,
                        ci_lo=round(100 * lo, 1) if np.isfinite(lo) else np.nan,
                        ci_hi=round(100 * hi, 1) if np.isfinite(hi) else np.nan,
                        seeds_pos="-" if same else f"{int((seed_d > 0).sum())}/{len(seed_d)}",
                        held_pos=f"{int((held_d > 0).sum())}/{len(held_d)}",
                        p_signflip=round(signflip_p(held_d), 4), unit=n_label))


SEEDS = [0, 1, 2]
# ---------------- lines 1-2, LOSO only
for L, metric, lname in (("l1", "csi", "extent CSI"), ("l2", "r2_ft", "depth R2")):
    for g, gname in ((1, "coast"), (2, "inland")):
        allr = pd.concat([pd.read_csv(f"img/rpx/{L}_g{g}.csv")] +
                         [pd.read_csv(f"img/abl/{L}_g{g}_{a}.csv") for a in ("A0", "A3")])
        allr = allr[allr.kind == "LOSO"]
        P = allr.groupby(["held", "arm"])[metric].mean().unstack("arm")   # mean over split seeds
        decomp(P, SEEDS, f"{lname} {gname} LOSO", "storms")
# ---------------- line 3, 13 packages
l3 = {"raw": pd.read_csv("diag/l3/v2_raw.csv").set_index("held").r2,
      "raw+AE": pd.read_csv("diag/l3/v2_rawAE.csv").set_index("held").r2}
for f in sorted(glob.glob("diag/l3/abl/A[03]s?*.csv")):
    t = pd.read_csv(f)
    if len(t) == 13:
        l3[t.arm.iloc[0]] = t.set_index("held").r2
decomp(pd.DataFrame(l3), SEEDS, "return-period R2 (line 3)", "packages")
# ---------------- line 4: only pooled values per arm are saved (no per-fold rows) -> seeds only
for L, sub_ae in (("l4", False), ("l4ae", True)):
    allr = pd.concat([pd.read_csv(f"img/rpx/{L}.csv")] + [pd.read_csv(f"img/abl/{L}_{a}.csv") for a in ("A0", "A3")])
    S = allr[allr.subset == "all"].groupby("arm").pr_auc.mean()
    def rows(name, a, b, ref):
        if not all(x in S for x in a + b):
            return
        d = np.array([S[x] for x in a]) - (np.array([S[x] for x in b]) if len(b) == len(a) else S[b[0]])
        out.append(dict(test=f"claims PR-AUC ({'AE sample' if sub_ae else 'full sample'})", step=name,
                        n_held=np.nan, ref_level=round(S[ref], 3), gain=round(d.mean(), 4),
                        rel_pct=round(100 * d.mean() / S[ref], 1), ci_lo=np.nan, ci_hi=np.nan,
                        seeds_pos=f"{int((d > 0).sum())}/{len(d)}", held_pos="-", p_signflip=np.nan,
                        unit="pooled 5-fold (per-fold not saved)"))
    c = lambda arm, ae: [f"raw+F2V{'+AE' if ae else ''} {arm}s{s}" for s in SEEDS]
    if sub_ae:
        out.append(dict(test="claims PR-AUC (AE sample)", step="AE alone (vs raw)", ref_level=round(S["raw"], 3),
                        gain=round(S["raw+AE"] - S["raw"], 4), rel_pct=round(100 * (S["raw+AE"] / S["raw"] - 1), 1),
                        seeds_pos="-", held_pos="-", unit="pooled"))
        rows("F2V beyond AE (A3+AE vs raw+AE)", c("A3", 1), ["raw+AE"], "raw+AE")
        rows("masked part (A0+AE vs raw+AE)", c("A0", 1), ["raw+AE"], "raw+AE")
        rows("label backprop (A3+AE vs A0+AE)", c("A3", 1), c("A0", 1), "raw+AE")
    rows("F2V without AE (A3 vs raw)", c("A3", 0), ["raw"], "raw")
    rows("label backprop no AE (A3 vs A0)", c("A3", 0), c("A0", 0), "raw")
D = pd.DataFrame(out)
D.to_csv("diag/contrib_hex/decomp.csv", index=False)


# ---------------- Part B: ours vs external methods, per storm (LOSO)
def tuned(model, g):
    base = "img/tune/A3" if model.startswith("Ours") else "img/tune"
    s, f = pd.read_csv(f"{base}/{model}_g{g}_search.csv"), pd.read_csv(f"{base}/{model}_g{g}_final.csv")
    best = int(f.config.iloc[0])
    return pd.concat([s[s.config == best], f]).rename(columns={"csi_0.5": "csi"})


def unet(arch, g):
    u = pd.concat([pd.read_csv(f) for f in glob.glob(f"img/baselines/unethex/{arch}_g{g}_t*_s*_c*.csv")],
                  ignore_index=True).rename(columns={"csi_0.5": "csi"})
    s0 = u[u.seed == 0]
    m = s0.groupby("config").agg(val=("val_mse", "mean"), n=("val_mse", "size"))
    best = int(m[m.n == s0.held.nunique()].val.idxmin())
    return u[u.config == best]


def published(arm, g):
    d = pd.concat([pd.read_csv(f) for f in (f"img/baselines/l12_g{g}.csv", f"img/baselines/l12_ziya_g{g}.csv")])
    return d[d.arm == arm].rename(columns={"csi_0.5": "csi"})


def per_storm(d, met):
    return d[d.kind == "LOSO"].groupby("held")[met].mean()


CMP = [  # column, group, metric, ours model, [(label, loader)]  -- hex version
    ("extent coast LOSO", 1, "csi", "OursL1", [("SeleemRF 300 (2nd)", lambda: published("SeleemRF 300", 1)),
                                               ("ZiyaUNet hex (5th)", lambda: unet("ZiyaUNet", 1))]),
    ("extent inland LOSO", 2, "csi", "OursL1", [("ZiyaUNet hex (1st)", lambda: unet("ZiyaUNet", 2)),
                                                ("ZiyaXGB tuned (3rd)", lambda: tuned("ZiyaXGB", 2))]),
    ("depth coast LOSO", 1, "r2_ft", "OursL2", [("ZiyaUNet hex (2nd)", lambda: unet("ZiyaUNet", 1))]),
    ("depth inland LOSO", 2, "r2_ft", "OursL2", [("ZiyaUNet hex (1st)", lambda: unet("ZiyaUNet", 2)),
                                                 ("ZiyaRF tuned (2nd)", lambda: tuned("ZiyaRF", 2))]),
]
vb, per_lines = [], []
for colname, g, met, om, others in CMP:
    o = per_storm(tuned(om, g), met)
    for lab, fn in others:
        try:
            b = per_storm(fn(), met)
        except Exception as e:
            per_lines.append(f"{colname} vs {lab}: failed {e}")
            continue
        j = pd.concat([o.rename("ours"), b.rename("other")], axis=1).dropna()
        d = j.ours - j.other
        vb.append(dict(column=colname, other=lab, n_storms=len(j), ours_median=round(j.ours.median(), 3),
                       other_median=round(j.other.median(), 3),
                       ours_pct_of_other=round(100 * j.ours.median() / j.other.median(), 1),
                       storms_ours_better=f"{int((d > 0).sum())}/{len(d)}", mean_diff=round(d.mean(), 3),
                       p_signflip_2sided=round(min(1, 2 * min(signflip_p(d), signflip_p(-d))), 3)))
        per_lines.append(f"\n{colname}: ours vs {lab}\n" + j.round(3).assign(diff=d.round(3)).to_string())
V = pd.DataFrame(vb)
V.to_csv("diag/contrib_hex/vs_baselines.csv", index=False)

with open("diag/contrib_hex/report.txt", "w") as fh:
    pd.set_option("display.width", 250)
    fh.write("=== A. contribution breakdown, in-range tests only (Harvey excluded)\n")
    fh.write("rel_pct = gain / median of the reference level; CI = two-level bootstrap (held tests x pretraining seeds);\n"
             "p_signflip = exact one-sided sign-flip over held tests (mean over seeds per test); with 4 storms the\n"
             "smallest possible p is 0.0625, with 7 storms 0.0078, with 13 packages 0.0001.\n\n")
    fh.write(D.to_string(index=False) + "\n\n")
    fh.write("=== B. ours (A3 tuned head) vs external methods, per storm, LOSO\n")
    fh.write("p_signflip_2sided: exact two-sided over storms; 4 inland storms -> smallest possible p = 0.125\n\n")
    fh.write(V.to_string(index=False) + "\n")
    fh.write("\n".join(per_lines) + "\n")
print(open("diag/contrib_hex/report.txt").read())
