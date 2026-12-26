# label-v2 copy of utils/base_tabpfn.py made by diag/l4v2/make_v2_copies.py; only paths changed.
"""TabPFN baseline for line 4 (claims), run under the line 4 split. No Flood2Vec, no AlphaEarth.

Model: TabPFN v2 (Hollmann et al. 2025, Nature, doi 10.1038/s41586-024-08328-6), the openly licensed weights
(Prior-Labs/TabPFN-v2-clf). v2 is built for at most 10,000 context rows, so for each fold the context is a balanced
sample of the training cells (5,000 claims + 5,000 non-claims), drawn DRAWS times and the probabilities averaged.
Inputs = the same columns as our raw row (13 raw channels + micro). Same 5 folds by H3 L5 tile as utils.line4_claims.

Run with the separate environment:  python -m utils.base_tabpfn [smoke]
Outputs (never overwritten): img/baselines/l4_tabpfn_metrics.csv, img/baselines/l4_tabpfn_oof.parquet
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = "img/baselines_l4v2"
CONTEXT = 10_000
DRAWS = 3
BATCH = 20_000
NAME = "TabPFNv2 static+micro"


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def run(smoke=False, folds=5):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    outdir = "logs/base_smoke" if smoke else OUT
    os.makedirs(outdir, exist_ok=True)
    out_csv = f"{outdir}/l4_tabpfn_metrics.csv"
    assert smoke or not os.path.exists(out_csv), f"{out_csv} exists, not overwriting"
    d = np.load("src/line4_cells_v2.npz", allow_pickle=True)
    ok = d["found"]
    y, tile, unseen = d["y"][ok], d["tile"][ok], d["label_unseen"][ok]
    X = np.nan_to_num(np.column_stack([d["raw"][ok], d["micro"][ok]]).astype("float32"), nan=0.0)
    rng = np.random.default_rng(0)                  # same fold assignment as utils.line4_claims.stage_head
    ut = np.unique(tile)
    fold_of_tile = dict(zip(ut, rng.integers(0, folds, len(ut))))
    fold = np.array([fold_of_tile[t] for t in tile])
    log(f"{len(y):,} cells, {X.shape[1]} columns, positive rate {y.mean():.4f}; context {CONTEXT}, draws {DRAWS}")
    oof = np.zeros(len(y), "float32")
    done = np.zeros(len(y), bool)
    res = []
    for k in range(1 if smoke else folds):
        t0 = time.time()
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        if smoke:
            te = np.random.default_rng(1).choice(te, size=40_000, replace=False)
        pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
        acc = np.zeros(len(te), "float64")
        for j in range(1 if smoke else DRAWS):
            g = np.random.default_rng(100 * k + j)
            ctx = np.concatenate([g.choice(pos, CONTEXT // 2, replace=False), g.choice(neg, CONTEXT // 2, replace=False)])
            m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda", random_state=j)
            m.fit(X[ctx], y[ctx])
            for s in range(0, len(te), BATCH):
                acc[s:s + BATCH] += m.predict_proba(X[te[s:s + BATCH]])[:, 1]
            log(f"fold {k} draw {j}: {time.time()-t0:.0f}s so far")
        oof[te] = acc / (1 if smoke else DRAWS)
        done[te] = True
        res.append(dict(row=NAME, fold=k, subset="fold", n=len(te), pos=int(y[te].sum()),
                        roc_auc=roc_auc_score(y[te], oof[te]), pr_auc=average_precision_score(y[te], oof[te])))
        log(f"fold {k}: PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f} ({time.time()-t0:.0f}s, {len(te):,} test cells)")
        pd.DataFrame(res).to_csv(out_csv, index=False)
    if not smoke:
        assert done.all()
        for sub, m_ in (("all", np.ones(len(y), bool)), ("label_unseen", unseen)):
            res.append(dict(row=NAME, fold=-1, subset=sub, n=int(m_.sum()), pos=int(y[m_].sum()),
                            roc_auc=roc_auc_score(y[m_], oof[m_]), pr_auc=average_precision_score(y[m_], oof[m_])))
            log(f"{sub:14s} PR-AUC {res[-1]['pr_auc']:.3f} ROC-AUC {res[-1]['roc_auc']:.3f}")
        pd.DataFrame(res).to_csv(out_csv, index=False)
        pd.DataFrame({"h3": d["h3"][ok], "y": y, "fold": fold, "label_unseen": unseen, f"pred {NAME}": oof}).to_parquet(
            f"{outdir}/l4_tabpfn_oof.parquet", index=False)
    log(f"saved {out_csv}")
    log("BASE_TABPFN_END")


if __name__ == "__main__":
    run(smoke=sys.argv[-1] == "smoke")
