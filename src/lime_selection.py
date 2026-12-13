"""Choose the LIME configuration on DEVELOPMENT rows only (never on the 30 evaluation rows).

Run from the repo root:   python src/lime_selection.py
Writes experiments/lime_dev_selection.csv. Takes about 10 minutes.

Selection rule (fixed before looking at the 30 evaluation rows):
  1. Keep the explanation local: kernel width stays at 0.75. Wider kernels raise R2 only by fitting a
     near-global linear model; the surrogate's prediction for the booking itself gets worse
     (see experiments/lime_kernel_sensitivity.csv).
  2. Among the remaining settings, prefer the highest HELD-OUT fidelity (surrogate fitted on one
     perturbation draw, scored on an independent draw), as long as
       - top-3 features are stable across 5 seeds (mean Jaccard >= 0.85), and
       - one explanation takes under 0.5 s (the Streamlit app runs it live).
  3. Prefer changing sample size over changing the regulariser: a smaller Ridge alpha raises in-sample
     R2 partly by letting a ~23-parameter surrogate fit a few dozen heavily-weighted samples.
  Agreement with SHAP is recorded but NOT used to choose.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explain as E                       # noqa: E402
from preprocess import load_split         # noqa: E402

CONFIGS = (
    # (label, num_samples, kernel_width, ridge_alpha, discretizer)
    [("samples", n, 0.75, 1.0, "quartile") for n in (3000, 5000, 10000, 20000)]
    + [("kernel width", 5000, w, 1.0, "quartile") for w in (1.0, 2.0, 3.52)]
    + [("ridge alpha", 5000, 0.75, a, "quartile") for a in (0.1, 0.01)]
    + [("ridge alpha", 20000, 0.75, 0.1, "quartile")]
    + [("discretizer", 5000, 0.75, 1.0, "decile")]
)
STABILITY_ROWS = 8          # rows (from the dev set) used for the 5-seed stability check


def main():
    ep = E.get_pipeline()
    _, _, X_test, _ = load_split()
    _, dev_idx = E.dev_and_eval_indices(len(X_test))
    xts = {i: ep._transform(X_test.iloc[[i]][ep.features])[0] for i in dev_idx}
    p = {i: float(ep.clf.predict_proba(xts[i].reshape(1, -1))[0, 1]) for i in dev_idx}
    sv = {i: ep.shap_explain(xts[i])["values"] for i in dev_idx}

    rows = []
    for label, n, kw, a, disc in CONFIGS:
        t0 = time.time()
        r2, ho, err, ess, ag, dr, jac = [], [], [], [], [], [], []
        for k, i in enumerate(dev_idx):
            seeds = (0, 1, 2, 3, 4) if k < STABILITY_ROWS else ()
            d = E.lime_diagnostics(ep, xts[i], num_samples=n, kernel_width=kw, alpha=a,
                                   discretizer=disc, seeds=seeds)
            r2.append(d["r2"]); ho.append(d["r2_heldout"]); err.append(abs(d["surrogate"] - p[i]))
            ess.append(d["ess"])
            if seeds:
                jac.append(d["seed_jaccard_top3"])
            g = E.agreement(d["weights"], sv[i])
            ag.append(g["top3"])
            if g["directional"] is not None:
                dr.append(g["directional"])
        t1 = time.time()
        E._lime_draw(ep, xts[dev_idx[0]], E.SEED, n, kw, a, disc)
        sec = time.time() - t1
        row = {"varied": label, "num_samples": n, "kernel_width": kw, "ridge_alpha": a, "discretizer": disc,
               "effective_samples_median": np.median(ess), "r2_mean": np.mean(r2), "r2_median": np.median(r2),
               "r2_heldout_mean": np.mean(ho), "surrogate_abs_err_mean": np.mean(err),
               "seed_jaccard_top3_mean": np.mean(jac), "sec_per_explanation": sec,
               "top3_agreement_mean (not used to choose)": np.mean(ag),
               "directional_agreement_mean (not used to choose)": np.mean(dr)}
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()},
              f"[{time.time() - t0:.0f}s]", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(E.EXPERIMENTS_DIR / "lime_dev_selection.csv", index=False)
    print("\nSaved experiments/lime_dev_selection.csv")


if __name__ == "__main__":
    main()