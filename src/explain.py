"""
explain.py: LIME + SHAP explanation code for the saved final model.

Both methods explain the SAME quantity: the model's predicted probability of
cancellation, P(is_canceled = 1), on a 0-1 scale. Both work on the model-input
columns, which map one-to-one to the original input features.

It loads everything from artifacts/ (model.joblib, background.csv, lime_train_sample.csv,
metadata.json), so it never retrains and does not need the training data.

For the Streamlit app / the evaluation notebook:
    from explain import explain_row
    result = explain_row(one_row_dataframe)         # one row, original input features
Run the 30-observation evaluation from the repo root:
    python src/explain.py
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore", message="X does not have valid feature names")
sys.path.insert(0, str(Path(__file__).resolve().parent))   # saved pipeline may reference src/preprocess.py

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"
SEED = 42
N_EVAL = 30            # number of random test observations to evaluate
N_DEV = 40             # development rows used ONLY to choose LIME settings (disjoint from the 30 evaluation rows)

# LIME settings, chosen on the development rows (src/lime_selection.py -> experiments/lime_dev_selection.csv).
# A perturbed sample typically differs from the booking in ~9 of 22 features, so with kernel width 0.75 only
# a few dozen of the samples carry real weight. More samples raise that effective sample size, which lowers
# the surrogate's overfitting (held-out fidelity 0.19 -> 0.30 on the dev rows) and makes the top features
# more stable across seeds, without changing WHAT is explained (same kernel, same regulariser).
LIME_SAMPLES = 10000          # was 3000
LIME_KERNEL_WIDTH = 0.75      # unchanged: wider kernels fit a near-global linear model (see kernel sensitivity)
LIME_RIDGE_ALPHA = 1.0        # unchanged: lime's default Ridge(alpha=1), now passed explicitly
LIME_AROUND_INSTANCE = False  # has no effect while discretize_continuous=True (all features are then sampled as categories)
LIME_DISCRETIZE = True        # quartile bins; 'decile' was tried on the dev rows and did not help
SCALE = "probability of cancellation (0 to 1)"


def _base_name(col):
    """'cat__hotel' -> 'hotel'."""
    return col.split("__")[-1]


def _first(x):
    """Return a plain float from a scalar / array / {label: value} dict (lime versions differ)."""
    if isinstance(x, dict):
        x = x[1]
    return float(np.ravel(x)[0])


def agreement(lime_weights, shap_values, k=3):
    """Top-k agreement (shared / k) and directional agreement among the shared features."""
    top_l = sorted(lime_weights, key=lambda f: -abs(lime_weights[f]))[:k]
    top_s = sorted(shap_values, key=lambda f: -abs(shap_values[f]))[:k]
    shared = [f for f in top_l if f in top_s]
    same = [np.sign(lime_weights[f]) == np.sign(shap_values[f]) for f in shared]
    return {"top3": len(shared) / k, "shared": shared, "lime_top3": top_l, "shap_top3": top_s,
            "directional": float(np.mean(same)) if same else None}


class ExplanationPipeline:
    def __init__(self, artifacts_dir=None):
        d = Path(artifacts_dir or ARTIFACTS_DIR)
        self.pipe = joblib.load(d / "model.joblib")
        with open(d / "metadata.json") as fh:
            self.meta = json.load(fh)
        self.prep = self.pipe.named_steps["prep"]
        self.clf = self.pipe.named_steps["model"]
        self.features = self.meta["features"]

        lime_raw = pd.read_csv(d / "lime_train_sample.csv")[self.features]
        bg_raw = pd.read_csv(d / "background.csv")[self.features]
        self.Xt_lime = self._transform(lime_raw)
        self.names = [_base_name(n) for n in self.prep.get_feature_names_out()]
        self.cat_idx = [i for i, n in enumerate(self.names) if n in self.meta["categorical"]]

        # code -> readable label for every allowed category (found by encoding probe rows)
        self.cat_names = {}
        base = lime_raw.iloc[[0]]
        for i in self.cat_idx:
            col, cats = self.names[i], self.meta["categories"][self.names[i]]
            probe = pd.concat([base] * len(cats), ignore_index=True)
            probe[col] = cats
            codes = self._transform(probe)[:, i]
            labels = {int(c): str(l) for c, l in zip(codes, cats) if np.isfinite(c) and c >= 0}
            size = max(max(labels, default=0), int(np.nanmax(self.Xt_lime[:, i]))) + 1
            self.cat_names[i] = [labels.get(k, str(k)) for k in range(size)]

        self._lime_cache = {}
        self.shap_explainer = shap.TreeExplainer(
            self.clf, data=self._transform(bg_raw),
            feature_perturbation="interventional", model_output="probability")

    # ------------------------------------------------------------------ helpers
    def _transform(self, df):
        return np.asarray(self.prep.transform(df), dtype=float)

    def _lime_explainer(self, seed):
        if seed not in self._lime_cache:
            self._lime_cache[seed] = LimeTabularExplainer(
                self.Xt_lime, feature_names=self.names,
                categorical_features=self.cat_idx, categorical_names=self.cat_names,
                class_names=["not cancelled", "cancelled"], mode="classification",
                discretize_continuous=LIME_DISCRETIZE, random_state=seed,
                kernel_width=LIME_KERNEL_WIDTH, sample_around_instance=LIME_AROUND_INSTANCE)
        return self._lime_cache[seed]

    def predict_proba(self, row_df):
        return float(self.pipe.predict_proba(row_df[self.features])[0, 1])

    # ------------------------------------------------------------------ LIME
    def lime_explain(self, xt, seed=SEED, num_samples=LIME_SAMPLES):
        explainer = self._lime_explainer(seed)
        explainer.random_state.seed(seed)     # same seed + same booking = same explanation, whatever ran before
        exp = explainer.explain_instance(
            xt, self.clf.predict_proba, labels=(1,),
            num_features=len(self.names), num_samples=num_samples,
            model_regressor=Ridge(alpha=LIME_RIDGE_ALPHA, fit_intercept=True, random_state=seed))
        weights = {self.names[i]: float(w) for i, w in exp.as_map()[1]}
        return {"weights": weights, "fidelity_r2": _first(exp.score),
                "surrogate_pred": _first(exp.local_pred)}

    # ------------------------------------------------------------------ SHAP
    def shap_explain(self, xt):
        sv = self.shap_explainer.shap_values(xt.reshape(1, -1), check_additivity=False)
        if isinstance(sv, list):          # older shap: one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        vals = sv[0, :, 1] if sv.ndim == 3 else sv[0]
        base = float(np.ravel(self.shap_explainer.expected_value)[-1])
        return {"values": {n: float(v) for n, v in zip(self.names, vals)},
                "base_value": base, "reconstructed": base + float(vals.sum())}

    # ------------------------------------------------------------------ both
    def explain(self, row_df, lime_seed=SEED, num_samples=LIME_SAMPLES):
        """row_df: DataFrame with one row and the original input features."""
        row_df = row_df[self.features]
        xt = self._transform(row_df)[0]
        p_model = float(self.clf.predict_proba(xt.reshape(1, -1))[0, 1])
        lime_r = self.lime_explain(xt, lime_seed, num_samples)
        shap_r = self.shap_explain(xt)
        ag = agreement(lime_r["weights"], shap_r["values"])
        return {
            "feature_values": {f: row_df[f].iloc[0] for f in self.features},
            "model_probability": p_model,
            "scale": SCALE,
            "lime": {**lime_r, "top3": ag["lime_top3"]},
            "shap": {**shap_r, "top3": ag["shap_top3"],
                     "abs_error": abs(shap_r["reconstructed"] - p_model)},
            "agreement": {"top3": ag["top3"], "shared": ag["shared"], "directional": ag["directional"]},
        }

    # ------------------------------------------------------------------ app helpers
    def _bar_fig(self, contrib, values, title, n=10):
        import matplotlib.pyplot as plt
        items = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:n][::-1]
        labels = [f"{k} = {values[k]}" for k, _ in items]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(labels, [v for _, v in items],
                color=["#c44e52" if v > 0 else "#4c72b0" for _, v in items])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Effect on cancellation probability (red = raises, blue = lowers)")
        fig.tight_layout()
        return fig

    def lime_figure(self, result):
        return self._bar_fig(result["lime"]["weights"], result["feature_values"], "LIME: local explanation")

    def shap_figure(self, result):
        return self._bar_fig(result["shap"]["values"], result["feature_values"], "SHAP: local explanation")

    def plain_language(self, result):
        p = result["model_probability"]
        s = result["shap"]["values"]
        top = sorted(s, key=lambda k: -abs(s[k]))[:3]
        parts = [f"{k} = {result['feature_values'][k]} ({'raises' if s[k] > 0 else 'lowers'} the risk)" for k in top]
        level = "high" if p >= 0.6 else "moderate" if p >= 0.35 else "low"
        return (f"The model estimates a {p:.0%} chance that this booking will be cancelled ({level} risk). "
                f"The details that mattered most were: " + "; ".join(parts) + ". "
                "These explanations describe how the model behaves for this one booking. They show "
                "patterns the model learned from past data, not proven causes, and two explanation "
                "methods can sometimes highlight different details. Treat them as a guide, not a guarantee.")


# ====================================================================== module-level API
_EP = None


def get_pipeline():
    """Load the artifacts once and reuse them (use st.cache_resource around this in the app)."""
    global _EP
    if _EP is None:
        _EP = ExplanationPipeline()
    return _EP


def explain_row(row_df, lime_seed=SEED, num_samples=LIME_SAMPLES):
    """Runs LIME, SHAP and the agreement measures for one booking (one-row DataFrame)."""
    return get_pipeline().explain(row_df, lime_seed, num_samples)


def lime_explain(row_df, seed=SEED, num_samples=LIME_SAMPLES):
    ep = get_pipeline()
    return ep.lime_explain(ep._transform(row_df[ep.features])[0], seed, num_samples)


def shap_explain(row_df):
    ep = get_pipeline()
    return ep.shap_explain(ep._transform(row_df[ep.features])[0])


# ====================================================================== evaluation
def dev_and_eval_indices(n_test, n_eval=N_EVAL, n_dev=N_DEV, seed=SEED):
    """The 30 evaluation rows (same draw as before) and a disjoint set of development rows."""
    eval_idx = np.random.RandomState(seed).choice(n_test, n_eval, replace=False)
    rest = np.setdiff1d(np.arange(n_test), eval_idx)
    dev_idx = np.random.RandomState(seed).permutation(rest)[:n_dev]
    return [int(i) for i in eval_idx], [int(i) for i in dev_idx]


def _lime_draw(ep, xt, seed, num_samples, kernel_width, alpha, discretizer="quartile"):
    """One LIME fit on a fresh explainer that also records the perturbation data (evaluation only)."""
    e = LimeTabularExplainer(
        ep.Xt_lime, feature_names=ep.names, categorical_features=ep.cat_idx, categorical_names=ep.cat_names,
        class_names=["not cancelled", "cancelled"], mode="classification", discretize_continuous=LIME_DISCRETIZE,
        discretizer=discretizer, random_state=seed, kernel_width=kernel_width,
        sample_around_instance=LIME_AROUND_INSTANCE)
    store, base = {}, e.base
    orig = base.explain_instance_with_data

    def wrapped(data, labels, distances, label, *a, **k):
        store.update(X=data, y=labels[:, label], w=base.kernel_fn(distances))
        return orig(data, labels, distances, label, *a, **k)
    base.explain_instance_with_data = wrapped
    e.random_state.seed(seed)
    exp = e.explain_instance(xt, ep.clf.predict_proba, labels=(1,), num_features=len(ep.names),
                             num_samples=num_samples,
                             model_regressor=Ridge(alpha=alpha, fit_intercept=True, random_state=seed))
    w = store["w"]
    store.update(weights={ep.names[i]: float(v) for i, v in exp.as_map()[1]}, r2=_first(exp.score),
                 surrogate=_first(exp.local_pred), ess=float(w.sum() ** 2 / (w ** 2).sum()))
    return store


def lime_diagnostics(ep, xt, seed=SEED, num_samples=None, kernel_width=None, alpha=None,
                     discretizer="quartile", seeds=(0, 1, 2, 3, 4)):
    """In-sample R2, held-out R2 (surrogate fitted on one perturbation draw, scored on an independent
    draw of the same neighbourhood), effective sample size and top-3 stability across seeds."""
    n = num_samples or LIME_SAMPLES
    kw = LIME_KERNEL_WIDTH if kernel_width is None else kernel_width
    a = LIME_RIDGE_ALPHA if alpha is None else alpha
    A = _lime_draw(ep, xt, seed, n, kw, a, discretizer)
    B = _lime_draw(ep, xt, seed + 1000, n, kw, a, discretizer)
    m = Ridge(alpha=a, fit_intercept=True).fit(A["X"], A["y"], sample_weight=A["w"])
    heldout = m.score(B["X"][1:], B["y"][1:], sample_weight=B["w"][1:])      # row 0 is the booking itself
    tops = []
    for s_ in seeds:
        d = _lime_draw(ep, xt, s_, n, kw, a, discretizer)["weights"]
        tops.append(set(sorted(d, key=lambda f: -abs(d[f]))[:3]))
    jac = [len(p & q) / len(p | q) for i, p in enumerate(tops) for q in tops[i + 1:]] or [np.nan]
    return {"weights": A["weights"], "r2": A["r2"], "r2_heldout": float(heldout), "surrogate": A["surrogate"],
            "ess": A["ess"], "seed_jaccard_top3": float(np.mean(jac))}


def evaluate_sample(ep, n=N_EVAL, seed=SEED):
    from preprocess import load_split
    _, _, X_test, y_test = load_split()
    idx, _ = dev_and_eval_indices(len(X_test), n)
    rows = []
    for k, i in enumerate(idx, 1):
        r = ep.explain(X_test.iloc[[i]])
        dg = lime_diagnostics(ep, ep._transform(X_test.iloc[[i]][ep.features])[0])
        rows.append({"test_index": int(i), "actual": int(y_test.iloc[i]),
                     "model_prob": r["model_probability"],
                     "lime_surrogate_pred": r["lime"]["surrogate_pred"],
                     "lime_surrogate_abs_err": abs(r["lime"]["surrogate_pred"] - r["model_probability"]),
                     "lime_r2": r["lime"]["fidelity_r2"],
                     "lime_r2_heldout": dg["r2_heldout"],
                     "lime_effective_samples": dg["ess"],
                     "lime_seed_jaccard_top3": dg["seed_jaccard_top3"],
                     "shap_base": r["shap"]["base_value"],
                     "shap_reconstructed": r["shap"]["reconstructed"],
                     "shap_abs_error": r["shap"]["abs_error"],
                     "top3_agreement": r["agreement"]["top3"],
                     "directional_agreement": r["agreement"]["directional"],
                     "lime_top3": ", ".join(r["lime"]["top3"]),
                     "shap_top3": ", ".join(r["shap"]["top3"])})
        print(f"  {k}/{n} done")
    return pd.DataFrame(rows), X_test


def compare_with_previous_setting(ep, X_test, idx, old_samples=3000):
    """Same 30 rows: previous LIME setting (3000 samples) vs the current one. Reporting only."""
    out = []
    for label, n_s in [(f"previous ({old_samples} samples)", old_samples), (f"current ({LIME_SAMPLES} samples)", LIME_SAMPLES)]:
        rows = []
        for i in idx:
            xt = ep._transform(X_test.iloc[[i]][ep.features])[0]
            p = float(ep.clf.predict_proba(xt.reshape(1, -1))[0, 1])
            dg = lime_diagnostics(ep, xt, num_samples=n_s)
            ag = agreement(dg["weights"], ep.shap_explain(xt)["values"])
            rows.append([dg["r2"], dg["r2_heldout"], abs(dg["surrogate"] - p), dg["seed_jaccard_top3"],
                         ag["top3"], ag["directional"]])
        a = pd.DataFrame(rows, columns=["r2", "r2_heldout", "surrogate_abs_err", "seed_jaccard_top3",
                                        "top3_agreement", "directional_agreement"])
        out.append({"setting": label, **{f"{c}_mean": a[c].mean() for c in a},
                    "r2_median": a["r2"].median(), "r2_min": a["r2"].min(), "r2_max": a["r2"].max()})
    return pd.DataFrame(out)


def seed_stability(ep, row_df, seeds=(0, 1, 2, 3, 4)):
    tops, rows = [], []
    for s in seeds:
        r = ep.lime_explain(ep._transform(row_df[ep.features])[0], seed=s)
        top = sorted(r["weights"], key=lambda k: -abs(r["weights"][k]))[:5]
        tops.append(top)
        rows.append({"seed": s, "lime_r2": r["fidelity_r2"], "top5": ", ".join(top)})
    counts = pd.Series([f for t in tops for f in t]).value_counts().rename("times_in_top5")
    jac = [len(set(a[:3]) & set(b[:3])) / len(set(a[:3]) | set(b[:3]))
           for i, a in enumerate(tops) for b in tops[i + 1:]]
    return pd.DataFrame(rows), counts, float(np.mean(jac))


def kernel_sensitivity(ep, X_test, rows, widths=(None, 2.0, 1.0, 0.75, 0.5)):
    """How LIME changes with its kernel width (run on the development rows)."""
    out = []
    for w in widths:
        kw = (0.75 * np.sqrt(len(ep.names))) if w is None else w
        r2, ho, err, ag = [], [], [], []
        for i in rows:
            xt = ep._transform(X_test.iloc[[i]][ep.features])[0]
            p = float(ep.clf.predict_proba(xt.reshape(1, -1))[0, 1])
            dg = lime_diagnostics(ep, xt, kernel_width=kw, seeds=())
            r2.append(dg["r2"]); ho.append(dg["r2_heldout"]); err.append(abs(dg["surrogate"] - p))
            ag.append(agreement(dg["weights"], ep.shap_explain(xt)["values"])["top3"])
        out.append({"kernel_width": f"default ({kw:.2f})" if w is None else w, "mean_lime_r2": np.mean(r2),
                    "mean_lime_r2_heldout": np.mean(ho), "mean_surrogate_abs_err": np.mean(err),
                    "mean_top3_agreement": np.mean(ag)})
    return pd.DataFrame(out)


def main():
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    ep = get_pipeline()
    print(f"LIME: {LIME_SAMPLES} samples, kernel width {LIME_KERNEL_WIDTH}, Ridge alpha {LIME_RIDGE_ALPHA}")
    print(f"Evaluating {N_EVAL} random test observations ...")
    df, X_test = evaluate_sample(ep)
    df.to_csv(EXPERIMENTS_DIR / "explanation_eval_30.csv", index=False)

    cols = ["lime_r2", "lime_r2_heldout", "lime_surrogate_abs_err", "lime_seed_jaccard_top3",
            "shap_abs_error", "top3_agreement", "directional_agreement"]
    summ = df[cols].agg(["mean", "median", "min", "max"]).T
    summ.to_csv(EXPERIMENTS_DIR / "explanation_eval_30_summary.csv")
    print("\nSummary over", N_EVAL, "observations:\n", summ.round(4))

    # case 1: best combination of high LIME fidelity and strong LIME-SHAP agreement
    c1 = df.sort_values(["top3_agreement", "lime_r2"], ascending=False).iloc[0]
    rest = df[df["test_index"] != c1["test_index"]]
    c2 = rest.sort_values("lime_r2").iloc[0]                       # lowest LIME fidelity
    rest = rest[rest["test_index"] != c2["test_index"]]
    c3 = rest.sort_values(["top3_agreement", "lime_r2"]).iloc[0]  # weakest agreement
    cases = {"1_high_fidelity_strong_agreement": c1, "2_low_fidelity": c2,
             "3_substantial_disagreement": c3}
    case_df = pd.DataFrame(cases).T
    case_df.to_csv(EXPERIMENTS_DIR / "explanation_cases.csv")
    print("\nRepresentative cases:\n", case_df[["test_index", "model_prob", "lime_r2",
                                              "top3_agreement", "lime_top3", "shap_top3"]])

    cmp = compare_with_previous_setting(ep, X_test, df["test_index"].tolist())
    cmp.to_csv(EXPERIMENTS_DIR / "lime_setting_comparison.csv", index=False)
    print("\nPrevious vs current LIME setting (same 30 rows):\n", cmp.round(3).T)

    _, dev_idx = dev_and_eval_indices(len(X_test))
    ks = kernel_sensitivity(ep, X_test, dev_idx)
    ks.to_csv(EXPERIMENTS_DIR / "lime_kernel_sensitivity.csv", index=False)
    print("\nLIME kernel width sensitivity (development rows):\n", ks.round(3))

    i = int(df.iloc[0]["test_index"])
    st, counts, jac = seed_stability(ep, X_test.iloc[[i]])
    st.to_csv(EXPERIMENTS_DIR / "seed_stability.csv", index=False)
    counts.to_csv(EXPERIMENTS_DIR / "seed_stability_counts.csv")
    print(f"\nSeed stability for test row {i} (5 LIME seeds):\n", st)
    print("\nHow often each feature was in the top 5:\n", counts)
    print(f"Mean pairwise top-3 overlap (Jaccard): {jac:.2f}")


if __name__ == "__main__":
    main()