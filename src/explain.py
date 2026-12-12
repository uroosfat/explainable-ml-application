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

warnings.filterwarnings("ignore", message="X does not have valid feature names")
sys.path.insert(0, str(Path(__file__).resolve().parent))   # saved pipeline may reference src/preprocess.py

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"
SEED = 42
N_EVAL = 30            # number of random test observations to evaluate
LIME_SAMPLES = 3000    # perturbed samples LIME draws per explanation
LIME_KERNEL_WIDTH = 0.75      # lime's default is 0.75*sqrt(22) = 3.5, which is too wide here (see kernel sensitivity table)
LIME_AROUND_INSTANCE = False
LIME_DISCRETIZE = True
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
            num_features=len(self.names), num_samples=num_samples)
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
def evaluate_sample(ep, n=N_EVAL, seed=SEED):
    from preprocess import load_split
    _, _, X_test, y_test = load_split()
    idx = np.random.RandomState(seed).choice(len(X_test), n, replace=False)
    rows = []
    for k, i in enumerate(idx, 1):
        r = ep.explain(X_test.iloc[[i]])
        rows.append({"test_index": int(i), "actual": int(y_test.iloc[i]),
                     "model_prob": r["model_probability"],
                     "lime_surrogate_pred": r["lime"]["surrogate_pred"],
                     "lime_r2": r["lime"]["fidelity_r2"],
                     "shap_base": r["shap"]["base_value"],
                     "shap_reconstructed": r["shap"]["reconstructed"],
                     "shap_abs_error": r["shap"]["abs_error"],
                     "top3_agreement": r["agreement"]["top3"],
                     "directional_agreement": r["agreement"]["directional"],
                     "lime_top3": ", ".join(r["lime"]["top3"]),
                     "shap_top3": ", ".join(r["shap"]["top3"])})
        print(f"  {k}/{n} done")
    return pd.DataFrame(rows), X_test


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


def kernel_sensitivity(ep, X_test, test_indices, widths=(None, 2.0, 1.0, 0.75, 0.5)):
    """How LIME fidelity and LIME-SHAP agreement change with LIME's kernel width."""
    global LIME_KERNEL_WIDTH
    saved, out = LIME_KERNEL_WIDTH, []
    for w in widths:
        LIME_KERNEL_WIDTH = w
        ep._lime_cache = {}
        r2, ag = [], []
        for i in test_indices:
            r = ep.explain(X_test.iloc[[i]])
            r2.append(r["lime"]["fidelity_r2"]); ag.append(r["agreement"]["top3"])
        out.append({"kernel_width": "default (3.52)" if w is None else w,
                    "mean_lime_r2": np.mean(r2), "mean_top3_agreement": np.mean(ag)})
    LIME_KERNEL_WIDTH = saved
    ep._lime_cache = {}
    return pd.DataFrame(out)


def main():
    EXPERIMENTS_DIR.mkdir(exist_ok=True)
    ep = get_pipeline()
    print(f"Evaluating {N_EVAL} random test observations ...")
    df, X_test = evaluate_sample(ep)
    df.to_csv(EXPERIMENTS_DIR / "explanation_eval_30.csv", index=False)

    cols = ["lime_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]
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

    ks = kernel_sensitivity(ep, X_test, df["test_index"].tolist())
    ks.to_csv(EXPERIMENTS_DIR / "lime_kernel_sensitivity.csv", index=False)
    print("\nLIME kernel width sensitivity (same 30 observations):\n", ks.round(3))

    i = int(df.iloc[0]["test_index"])
    st, counts, jac = seed_stability(ep, X_test.iloc[[i]])
    st.to_csv(EXPERIMENTS_DIR / "seed_stability.csv", index=False)
    counts.to_csv(EXPERIMENTS_DIR / "seed_stability_counts.csv")
    print(f"\nSeed stability for test row {i} (5 LIME seeds):\n", st)
    print("\nHow often each feature was in the top 5:\n", counts)
    print(f"Mean pairwise top-3 overlap (Jaccard): {jac:.2f}")


if __name__ == "__main__":
    main()
