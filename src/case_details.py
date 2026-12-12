"""Prints feature values, LIME weights and SHAP values for the three report cases.
Reads the case rows chosen by `python src/explain.py` from experiments/explanation_cases.csv."""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from explain import ExplanationPipeline
from preprocess import load_split

ROOT = Path(__file__).resolve().parent.parent
cases = pd.read_csv(ROOT / "experiments" / "explanation_cases.csv", index_col=0)

ep = ExplanationPipeline()
_, _, X_test, _ = load_split()
for label, row in cases.iterrows():
    i = int(row["test_index"])
    r = ep.explain(X_test.iloc[[i]])
    lw, sv, fv = r["lime"]["weights"], r["shap"]["values"], r["feature_values"]
    print(f"\n=== Case {label} (test row {i}, actually cancelled: {int(row['actual'])}) ===")
    print(f"model P(cancel) = {r['model_probability']:.3f} | SHAP base = {r['shap']['base_value']:.3f} | "
          f"LIME R2 = {r['lime']['fidelity_r2']:.3f} | LIME surrogate = {r['lime']['surrogate_pred']:.3f}")
    print(f"LIME top 3: {', '.join(r['lime']['top3'])} | SHAP top 3: {', '.join(r['shap']['top3'])}")
    feats = sorted(fv, key=lambda f: -(abs(lw[f]) + abs(sv[f])))[:8]
    print(f"{'feature':32s}{'value':>14s}{'LIME wt':>10s}{'SHAP':>10s}")
    for f in feats:
        print(f"{f:32s}{str(fv[f]):>14s}{lw[f]:>10.3f}{sv[f]:>10.3f}")
