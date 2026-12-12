"""
make_artifacts.py: builds the artifacts/ folder the Streamlit app and src/explain.py load.

Run once from the repo root (after notebook 03b has saved models/final_model.joblib):
    python src/make_artifacts.py

Creates:
  artifacts/model.joblib            full fitted pipeline (preprocessing + final model)
  artifacts/background.csv          100 random training rows (SHAP background)
  artifacts/lime_train_sample.csv   5,000 random training rows (LIME training data)
  artifacts/metadata.json           feature order, allowed categories, numeric ranges, positive class
and copies the experiment records under the file names used in the team plan:
  experiments/cv_blackbox.csv, tuning_results.csv, model_comparison.csv, final_metrics.json
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import load_split, SEED, FEATURES, CAT_COLS, NUM_COLS, TARGET  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"


def main():
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    meta_old = {}
    if (MODELS_DIR / "model_metadata.json").exists():
        meta_old = json.load(open(MODELS_DIR / "model_metadata.json"))

    shutil.copy2(MODELS_DIR / "final_model.joblib", ARTIFACTS_DIR / "model.joblib")

    X_train, _, _, _ = load_split()
    X_train = X_train[FEATURES]
    X_train.sample(100, random_state=SEED).to_csv(ARTIFACTS_DIR / "background.csv", index=False)
    X_train.sample(5000, random_state=SEED).to_csv(ARTIFACTS_DIR / "lime_train_sample.csv", index=False)

    metadata = {
        "features": list(FEATURES),
        "categorical": list(CAT_COLS),
        "numeric": list(NUM_COLS),
        "categories": {c: sorted(X_train[c].astype(str).unique().tolist()) for c in CAT_COLS},
        "numeric_ranges": {c: [X_train[c].min().item(), X_train[c].max().item()] for c in NUM_COLS},
        "target": TARGET,
        "positive_class": "cancelled (is_canceled = 1)",
        "output_scale": "probability of cancellation (0 to 1)",
        "final_model": meta_old.get("final_model"),
        "best_params": meta_old.get("best_params"),
        "cv_roc_auc": meta_old.get("cv_roc_auc"),
        "test_metrics": meta_old.get("test_metrics"),
        "seed": SEED,
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w") as fh:
        json.dump(metadata, fh, indent=2, default=str)

    # experiment records under the names used in the team plan
    done = []
    cv_all = EXPERIMENTS_DIR / "cv_all_models.csv"
    if cv_all.exists():
        df = pd.read_csv(cv_all)
        df[~df["model"].str.contains("baseline", case=False)].to_csv(EXPERIMENTS_DIR / "cv_blackbox.csv", index=False)
        done.append("cv_blackbox.csv")
    for src, dst in [("tuning_blackbox.csv", "tuning_results.csv"), ("test_results.csv", "model_comparison.csv")]:
        if (EXPERIMENTS_DIR / src).exists():
            shutil.copy2(EXPERIMENTS_DIR / src, EXPERIMENTS_DIR / dst)
            done.append(dst)
    if meta_old.get("test_metrics"):
        with open(EXPERIMENTS_DIR / "final_metrics.json", "w") as fh:
            json.dump({"final_model": meta_old.get("final_model"), "cv_roc_auc": meta_old.get("cv_roc_auc"),
                       "test_metrics": meta_old["test_metrics"]}, fh, indent=2)
        done.append("final_metrics.json")

    print("artifacts/:", sorted(p.name for p in ARTIFACTS_DIR.iterdir()))
    print("experiments/ files written:", done)


if __name__ == "__main__":
    main()
