"""Shared preprocessing and evaluation settings for the whole project.

Owner: Uroos. Everyone else IMPORTS from this file and does not redefine anything here,
so the baseline and the black-box models are trained and scored in exactly the same way.

    from preprocess import load_split, make_preprocessor, CV, SCORING, evaluate_cv
"""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# ------------------------------------------------------------------ paths & constants
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EXPERIMENTS_DIR = ROOT / "experiments"
FIGURES_DIR = ROOT / "reports" / "figures"

SEED = 42
TARGET = "is_canceled"
POSITIVE_LABEL = "Cancelled"          # class 1

# Features removed after the leakage check in notebook 03a (fill in after the check).
DROPPED_AFTER_LEAKAGE_CHECK: list[str] = ["required_car_parking_spaces"]

# The 23 features left by notebook 02, in their original order.
_ALL_FEATURES = [
    "hotel", "lead_time", "arrival_date_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled", "reserved_room_type",
    "booking_changes", "deposit_type", "days_in_waiting_list", "customer_type", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
]
_ALL_CAT = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type", "customer_type",
]

FEATURES = [c for c in _ALL_FEATURES if c not in DROPPED_AFTER_LEAKAGE_CHECK]
CAT_COLS = [c for c in _ALL_CAT if c in FEATURES]
NUM_COLS = [c for c in FEATURES if c not in CAT_COLS]

# country has ~177 values: keep the most frequent ones (learned from the training
# data inside each fit, so no leakage), everything else becomes one "infrequent" group.
COUNTRY_MAX_CATEGORIES = 16           # top 15 countries + 1 "other" group

# ------------------------------------------------------------------ data
def load_split():
    """Return X_train, y_train, X_test, y_test from data/train.csv and data/test.csv."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]


# ------------------------------------------------------------------ preprocessing
def make_preprocessor(kind: str) -> ColumnTransformer:
    """kind="linear": scaled numbers + one-hot categories (logistic regression).
    kind="tree":   numbers unchanged + ordinal-coded categories, ONE column per
                   original feature, same names as the input. This keeps LIME and
                   SHAP explanations on the original features.
    """
    other_cats = [c for c in CAT_COLS if c != "country"]
    has_country = "country" in CAT_COLS

    if kind == "linear":
        parts = [
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), other_cats),
        ]
        if has_country:
            parts.append(("country", OneHotEncoder(
                max_categories=COUNTRY_MAX_CATEGORIES,
                handle_unknown="infrequent_if_exist", sparse_output=False), ["country"]))
        ct = ColumnTransformer(parts, verbose_feature_names_out=False)

    elif kind == "tree":
        parts = [
            ("num", "passthrough", NUM_COLS),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), other_cats),
        ]
        if has_country:
            parts.append(("country", OrdinalEncoder(
                max_categories=COUNTRY_MAX_CATEGORIES,
                handle_unknown="use_encoded_value", unknown_value=-1), ["country"]))
        ct = ColumnTransformer(parts, verbose_feature_names_out=False)

    else:
        raise ValueError('kind must be "linear" or "tree"')

    return ct.set_output(transform="pandas")


# ------------------------------------------------------------------ evaluation
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = ["roc_auc", "f1", "precision", "recall", "accuracy"]


def evaluate_cv(model, X, y, name: str) -> pd.DataFrame:
    """5-fold CV with the shared folds and metrics. Returns one row: mean and std per metric."""
    res = cross_validate(model, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
    row = {"model": name}
    for m in SCORING:
        row[f"{m}_mean"] = res[f"test_{m}"].mean()
        row[f"{m}_std"] = res[f"test_{m}"].std()
    row["fit_time_s"] = res["fit_time"].mean()
    return pd.DataFrame([row])
