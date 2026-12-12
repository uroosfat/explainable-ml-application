# Explainable Hotel Booking Cancellation Prediction

A machine learning web app that predicts whether a hotel booking will be cancelled and explains each prediction with LIME and SHAP.

**Live app:** _tba_

## Problem and data

Binary classification: predict `is_canceled` from information about a booking. An explanation helps hotel staff see why a booking looks risky before acting on it.

- **Source:** Hotel Booking Demand dataset (Antonio, Almeida and Nunes, 2019), 119,390 rows
- **After cleaning:** 86,625 rows, 27.7% cancelled
- **Split:** stratified 80/20 (69,300 train, 17,325 test), seed 42
- **Features:** 22

## Method

- **Cleaning:** removed duplicates, invalid rows and columns that reveal the outcome or are not suitable inputs.
- **Leakage check:** dropped `required_car_parking_spaces`, since no training booking needing a space was cancelled.
- **Preprocessing:** fitted inside pipelines, so cross-validation folds do not leak. Rare countries are grouped.
- **Models:** logistic regression (baseline), Random Forest, XGBoost and LightGBM, compared with 5-fold stratified cross-validation.
- **Final model:** LightGBM, chosen on cross-validation ROC-AUC.

## Results

| Model (CV) | ROC-AUC | F1 |
|---|---|---|
| Logistic regression | 0.810 | 0.603 |
| Random Forest | 0.873 | 0.635 |
| XGBoost | 0.877 | 0.641 |
| LightGBM | 0.881 | 0.650 |

| Held-out test set | ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| Logistic regression | 0.806 | 0.603 | 0.509 | 0.738 | 0.731 |
| LightGBM | 0.880 | 0.652 | 0.731 | 0.589 | 0.826 |

LightGBM ranks bookings better and is more precise, but the baseline has higher recall. The gain also costs built-in interpretability, which is why LIME and SHAP are used.

## Explainability

Both methods explain the predicted probability of cancellation on the same 22 features. Evaluation on 30 random test rows:

| Measure | Mean | Median |
|---|---|---|
| LIME local fidelity (R²) | 0.30 | 0.26 |
| SHAP reconstruction error | 2.1e-09 | 1.5e-09 |
| Top-3 feature agreement | 0.73 | 0.67 |
| Directional agreement (shared features) | 1.00 | 1.00 |

## Limitations we will try improving on

- LIME fidelity is low, so its weights are only a rough local guide.
- The LIME kernel width (0.75) was compared using the same 30 test rows, so agreement may be optimistic.
- Some inputs, such as booking changes and country, can be updated after booking.
- Explanations describe the model's behaviour, not the causes of cancellation.

## How to run

Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/uroosfat/explainable-ml-application.git
cd explainable-ml-application
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

The app loads the saved files in `artifacts/` and never retrains.

### Reproducing the experiments

Unzip `data/hotel_bookings.csv.zip` into `data/`, then run `pip install notebook` and `jupyter notebook`. Run the notebooks in order, 01 to 04. After `03b`, run `python src/make_artifacts.py`. To regenerate the explanation records, run `python src/explain.py`.

## Repository structure

```
explainable-ml-application/
├── app/app.py                 # Streamlit application
├── artifacts/                 # saved model, LIME and SHAP inputs, metadata
├── data/                      # raw data (zipped), train and test sets
├── experiments/               # CV, tuning, test and explanation records
├── models/                    # final model from notebook 03b
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cleaning_split.ipynb
│   ├── 03a_preprocessing_baseline.ipynb
│   ├── 03b_blackbox_models.ipynb
│   └── 04_xai_evaluation.ipynb
├── reports/                   # figures and evaluation results
├── src/
│   ├── preprocess.py          # shared preprocessing and CV settings
│   ├── make_artifacts.py      # builds artifacts/
│   ├── explain.py             # LIME, SHAP and agreement
│   └── case_details.py        # details of the three cases
├── requirements.txt
└── README.md
```
