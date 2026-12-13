# Explainable Hotel Booking Cancellation Prediction

A machine learning web app that predicts whether a hotel booking will be cancelled and explains each prediction with LIME and SHAP.

**Live app:** _tba_ (add the Streamlit Community Cloud link once deployed)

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

Both methods explain the predicted probability of cancellation on the same 22 features. SHAP uses TreeExplainer on the probability scale; LIME uses 10,000 perturbed samples, kernel width 0.75, a Ridge surrogate (alpha 1) and quartile bins. The LIME setting was chosen on 40 development test rows that do not overlap with the 30 evaluation rows, on held-out fidelity, seed stability and runtime (`src/lime_selection.py`); agreement with SHAP was not used to choose it.

Evaluation on 30 random test rows:

| Measure | Mean | Median |
|---|---|---|
| LIME local fidelity (R²) | 0.33 | 0.30 |
| LIME R² on an independent perturbation draw | 0.29 | 0.27 |
| \|LIME surrogate − model\| at the booking | 0.054 | 0.038 |
| LIME top-3 overlap across 5 seeds | 0.84 | 0.80 |
| SHAP reconstruction error | 2.1e-09 | 1.5e-09 |
| Top-3 feature agreement | 0.69 | 0.67 |
| Directional agreement (shared features) | 1.00 | 1.00 |

Compared with the earlier LIME setting (3,000 samples), mean R² rose from 0.30 to 0.33 and held-out R² from 0.20 to 0.29, while top-3 agreement with SHAP fell slightly from 0.73 to 0.69. Figures: `reports/figures/09`–`11`.

## Limitations

- LIME's fidelity is moderate (R² around 0.3), so its weights are only a rough local guide. The model's interactions cannot be captured by an additive surrogate; wider kernels or weaker regularisation report higher R² only by explaining a less local neighbourhood or by overfitting, so they were not used.
- Some inputs, such as booking changes and country, may be updated after the booking is made.
- Explanations describe the model's behaviour, not the causes of cancellation.

## How to run

Requires Python 3.11 or newer (tested on 3.11, 3.12 and 3.13; the deployed app uses 3.12).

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

1. Unzip `data/hotel_bookings.csv.zip` into `data/`, then `pip install notebook` and run `jupyter notebook`.
2. Run notebooks `01` to `03b` in order. Notebook `03b` saves the final model to `models/`.
3. `python src/make_artifacts.py` copies the final model into `artifacts/` with the LIME/SHAP inputs and metadata the app uses (`models/` is the training output, `artifacts/` is what the app and `explain.py` load).
4. `python src/lime_selection.py` records how the LIME setting was chosen on the development rows (about 10 minutes).
5. `python src/explain.py` runs the 30-row explanation evaluation, the comparison with the previous LIME setting, the kernel-width sensitivity and the seed-stability check (about 5 minutes).
6. Run notebook `04` for the summary tables and figures, and `python src/case_details.py` for the three report cases.

All random steps use seed 42.

## Repository structure

```
explainable-ml-application/
├── app/app.py                 # Streamlit application
├── artifacts/                 # saved model, LIME and SHAP inputs, metadata
├── data/                      # raw data (zipped), train and test sets
├── experiments/               # CV, tuning, test and explanation records
├── models/                    # final model as saved by notebook 03b (copied into artifacts/)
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
│   ├── explain.py             # LIME, SHAP, agreement and the explanation evaluation
│   ├── lime_selection.py      # chooses the LIME setting on development rows
│   └── case_details.py        # details of the three cases
├── requirements.txt
└── README.md
```
