# ✈️ Aircraft Predictive Maintenance AI

End-to-end machine learning project that estimates the **Remaining Useful Life (RUL)** of a turbofan
engine from sensor readings, explains each prediction with **SHAP**, classifies maintenance **risk**,
and presents everything in an interactive **Gradio** dashboard with downloadable reports.

> ⚠️ **Limitation:** trained on *simulated* NASA C-MAPSS data, not live aircraft telemetry.
> This is a research / decision-support prototype, **not** a certified aviation maintenance system.

## Screenshots

| Engine prediction + SHAP | Batch monitoring |
|---|---|
| ![Prediction](screenshots/tab_a_prediction.png) | ![Batch](screenshots/tab_b_batch.png) |

| Analytics | PDF report |
|---|---|
| ![Analytics](screenshots/tab_c_analytics.png) | ![Report](screenshots/pdf_report.png) |

## Problem

Fixed-schedule maintenance ignores that two engines with the same number of flight cycles can be in very
different condition. Using sensor data, we predict how many operating cycles an engine has left so that
maintenance can be planned according to actual condition.

## Pipeline

```
NASA C-MAPSS FD001 → preprocessing & feature selection → ML models (RF / GB / XGBoost)
        → evaluation (MAE, RMSE, R²) → SHAP explainability → Gradio app (RUL, risk, analytics, reports)
```

## Method

- **Data:** FD001, 100 training engines and 100 test engines, 21 sensors per cycle.
- **Features:** 14 informative sensors (`s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`).
  Seven constant/near-constant sensors and the operating-condition columns were dropped.
- **Target:** RUL = (last cycle of the engine − current cycle), **capped at 125**. Early in life the sensors
  show no visible degradation, so distinguishing 200 from 180 remaining cycles is unlearnable noise;
  capping makes the target match what the sensors can show (standard practice on C-MAPSS).
- **Split:** by **engine**, not by row, to avoid leakage between highly correlated rows of the same engine.
  20 training engines were held out for validation.
- **Models:** mean baseline, Random Forest, Gradient Boosting, XGBoost. XGBoost was tuned with
  `RandomizedSearchCV` + `GroupKFold`, then re-trained on all 100 training engines.
- **Test protocol:** the last recorded cycle of each of the 100 NASA test engines.

## Results

| Model | Split | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (mean) | validation | 36.93 | 41.72 | 0.000 |
| Random Forest | validation | 12.31 | 17.01 | 0.834 |
| Gradient Boosting | validation | 12.46 | 17.03 | 0.833 |
| XGBoost | validation | 12.15 | 16.83 | 0.837 |
| **XGBoost (tuned, final)** | **NASA test** | **11.86** | **17.00** | **0.820** |

NASA asymmetric score on the test set: 882.7 (lower is better). Errors are in engine cycles.
XGBoost's advantage over Random Forest is small; it was chosen as the best by a narrow margin,
for tunability and native compatibility with SHAP's `TreeExplainer`.

![Test evaluation](results/test_evaluation.png)

## Explainability (SHAP)

Most influential sensors, in order: **s11, s9, s4, s12, s14, s7**. s11 (static pressure at the HPC outlet)
dominates, followed by core speed and LPT outlet temperature, all of which drift as the compressor and
turbine degrade.

![SHAP summary](results/shap_summary.png)

## The application

| Tab | What it does |
|---|---|
| A. Engine prediction | Enter 14 sensor values (or load a sample test engine), get RUL, risk level, recommendation and a SHAP explanation |
| B. Batch / risk monitoring | Upload a CSV (e.g. `results/sample_engines.csv`) or raw `test_FD001.txt`; predicts every engine's latest cycle |
| C. Analytics | Total predictions, average RUL, RUL and risk distribution, latest-prediction comparison |
| D. Reports | Download CSV / PDF reports, the trained model and feature configuration |

**Risk levels (RUL in cycles):** CRITICAL ≤ 20, HIGH ≤ 50, MEDIUM ≤ 80, otherwise LOW.
These thresholds are illustrative choices, not aviation standards.

## Run locally

```bash
git clone <your-repo-url>
cd Aircraft-Predictive-Maintenance
pip install -r requirements.txt
python app/app.py
```

Run from the project root, then open http://127.0.0.1:7860. The trained model is already included in
`artifacts/`; the raw dataset is only needed to re-run the notebook (see `data/README.md`).

## Project structure

```
Aircraft-Predictive-Maintenance/
├── app/app.py                 # Gradio dashboard
├── artifacts/                 # rul_model.pkl, feature_columns.json, model_metadata.json
├── results/                   # evaluation table, plots, sample_engines.csv
├── notebooks/                 # full training / evaluation / SHAP notebook
├── data/README.md             # dataset download instructions
├── screenshots/
├── requirements.txt
└── README.md
```

## Limitations and future work

- Simulated data with a single operating condition and fault mode (FD001); real engines are noisier.
- The model sees a single sensor snapshot, with no history. Rolling-window features or sequence models
  (LSTM / 1D-CNN / Transformer) typically improve accuracy.
- RUL is capped at 125, so predictions never exceed 125 cycles.
- Risk thresholds are arbitrary and would need domain calibration; predictions carry no uncertainty
  estimate. Quantile regression or conformal prediction could add intervals.
- Only FD001 was used; FD002-FD004 (multiple conditions and fault modes) are natural extensions.

## Data source and citation

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics
Data Repository, NASA Ames Research Center.
