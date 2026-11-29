# Part 3 — Machine Learning and AI

This folder completes the machine-learning stage for the Metro Interstate traffic corridor. All classification results concern an explicitly constructed congestion/weather **proxy label**, not observed accidents. Predictions are not real accident likelihood and must not drive real-world safety decisions.

## Data input and source

The default training and monitoring input is the unchanged source CSV:

```text
Metro_Interstate_Traffic_Volume.csv
```

Part 3 reuses the Part 2 validation, duplicate removal, category normalization, and physical-range checks, but defers imputation until after the chronological split. This prevents the full-data descriptive Part 2 imputations from leaking future information into model training. The cleaned descriptive Part 2 CSV remains the input to the recommendations and report's Part 1/2 summaries. The data source and license are attributed below.

Temperature must be 150–400 K, cloud cover 0–100, and hourly rain/snow 0–500 mm. The 500 mm/hour precipitation ceiling is intentionally broad. Impossible weather measurements are set missing; training-period monthly temperature medians and training-period global weather medians fill missing values in all three periods. A training-global temperature median is the fallback for a month with no valid training temperatures. Rows lacking an observed traffic target or valid timestamp are excluded rather than imputing a target.

The Part 2 data layer preserves the source's literal `None` holiday value as the no-holiday category. For compatibility with the already fitted categorical encoders, `add_model_features` maps that source value to `Unknown` at the Part 3 model-input boundary; true missing and blank holiday values also use `Unknown`. This keeps the model's training feature matrix consistent while preserving the source meaning in the shared processed data.

## Proxy target and leakage controls

Congestion thresholds are computed from the chronological training portion only. The Part 3 category definition is `<= Q1 Low`, `<= Q2 Medium`, `<= Q3 High`, and `> Q3 Severe`; the proxy-positive label is traffic volume above training Q2 (the High/Severe bands) **and** either:

- `weather_main` is one of Drizzle, Dust, Fog, Haze, Mist, Rain, Sand, Smoke, Snow, Squall, Thunderstorm, or Tornado; or
- `clouds_all >= 80` on the source 0–100 scale (the chosen low-visibility proxy).

There are no accident observations in this dataset. Current traffic volume, the congestion category, and the proxy target are never supervised predictor inputs. Weather and visibility are nevertheless ingredients in the label, and weather/time correlate with its congestion ingredient; this residual definitional leakage is a major validity risk. The time/holiday-only ablation is a sensitivity analysis, not a way to turn this proxy into an accident target.

## Environment and commands

Use Python 3.10+ (3.12 recommended) from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r part3_machine_learning/requirements.txt
python -m part3_machine_learning.train_models
python -m part3_machine_learning.recommendation_system.recommend
python -m part3_machine_learning.monitoring.drift_check
python -m part3_machine_learning.generate_reports
python -m unittest discover -s part3_machine_learning/tests -p "test_*.py"
```

Optional custom raw source CSV with the same schema:

```powershell
python -m part3_machine_learning.train_models --data "path\to\raw_traffic.csv"
```

Training sorts observations chronologically and assigns approximately 60% to training, 20% to validation and 20% to the final test, keeping equal timestamps together. Training-only weather medians, quartiles, scalers and encoders are reused on later periods. The best proxy classifier (validation F1, then ROC AUC) and traffic regressor (validation MAE) are chosen before test evaluation; they remain fitted on the training period. Test metrics for all candidates are provided for comparison, not selection. Classification threshold is 0.5. Neural models do not use a random early-stopping validation subset. Model/report metrics are generated from the input.

## Folder map

- `train_models.py`, `feature_utils.py` — target construction, classification, regression, clustering, rule mining, LIME, and MLflow.
- `notebooks/` — reproducible notebook entry point for the scripts.
- `models/` — fitted joblib artifacts, including the demand neural network, metrics, model card, cluster/rule results, and local explanations.
- `mlflow/` — MLflow README and portable run/version summary; training creates an ignored local SQLite store and artifact files.
- `deployment/` — FastAPI mock prediction service.
- `recommendation_system/` — single-corridor historical timing-window summary.
- `monitoring/` — chronological feature-distribution drift simulation.
- `responsible_ai_report.pdf` — separate bias/fairness and governance report.
- `pipeline.log` — timestamped training log.

The repository root contains `final_capstone_report.pdf`. Report source and generated metrics remain in this folder.

## Tasks and interpretation

### Classification and regression

Classification compares logistic regression, random forest, and a small multilayer perceptron; regression compares Ridge, random forest and a neural network for traffic volume. The report includes accuracy, precision, recall, F1, ROC AUC, MAE, and R-squared, plus majority-class and training-median baselines. The proxy target may be imbalanced; class weighting is used for logistic regression and random forest, while the MLP is unweighted. Reported scores do not estimate accident prediction performance.

Group-error results include actual, predicted, and true positive counts. Precision is unavailable when a group has no predicted positives; recall is unavailable when it has no actual positives; F1 is unavailable when both counts are zero. Unavailable metrics are `null` in the JSON and `n/a` in the responsible-AI report.

### Clustering and association rules

K-means clusters scaled traffic volume, time cycles, temperature, precipitation, snow, and cloud cover, not accident records. Four clusters are used for descriptive profiles; the sample silhouette and plain-language cluster summaries are included. Association-rule mining discretizes time band, weekday/weekend, and grouped weather, then reports support, confidence, and lift for high/severe congestion rules. These are historical associations, not causal statements.

### Neural network and explanation

An MLP regressor predicts traffic demand; its target scaling is fitted on training data only. `models/demand_lime_explanation.json` contains a LIME local surrogate for one test prediction, in vehicles/hour. A separate MLP classifies the proxy label and also has a LIME explanation. Both explanations are approximate, local and non-causal.

### Advanced technique: MLflow experiment tracking

MLflow was chosen because the project compares several candidate models under an evolving split design, and it provides parameter, metric and model-version tracking for the MLOps task without a hosted service. Its value is traceable, comparable runs and registered model versions tied to the code run that produced them.

MLflow records validation metrics and estimator parameters for candidates, and final test metrics for the selected registered proxy classifier and traffic regressor. Earlier runs with different split designs may remain in the local history; inspect each run's split parameters. The tracking database and artifacts are local to this checkout; they are not backed up or shared, and registry versions alone do not establish model validity.

### Recommendations, deployment, and monitoring

The timing recommender ranks lower historical hourly averages by weekday/weekend and weather where sample counts support it. It addresses one corridor only and omits incidents, events, road works, and live traffic. The monitoring reference and current windows match the training and test periods; the validation period is excluded from that comparison. The FastAPI service exposes a mock proxy endpoint:

```powershell
python -m uvicorn part3_machine_learning.deployment.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to try the endpoint. The monitoring script compares early and later chronological periods with PSI; it reports exactly `PASS / Normal` or `ALERT / Requires investigation`. This is a retrospective simulation, not production MLOps.

## Reproducibility and limitations

The MLflow store is local SQLite plus local artifact files; run training to populate it. The tracked `tracking_summary.json` preserves actual run parameters, metrics, and model versions without committing machine-specific file URIs. Inspect the local UI with:

```powershell
mlflow ui --backend-store-uri "sqlite:///C:/absolute/path/to/nus-capstone-final/part3_machine_learning/mlflow/mlflow.db"
```

MLflow serializes trusted local scikit-learn artifacts with cloudpickle for compatibility in this environment. Only load artifacts from this project after verifying their source; serialized Python models can execute code when loaded.

The input contains no accident labels, route alternatives, demographics, incidents, or real-time measurements. Model estimates are association-oriented and single-corridor only. No outputs should be used for safety-critical or enforcement decisions. The source dataset is Hogue, J. (2019), *Metro Interstate Traffic Volume* [Dataset], UCI Machine Learning Repository, https://doi.org/10.24432/C5X60B; it is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Do not commit credentials, local caches, or a full virtual environment.
