# Model Card — Delivery ETA Prediction

## 1. Model Overview

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence |
| Model | Lasso Regression |
| Model version | 1.0.0 |
| Task | Supervised regression |
| Target | delivery_time_min |
| Output | Estimated delivery time in minutes |
| Saved artifact | models/eta_pipeline.joblib |
| Serving endpoint | POST /predict/eta |
| Evaluation date | 19 December 2026 |
| Status | Educational prototype |

## 2. Intended Use

The model estimates food delivery duration using order characteristics, restaurant information, environmental conditions and operational inputs available at prediction time.

Intended applications include:

- Providing estimated delivery times to customers.
- Supporting operational planning.
- Identifying potentially delayed deliveries.
- Supporting customer communication about delivery expectations.

The prediction is an estimate rather than a guaranteed delivery commitment.

The model must not be used as the sole basis for penalising delivery partners, evaluating employee performance or making safety-critical decisions.

## 3. Training and Evaluation Data

The model was developed using synthetic food-delivery data generated for the capstone project.

| Dataset attribute | Value |
|---|---:|
| Original order records | 12,400 |
| Duplicate records removed | 400 |
| Impossible records removed | 40 |
| Cleaned orders | 11,960 |
| Training orders | 9,568 |
| Test orders | 2,392 |
| Split ratio | 80:20 |
| Random seed | 42 |
| Cities | 5 |

The cities represented are Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

The train-test split was stratified using the cancellation target to preserve cancellation prevalence for the shared project datasets.

The final ETA pipeline was fitted using the complete training partition after model selection.

## 4. Features and Preprocessing

The pipeline begins with the shared build_features function, followed by preprocessing and the fitted Lasso Regression estimator.

Feature engineering includes temporal features, peak-hour information, restaurant attributes, restaurant frequency and distance-related features.

Preprocessing includes:

- Median imputation for numeric features.
- Most-frequent imputation for categorical features.
- Numeric standardisation.
- One-hot encoding of categorical features.
- Training-derived restaurant frequency mapping.

The final model uses 31 encoded features.

Identifiers and post-order outcomes that would introduce target leakage are excluded from the predictive feature set.

Preparation time and rider load must represent information available or estimated at prediction time, not future realised outcomes.

## 5. Model Selection

Multiple regression approaches were evaluated during Part B, including linear regression, regularised regression, K-nearest neighbours, decision trees, random forests and XGBoost.

Lasso Regression was selected based on training-only validation performance and model simplicity.

The selected regularisation parameter was approximately 0.021544.

The model has 16 non-zero coefficients and 15 zero coefficients, excluding the intercept.

## 6. Overall Evaluation Metrics

The final saved pipeline was evaluated on all 2,392 test orders.

| Metric | Result |
|---|---:|
| Mean baseline RMSE | 14.749624 minutes |
| Model RMSE | 4.915343 minutes |
| MAE | 3.527675 minutes |
| R-squared | 0.888934 |
| RMSE improvement over baseline | 66.67% |
| Mean residual | -0.048788 minutes |

Residuals are defined as actual delivery time minus predicted delivery time.

A positive residual indicates underprediction, while a negative residual indicates overprediction.

The near-zero overall mean residual indicates limited average signed error on this evaluation dataset. It does not imply that individual predictions are consistently accurate.

## 7. Segment-Level Evaluation

| City | Orders | RMSE | MAE | R-squared | Mean residual |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 4.623361 | 3.471977 | 0.896998 | 0.045642 |
| Delhi | 450 | 4.730033 | 3.361020 | 0.887533 | 0.043377 |
| Hyderabad | 426 | 4.924408 | 3.408428 | 0.895612 | 0.016944 |
| Mumbai | 525 | 4.819133 | 3.548234 | 0.889603 | 0.023245 |
| Pune | 473 | 5.465379 | 3.831800 | 0.875279 | -0.379040 |

RMSE, MAE and mean residual are measured in minutes.

Pune has the highest RMSE, approximately 18.2% higher than Bengaluru, and exhibits slight average overprediction.

These differences indicate that aggregate model performance can conceal segment-level variation.

## 8. Limitations

- The training and evaluation data are synthetic and may not represent actual delivery operations.
- Performance outside the five represented cities has not been established.
- Missing distance information substantially increases prediction error.
- Extreme traffic, unusual weather and operational disruptions may produce unreliable predictions.
- Lasso Regression may not capture all nonlinear relationships.
- The model does not provide calibrated prediction intervals or per-request uncertainty estimates.
- Earlier project experiments examined the test dataset; therefore, these results are retrospective audit estimates rather than a completely untouched holdout evaluation.
- Operational input availability must be verified before real-world deployment.

## 9. Ethical Considerations

Customers should receive realistic delivery estimates rather than guaranteed promises based solely on model output.

City-level performance differences should be monitored to avoid systematically poorer service expectations for particular locations.

Prediction errors must not automatically trigger penalties against delivery partners or restaurant staff.

The model should use only necessary operational inputs. Customer identifiers and raw request bodies should not be stored in prediction logs.

## 10. Monitoring and Maintenance

The model is monitored through structured prediction logging, latency metrics, release gates and input drift detection.

The release gate requires at least a 30% RMSE improvement over the mean baseline.

Significant input drift, deteriorating prediction accuracy or persistent segment-level performance gaps should trigger investigation and evaluation on recent labelled data.

Any retrained model must pass release gates and responsible AI checks before deployment.

## 11. Human Oversight

Operational staff should review exceptional delays, implausible predictions and customer complaints.

Human judgement and verified operational information should take precedence when the model estimate conflicts with known delivery conditions.

## 12. Reproducibility

Run from the repository root:

    python scripts/partE_responsible_ai.py

Supporting documentation:

- reports/partB_eta_model.md
- reports/partE_serving_and_responsible_ai.md
- docs/verification_log.md

The model card describes the current educational prototype and does not establish production readiness.