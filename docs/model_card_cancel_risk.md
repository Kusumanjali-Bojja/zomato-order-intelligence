# Model Card — Order Cancellation Risk

## 1. Model Overview

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence |
| Model | Logistic Regression |
| Model version | 1.0.0 |
| Task | Binary classification |
| Target | cancelled |
| Output | Estimated cancellation probability and risk flag |
| Decision threshold | 0.10 |
| Saved artifact | models/cancel_pipeline.joblib |
| Threshold configuration | models/cancel_threshold.json |
| Serving endpoint | POST /predict/cancel-risk |
| Evaluation date | 19 December 2026 |
| Status | Educational prototype |

## 2. Intended Use

The model identifies food orders that may be at increased risk of cancellation.

Intended applications include:

- Prioritising orders for proactive customer communication.
- Supporting customer service workload planning.
- Identifying operational cancellation patterns.
- Supporting human review of high-risk orders.

The model is a decision-support tool rather than an autonomous cancellation system.

Predictions must not automatically cancel orders, deny services, restrict payment methods or penalise customers, restaurants or delivery partners.

## 3. Training and Evaluation Data

The model was developed using synthetic food-delivery data generated for the capstone project.

| Dataset attribute | Training | Test |
|---|---:|---:|
| Orders | 9,568 | 2,392 |
| Actual cancellations | 626 | 157 |
| Non-cancelled orders | 8,942 | 2,235 |
| Cancellation prevalence | 6.5426% | 6.5635% |

The datasets were produced using an 80:20 stratified train-test split with random seed 42.

Five cities are represented: Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

The final model was fitted using the complete training partition after model and threshold selection.

## 4. Features and Preprocessing

The approved predictive inputs are:

- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used
- city
- items
- weather
- payment_mode

The saved pipeline begins with the shared build_features function, followed by preprocessing and Logistic Regression.

Preprocessing includes numeric median imputation, standardisation, categorical most-frequent imputation and one-hot encoding.

The final model uses 34 encoded features.

Customer identifiers, order identifiers and post-order outcomes such as delivery_time_min and refund_issued are excluded from the predictive feature set.

Preparation time and rider load must represent prediction-time estimates or current operational information rather than future realised outcomes.

## 5. Model Selection and Threshold Optimization

Candidate models included Logistic Regression, balanced Logistic Regression, SMOTE-based Logistic Regression, Random Forest and XGBoost.

Default Logistic Regression was selected using mean training cross-validation average precision.

The decision threshold was selected using stratified five-fold out-of-fold training predictions with shuffle enabled and random seed 42.

The threshold sweep evaluated values from 0.05 to 0.95 in increments of 0.01.

The business cost assumptions were:

- False negative: INR 120.
- False positive: INR 15.

The selected threshold of 0.10 minimised the training out-of-fold business cost.

| Threshold evaluation | Cost per 1,000 orders |
|---|---:|
| Selected OOF threshold 0.10 | INR 5,628.14 |
| Default OOF threshold 0.50 | INR 7,451.40 |

These costs are project assumptions rather than observed financial losses.

## 6. Overall Evaluation Metrics

The final saved pipeline was evaluated on all 2,392 test orders using threshold 0.10.

| Metric | Result |
|---|---:|
| True negatives | 1,895 |
| False positives | 340 |
| False negatives | 61 |
| True positives | 96 |
| Flagged orders | 436 |
| Selection rate | 0.182274 |
| Accuracy | 0.832358 |
| Precision | 0.220183 |
| Recall | 0.611465 |
| False-positive rate | 0.152125 |
| F1-score | 0.323777 |
| PR-AUC (Average Precision) | 0.331291 |
| ROC-AUC | 0.808783 |

The model identifies approximately 61.15% of actual cancellations, while approximately 22.02% of flagged orders actually cancel.

The relatively low precision indicates that many flagged orders would not cancel, making proportionate and non-punitive interventions important.

## 7. Business Cost Evaluation

| Scenario | Cost per 1,000 test orders |
|---|---:|
| Dummy majority-class baseline | INR 7,876.25 |
| Default threshold 0.50 | INR 7,261.71 |
| Selected threshold 0.10 | INR 5,192.31 |

The selected threshold reduces the assumed test classification cost by approximately 28.50% compared with the default threshold and 34.08% compared with the dummy baseline.

These figures do not demonstrate actual savings from customer interventions because intervention costs and effectiveness have not been measured.

## 8. Segment-Level Performance

| City | Orders | Positives | Accuracy | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.814672 | 0.261538 | 0.230816 | 0.795314 |
| Delhi | 450 | 25 | 0.871111 | 0.355556 | 0.374028 | 0.823341 |
| Hyderabad | 426 | 29 | 0.856808 | 0.383838 | 0.445000 | 0.859984 |
| Mumbai | 525 | 29 | 0.790476 | 0.266667 | 0.306004 | 0.797136 |
| Pune | 473 | 41 | 0.839323 | 0.387097 | 0.410454 | 0.793643 |

## 9. Fairness Evaluation

| City | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|
| Bengaluru | 0.187259 | 0.515152 | 0.164948 | 0.175258 |
| Delhi | 0.144444 | 0.640000 | 0.115294 | 0.246154 |
| Hyderabad | 0.164319 | 0.655172 | 0.128463 | 0.271429 |
| Mumbai | 0.230476 | 0.689655 | 0.203629 | 0.165289 |
| Pune | 0.175476 | 0.585366 | 0.136574 | 0.289157 |

| Fairness metric | Result |
|---|---:|
| Demographic parity difference | 0.086032 |
| Equal-opportunity difference | 0.174504 |
| Selection ratio | 0.626722 |
| Required selection ratio threshold | 0.80 |
| Selection disparity flagged | Yes |
| False-positive rate difference | 0.088335 |

Mumbai has the highest selection rate and false-positive rate, while Delhi has the lowest selection rate.

Bengaluru has the lowest true-positive rate.

The selection ratio is below the specified threshold, indicating a city-level disparity that requires investigation.

The results are uncertain because individual cities contain only 25 to 41 actual cancellation examples.

A proposed mitigation is to evaluate city-specific thresholds using training-only out-of-fold predictions, subject to fairness and business cost constraints.

Such a policy could reduce disparities but may increase missed cancellations, unnecessary interventions or total business cost. It requires independent validation and ethical review before deployment.

The global threshold of 0.10 remains unchanged.

## 10. Limitations

- The datasets are synthetic and do not establish real-world performance.
- Cancellation is a minority outcome, representing approximately 6.5% of orders.
- The selected threshold produces relatively low precision.
- Model performance differs across cities.
- Small positive sample sizes limit the reliability of city-level fairness estimates.
- Predicted probabilities have not been independently verified as calibrated risk estimates.
- City-level fairness does not establish fairness across protected demographic groups.
- Business costs are assumed rather than measured.
- Customer intervention effectiveness has not been experimentally validated.
- Earlier experiments examined the test dataset; these results are retrospective audit estimates rather than completely untouched holdout estimates.

## 11. Ethical Considerations

Risk predictions must support customers rather than punish them.

The model must not automatically cancel orders, deny services, increase charges or restrict customer access.

Unnecessary confirmation messages and support calls can inconvenience customers and may disproportionately affect particular cities.

City-level disparities should be investigated before production deployment.

Customer identifiers, raw request bodies and support messages should not be stored in prediction logs. Identifier omission is preferred over unnecessary pseudonymisation.

## 12. Human Oversight

The model should support a three-band intervention policy consisting of no proactive action, a confirmation message and a human support call.

High-risk orders should be reviewed by support staff, and any consequential decision should depend on verified information rather than model probability alone.

Detailed risk boundaries, workload estimates and cost implications are documented in the responsible AI report.

The proposed intervention policy is not an experimentally validated automated decision system.

## 13. Monitoring and Maintenance

Monitoring includes:

- Prediction and error counters.
- Cancellation flag share over the most recent 100 cancellation predictions.
- Prediction latency percentiles.
- Input drift detection.
- Periodic city-level performance and fairness evaluation.

The release gate requires average precision of at least twice the positive-class prevalence.

Persistent drift, deteriorating predictive performance or widening fairness disparities should trigger investigation.

Retrained models must pass release gates and responsible AI checks before deployment.

## 14. Reproducibility

Run from the repository root:

    python scripts/partE_responsible_ai.py

Supporting documentation:

- reports/partB_cancel_risk.md
- reports/partB_cancel_threshold_tuning.md
- reports/partE_serving_and_responsible_ai.md
- docs/verification_log.md

The model card describes the current educational prototype and does not establish production readiness.