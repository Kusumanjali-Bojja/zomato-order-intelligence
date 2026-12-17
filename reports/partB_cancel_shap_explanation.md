# Task 15 — SHAP Explanation for Cancellation Risk
## Model and evaluation
- Model: XGBoost binary tree classifier
- This is a separate XGBoost explainability experiment, not an explanation of the selected Logistic Regression model.
- Shared preprocessing fitted on cleaned training data only.
- Test results are audit re-evaluations.
- Explainer: SHAP TreeExplainer
- Positive class: cancelled = 1
- Test rows: 2392
- Test PR-AUC: 0.3077
- XGBoost raw output is the log-odds margin (predict with output_margin=True), not probability.
## Global feature importance — top five
| Rank | Feature | Mean absolute SHAP value |
|---:|---|---:|
| 1 | numeric__distance_km | 0.578091 |
| 2 | numeric__order_value_inr | 0.555222 |
| 3 | numeric__rider_load | 0.518560 |
| 4 | categorical__payment_mode_cod | 0.418814 |
| 5 | numeric__promo_used | 0.273346 |

## Three individual test-order explanations
### Highest predicted risk
- Test row index: 92
- Actual cancellation label: 1
- Predicted cancellation probability: 0.9596
- Base value (log-odds): 0.083216
- Raw model output (log-odds margin): 3.166789
- Sum of SHAP values: 3.083574
- Base + SHAP sum: 3.166790
- Absolute difference: 0.0000005662
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | +1.094278 | Raises cancellation log-odds |
| categorical__weather_heavy_rain | +0.926908 | Raises cancellation log-odds |
| numeric__rider_load | +0.866511 | Raises cancellation log-odds |

**Operations interpretation:** Operationally, numeric__distance_km, categorical__weather_heavy_rain, numeric__rider_load push this order toward cancellation risk, and the model estimates a probability of 96.0%.

### Near median predicted risk
- Test row index: 339
- Actual cancellation label: 0
- Predicted cancellation probability: 0.2284
- Base value (log-odds): 0.083216
- Raw model output (log-odds margin): -1.217388
- Sum of SHAP values: -1.300604
- Base + SHAP sum: -1.217388
- Absolute difference: 0.0000000894
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | -0.661821 | Lowers cancellation log-odds |
| numeric__prep_time_min | -0.568638 | Lowers cancellation log-odds |
| numeric__rider_load | +0.479342 | Raises cancellation log-odds |

**Operations interpretation:** Operationally, this order's risk is pushed up by numeric__rider_load, while numeric__distance_km, numeric__prep_time_min push the risk down; the model estimates a cancellation probability of 22.8%.

### Lowest predicted risk
- Test row index: 1063
- Actual cancellation label: 0
- Predicted cancellation probability: 0.0032
- Base value (log-odds): 0.083216
- Raw model output (log-odds margin): -5.746153
- Sum of SHAP values: -5.829369
- Base + SHAP sum: -5.746154
- Absolute difference: 0.0000006258
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | -1.886779 | Lowers cancellation log-odds |
| numeric__rider_load | -1.463900 | Lowers cancellation log-odds |
| numeric__order_value_inr | -1.120398 | Lowers cancellation log-odds |

**Operations interpretation:** Operationally, numeric__distance_km, numeric__rider_load, numeric__order_value_inr reduce this order's cancellation risk, with the model estimating a probability of 0.3%.

