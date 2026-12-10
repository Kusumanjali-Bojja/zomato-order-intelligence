# Task 15 — SHAP Explanation for Cancellation Risk
## Model and evaluation
- Model: XGBoost binary tree classifier
- Explainer: SHAP TreeExplainer
- Positive class: cancelled = 1
- Test rows: 2392
- Test PR-AUC: 0.3222
- XGBoost raw output is the log-odds margin (predict with output_margin=True), not probability.
## Global feature importance — top five
| Rank | Feature | Mean absolute SHAP value |
|---:|---|---:|
| 1 | numeric__distance_km | 0.576522 |
| 2 | numeric__order_value_inr | 0.569774 |
| 3 | numeric__rider_load | 0.519991 |
| 4 | categorical__payment_mode_cod | 0.418400 |
| 5 | categorical__promo_used_0 | 0.267357 |

## Three individual test-order explanations
### Highest predicted risk
- Test row index: 1222
- Actual cancellation label: 1
- Predicted cancellation probability: 0.9508
- Base value (log-odds): 0.084339
- Raw model output (log-odds margin): 2.961221
- Sum of SHAP values: 2.876883
- Base + SHAP sum: 2.961222
- Absolute difference: 0.0000009835
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__rider_load | +1.189508 | Raises cancellation log-odds |
| categorical__payment_mode_cod | +0.861810 | Raises cancellation log-odds |
| numeric__order_value_inr | +0.747216 | Raises cancellation log-odds |

**Operations interpretation:** Operationally, numeric__rider_load, categorical__payment_mode_cod, numeric__order_value_inr push this order toward cancellation risk, and the model estimates a probability of 95.1%.

### Near median predicted risk
- Test row index: 921
- Actual cancellation label: 0
- Predicted cancellation probability: 0.2257
- Base value (log-odds): 0.084339
- Raw model output (log-odds margin): -1.232854
- Sum of SHAP values: -1.317193
- Base + SHAP sum: -1.232854
- Absolute difference: 0.0000000298
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__prep_time_min | -0.413652 | Lowers cancellation log-odds |
| categorical__payment_mode_cod | -0.312290 | Lowers cancellation log-odds |
| numeric__order_value_inr | -0.293043 | Lowers cancellation log-odds |

**Operations interpretation:** Operationally, numeric__prep_time_min, categorical__payment_mode_cod, numeric__order_value_inr reduce this order's cancellation risk, with the model estimating a probability of 22.6%.

### Lowest predicted risk
- Test row index: 1063
- Actual cancellation label: 0
- Predicted cancellation probability: 0.0039
- Base value (log-odds): 0.084339
- Raw model output (log-odds margin): -5.538686
- Sum of SHAP values: -5.623026
- Base + SHAP sum: -5.538687
- Absolute difference: 0.0000014007
- Additivity assertion: PASSED (tolerance 1e-4)

Top three feature contributions:
| Feature | SHAP contribution | Direction |
|---|---:|---|
| numeric__distance_km | -1.830290 | Lowers cancellation log-odds |
| numeric__rider_load | -1.384252 | Lowers cancellation log-odds |
| numeric__order_value_inr | -1.205748 | Lowers cancellation log-odds |

**Operations interpretation:** Operationally, numeric__distance_km, numeric__rider_load, numeric__order_value_inr reduce this order's cancellation risk, with the model estimating a probability of 0.4%.

