# Part B — Cancellation-Risk Leakage Audit

## Dataset
- Source: `data/train_imputed.csv`
- Rows: 9568
- Columns: 17
- Target: `cancelled`

## Excluded Features

| Feature | Reason |
|---|---|
| cancelled | Prediction target |
| refund_issued | Potential post-cancellation outcome |
| delivery_time_min | Final delivery outcome |
| is_value_outlier | Audit-derived feature excluded initially |
| order_id | Unique identifier |
| customer_id | Identifier; potential memorization |
| restaurant_id | Identifier; potential memorization |
| order_ts | Raw timestamp; temporal features can be engineered |

## Candidate Prediction Features

- city
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- weather
- payment_mode
- promo_used

Total candidate features: 9

## Leakage Verification
- Target excluded from X: PASS
- Refund excluded from X: PASS
- Delivery time excluded from X: PASS

## Conclusion

The initial feature set excludes the target and suspected
post-outcome information. These features will be used as
candidates for cancellation-risk modeling.

The test dataset was not used for feature selection or audit.

## Leakage Demonstration: Clean vs Leaky Model

A controlled experiment was conducted using the same stratified
train-test split (test_size=0.20, random_state=42).

| Model | Features | Test ROC-AUC |
|---|---|---:|
| Clean model | 9 candidate features | 0.7539 |
| Leaky model | 9 candidate features + refund_issued | 0.9958 |

- ROC-AUC inflation from leakage: +0.2419
- AUC assertions: PASS

### Interpretation

Including refund_issued, a post-outcome feature, artificially
increased test ROC-AUC from 0.7539 to 0.9958.

This demonstrates how post-outcome information can create
misleadingly strong model performance.

The leaky model is used for audit demonstration only and must
not be used for production prediction.

