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
