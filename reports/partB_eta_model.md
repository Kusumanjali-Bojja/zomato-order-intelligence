# Part B: Delivery-Time Prediction

## Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Exclude | Identifier only |
| customer_id | Exclude | Avoid customer memorization |
| delivery_time_min | Exclude from X | Prediction target |
| cancelled | Exclude | Future order outcome |
| refund_issued | Exclude | Post-order outcome |
| order_ts | Transform | Extract hour and cyclic features |
| prep_time_min | Keep | Assumed available at ETA time |
| rider_load | Keep | Assumed available at ETA time |
| is_value_outlier | Review | Derived from order value |