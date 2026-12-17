# Part B - Cancellation Leakage Audit

## Task 10: Controlled leakage demonstration

- Training rows: 9568
- Test rows: 2392
- Both experiments use Logistic Regression.
- Both use the same Part A train/test split.
- Imputation, scaling and encoding fitted on training only.
- Clean model uses nine approved features.
- Leaky model adds refund_issued and delivery_time_min.
- Test ROC-AUC is a reporting figure only.

## Experimental results

| Model | Test ROC-AUC |
|---|---:|
| Clean Logistic Regression | 0.808783 |
| Deliberately leaky Logistic Regression | 0.998102 |

ROC-AUC difference: 0.189319.

## Interpretation

Refund status and realized delivery time are downstream
outcomes unavailable when the order is initially placed.
Using them creates target leakage and invalidates the
model as an order-time cancellation predictor.

The deliberately leaky model is for demonstration only.
It is not eligible for model selection or deployment.

## Leakage register

| Excluded feature   | Reason                                                |
|:-------------------|:------------------------------------------------------|
| cancelled          | Prediction target; unavailable at inference.          |
| refund_issued      | Post-order outcome; unavailable at order time.        |
| delivery_time_min  | Realized delivery outcome; unavailable at order time. |
| order_id           | Identifier, not a meaningful predictive input.        |
| customer_id        | Raw identifier excluded from this feature design.     |
| restaurant_id      | Raw identifier excluded from classifier inputs.       |
| order_ts           | Raw timestamp excluded from classifier inputs.        |
| is_value_outlier   | Derived audit flag excluded from this classifier.     |

## Approved classifier features

- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used
- city
- items
- weather
- payment_mode

## Prediction-time availability assumptions

- prep_time_min must represent an estimate available at prediction time, not realized preparation duration.
- rider_load must represent a current or estimated workload available at prediction time.
- If either field is only available after the prediction event, the feature must be removed and the model revalidated.
- The current synthetic dataset does not independently establish these production availability assumptions.

## Verification

- Training and test order IDs do not overlap.
- Both leakage features excluded from the clean classifier.
- No production model or threshold artifact modified.
- Test figures are audit re-evaluations.
