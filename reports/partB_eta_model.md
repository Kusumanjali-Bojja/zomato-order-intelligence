# Part B — ETA Delivery-Time Prediction

## 1. Project Overview

**Project:** Zomato Order Intelligence Platform
**Component:** Delivery-Time Prediction (ETA Regression)
**Task:** Predict food delivery time in minutes using order, restaurant, distance, weather, and operational information.

The objective is to develop a regression model that estimates delivery time accurately while avoiding data leakage and maintaining a reliable evaluation process.

### Dataset

| Dataset | Rows |
|---|---:|
| Original dataset | 12,400 |
| Cleaned dataset | 11,960 |
| Training dataset | 9,568 |
| Held-out test dataset | 2,392 |

The training and test datasets were created during Part A. The same held-out test set was retained throughout model development.

### Target Variable

`delivery_time_min`

The target represents the actual delivery time in minutes.

---

## 2. Data Leakage Prevention

Data leakage occurs when information unavailable at prediction time, or information derived from the target or future outcomes, enters the model.

The following leakage controls were applied.

| Feature | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique identifier with no meaningful generalizable ETA information |
| customer_id | Excluded | Avoid customer memorization and identity-based shortcuts |
| restaurant_id | Transformed | Used for training-only restaurant frequency; raw ID excluded from model inputs |
| order_ts | Transformed | Extracted hour, peak-hour flag, and cyclic time features; raw timestamp excluded |
| delivery_time_min | Excluded from X | Target variable |
| cancelled | Excluded | Future outcome information |
| refund_issued | Excluded | Post-order outcome information |
| prep_time_min | Included | Assumed available at ETA generation time |
| rider_load | Included | Assumed available at ETA generation time |
| distance_km | Included | Delivery route distance |
| order_value_inr | Included | Order characteristic |
| items | Included | Order characteristic |
| promo_used | Included | Order characteristic |
| weather | Included | Weather information |
| payment_mode | Included | Order characteristic |
| city | Included | Location context |

**Availability assumption:** Preparation time and rider load are included under the assumption that they are available when the ETA is generated. If the live application cannot access these features at prediction time, the model must be retrained without them or redesigned for the actual prediction stage.

Restaurant frequency was calculated using training data only. Unknown restaurant IDs map to frequency zero.

---

## 3. Feature Engineering

Feature engineering was implemented in:

`src/features.py`

The `build_features(df, freq_counts)` function creates the following features:

| Feature | Description |
|---|---|
| hour | Hour extracted from order timestamp |
| is_peak_hour | 1 for hours 19, 20, and 21; otherwise 0 |
| hour_sin | Cyclic sine encoding of hour |
| hour_cos | Cyclic cosine encoding of hour |
| restaurant_frequency | Restaurant occurrence count from training data |
| is_rain | 1 for rain or heavy rain |
| distance_rain_interaction | Distance multiplied by rain indicator |
| distance_band | Short, medium, or long distance category |
| cuisine | Restaurant cuisine |
| rating | Restaurant rating |
| avg_prep_min | Restaurant average preparation time |
| price_tier | Restaurant price tier |

Restaurant metadata was joined using `restaurant_id`.

Feature verification confirmed that row counts were preserved:

- Training: 9,568 rows before and after feature engineering
- Testing: 2,392 rows before and after feature engineering

The saved model pipeline includes feature engineering as its first step.

---

## 4. Preprocessing

The following preprocessing was implemented using scikit-learn pipelines.

### Numeric features

- Median imputation
- StandardScaler normalization

### Categorical features

- Most-frequent-value imputation
- OneHotEncoder
- `drop="first"` for the linear regression family
- `handle_unknown="ignore"` to handle unseen categories

Preprocessing was fitted on training data and applied to validation or test data without fitting on those evaluation datasets.

---

## 5. Baseline Model

A mean-based ETA baseline was established before advanced modeling.

| Metric | Result |
|---|---:|
| Training mean ETA | 53.92 minutes |
| Baseline RMSE | 14.7496 minutes |
| Target RMSE after 30% improvement | 10.3247 minutes |

The final selected model achieved a substantially lower RMSE than the baseline.

---

## 6. Model Development and Validation

An 80/20 validation split was created from the training data using random state 42.

| Dataset | Rows |
|---|---:|
| Model fitting subset | 7,654 |
| Validation subset | 1,914 |

The held-out test dataset was not used for model tuning or selection.

### Validation Model Comparison

| Model | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|
| Linear Regression | 4.7807 | 3.4753 | 0.8884 |
| Random Forest | 5.2652 | 3.8999 | 0.8646 |
| XGBoost | 4.9718 | 3.6198 | 0.8793 |

Linear Regression achieved the lowest RMSE on the fixed validation split and was selected as the final ETA model.

### KNN Regression

KNN was evaluated using 5-fold shuffled cross-validation with random state 42.

Odd values of k from 3 to 31 were tested.

| k | CV RMSE |
|---:|---:|
| 3 | 7.5381 |
| 5 | 7.1392 |
| 7 | 6.9745 |
| 9 | 6.8840 |
| 11 | 6.8518 |
| 13 | 6.8403 |
| 15 | 6.8269 |
| 17 | 6.8352 |
| 19 | 6.8433 |
| 21 | 6.8553 |
| 23 | 6.8677 |
| 25 | 6.8874 |
| 27 | 6.8980 |
| 29 | 6.9238 |
| 31 | 6.9461 |

Best KNN configuration: k = 15
Best CV RMSE: 6.8269

### Regularized Regression

Ridge, Lasso, and ElasticNet were evaluated using 5-fold cross-validation over a logarithmic alpha grid.

| Model | Best alpha | CV RMSE |
|---|---:|---:|
| Ridge | 10.0 | 4.7939 |
| Lasso | 0.021544 | 4.7904 |
| ElasticNet | 0.004642 | 4.7931 |

Ridge reduces coefficient magnitude to control overfitting. Lasso can shrink coefficients to zero and therefore perform feature selection. ElasticNet combines L1 and L2 regularization.

Lasso produced 16 zero coefficients among 32 transformed features.

### Random Forest

Random Forest was trained using 300 trees, bootstrap sampling, and out-of-bag evaluation.

| Metric | Result |
|---|---:|
| OOB R² | 0.8681 |
| Validation RMSE | 5.2652 |
| Validation MAE | 3.8999 |
| Validation R² | 0.8646 |

### XGBoost

XGBoost was trained using the fixed validation split and early stopping.

| Metric | Result |
|---|---:|
| Best iteration | 137 |
| Best validation RMSE during training | 4.9718 |
| Validation RMSE | 4.9718 |
| Validation MAE | 3.6198 |
| Validation R² | 0.8793 |

Early stopping selected the iteration with the best validation performance.

---

## 7. Hyperparameter Search

### Grid Search — Ridge Regression

Eight alpha values were tested using 5-fold cross-validation.

| Parameter | Best value |
|---|---|
| alpha | 10 |

Best CV RMSE: 4.7998

Total fits: 40

### Randomized Search — Random Forest

Twenty parameter configurations were tested using 5-fold cross-validation.

Best parameters:

| Parameter | Best value |
|---|---|
| n_estimators | 200 |
| max_depth | 30 |
| min_samples_split | 10 |
| min_samples_leaf | 2 |
| max_features | 0.7 |

Best CV RMSE: 5.2526

Total fits: 100

### Experiment Log

Saved at:

`experiments/experiment_log.csv`

The experiment log contains 29 records and 11 columns.

Each record includes:

- run_id
- model
- data_version SHA256
- params_json
- cv_rmse_mean
- cv_rmse_std
- val_rmse
- test_rmse
- test_mae
- test_r2
- notes

Test metrics remain blank for all hyperparameter-search experiments.

Training data SHA-256:

`36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef`

---

## 8. Final Model Selection

Linear Regression was selected because it achieved the lowest RMSE on the fixed validation split.

The selected pipeline was then fitted using all 9,568 training rows.

The held-out test dataset was used for final evaluation only.

---

## 9. Final Test Evaluation

| Metric | Result |
|---|---:|
| Test rows | 2,392 |
| Test RMSE | 4.9226 minutes |
| Test MAE | 3.5394 minutes |
| Test R² | 0.8886 |

The final model's RMSE is substantially below the baseline RMSE of 14.7496 minutes.

Relative RMSE reduction compared with the baseline is approximately 66.6%.

The model exceeds the project target of a 30% RMSE reduction.

---

## 10. Residual Analysis

Residual definition:

Actual delivery time − Predicted delivery time

| Residual Metric | Result |
|---|---:|
| Mean | -0.0394 minutes |
| Standard deviation | 4.9225 minutes |
| Minimum | -16.7231 minutes |
| Maximum | 53.5371 minutes |

The residual mean is close to zero, indicating little overall signed bias.

The maximum positive residual indicates at least one order whose actual delivery time was substantially greater than its predicted time. This demonstrates that although average performance is strong, some individual predictions can still have large errors.

---

## 11. Performance by City

| City | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.6192 | 3.4716 |
| Delhi | 450 | 4.7482 | 3.3749 |
| Hyderabad | 426 | 4.9362 | 3.4250 |
| Mumbai | 525 | 4.8272 | 3.5655 |
| Pune | 473 | 5.4700 | 3.8445 |

Pune has the highest RMSE among the five cities. Bengaluru has the lowest.

City-wise differences suggest that delivery conditions and operational characteristics may vary across locations.

---

## 12. Performance by Distance Band

Distance bands were defined as:

- Short: 0–3 km
- Medium: 3–8 km
- Long: greater than 8 km
- Missing distance: separate group

| Distance Band | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Short (0–3 km) | 950 | 3.5940 | 2.8230 |
| Medium (3–8 km) | 1,132 | 4.3027 | 3.4257 |
| Long (>8 km) | 219 | 5.8072 | 4.4526 |
| Missing distance | 91 | 13.8080 | 10.2357 |

Prediction error increases as delivery distance increases.

The missing-distance group has substantially higher error than the other groups. This suggests that missing distance is an important data-quality limitation and should be addressed before production deployment.

---

## 13. Sample Predictions

| Actual ETA | Predicted ETA | Absolute Error |
|---:|---:|---:|
| 44.00 | 50.01 | 6.01 |
| 60.50 | 57.35 | 3.15 |
| 57.00 | 58.83 | 1.83 |
| 38.60 | 34.97 | 3.63 |
| 58.00 | 58.34 | 0.34 |

These examples show that predictions can be close to actual delivery times, while some individual orders may have larger deviations.

---

## 14. Saved Model and Integrity

Final model file:

`models/eta_pipeline.joblib`

The saved pipeline includes:

- Feature engineering
- Numeric preprocessing
- Categorical preprocessing
- Linear Regression estimator

Model SHA-256:

`7cc12c5d1ebef2b32b02fd61d2d6c6f294c3df62013c4991de7dc48ca32c1bae`

The hash can be used to verify that the saved model file has not changed.

The feature-building code and supporting restaurant metadata must remain available for the saved pipeline to work correctly.

---

## 15. Limitations

1. ETA prediction depends on the availability and accuracy of input features.
2. Preparation time and rider load were assumed available at prediction time; this must be confirmed for real deployment.
3. Orders with missing distance show much higher prediction error.
4. Long-distance orders have greater prediction uncertainty.
5. Some individual predictions have large residuals even when overall performance is strong.
6. The dataset is synthetic or project-specific and may not fully represent real operational delivery data.
7. Validation and test performance may change when applied to future orders or different operational conditions.
8. The saved pipeline currently relies on the project environment and restaurant metadata file being available at the expected relative path.

---

## 16. Business Recommendations

- Improve collection and validation of delivery distance.
- Monitor prediction error separately for long-distance orders.
- Consider displaying an ETA range or confidence indicator for less reliable orders.
- Reassess feature availability before production integration.
- Monitor model performance by city and distance segment.
- Retrain periodically as operational patterns change.
- Avoid treating the predicted ETA as a guaranteed delivery time.

---

## 17. Conclusion

The ETA regression component successfully developed and evaluated multiple regression approaches, including Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest, and XGBoost.

Linear Regression was selected using validation performance and achieved a final held-out test RMSE of 4.9226 minutes, MAE of 3.5394 minutes, and R² of 0.8886.

The model achieved approximately 66.6% RMSE reduction compared with the mean-based baseline and exceeded the project's target improvement.

The evaluation also identified longer-distance and missing-distance orders as areas requiring further improvement.

**Part B ETA modeling and final evaluation completed.**
### Linear Design Matrix Rank Verification

The preprocessed training design matrix was evaluated for full column rank after adding the intercept.

- Training observations: 9,568
- Design matrix columns including intercept: 33
- Calculated matrix rank: 33
- Verification result: Full rank

An initial rank deficiency was detected because the engineered binary `is_rain` feature overlapped with the one-hot encoded `weather` categories. To eliminate this redundancy, `is_rain` was excluded from the linear design matrix while retaining the detailed weather categories.

The final matrix achieved full column rank, satisfying the linear design matrix verification requirement.

### Complete Data Leakage Register

The original `data/orders.csv` dataset contains 16 columns. Each column was reviewed for leakage risk, prediction-time availability, and suitability for ETA regression.

| Original Column | Treatment | Reason / Decision |
|---|---|---|
| `order_id` | Excluded | Unique identifier; not a meaningful ETA predictor |
| `customer_id` | Excluded | Avoid customer memorization and identifier-based overfitting |
| `restaurant_id` | Transformed | Used for restaurant lookup and training-set frequency encoding; raw ID excluded from model features |
| `order_ts` | Transformed | Extracted hour, peak-hour flag, and cyclic hour features; raw timestamp excluded |
| `city` | Used | Location-related feature available at order time |
| `items` | Used | Order quantity information |
| `order_value_inr` | Used | Order value known at order placement |
| `distance_km` | Used | Delivery distance available for ETA estimation |
| `prep_time_min` | Used with assumption | Assumed estimated preparation time is available when ETA is calculated; if actual future preparation duration, it would cause leakage |
| `rider_load` | Used with assumption | Assumed current rider workload is available at ETA prediction time |
| `weather` | Used | Weather category available at prediction time |
| `payment_mode` | Used | Payment selection available at order time |
| `promo_used` | Used | Promotion status known at order placement |
| `delivery_time_min` | Target | Actual delivery duration; never used as an input feature |
| `cancelled` | Excluded | Future order outcome; unavailable for ETA prediction |
| `refund_issued` | Excluded | Post-order outcome; unavailable at ETA prediction time |

#### Leakage Prevention Summary

- Target variable: `delivery_time_min`
- Future outcome columns excluded: `cancelled`, `refund_issued`
- Identifier columns excluded: `order_id`, `customer_id`
- `restaurant_id` and `order_ts` transformed into predictive features before raw columns are removed.
- `prep_time_min` and `rider_load` retained under explicit prediction-time availability assumptions.
- All preprocessing and frequency encoding are fitted or derived from training data only, without using held-out test outcomes.

The register covers all 16 original columns in `orders.csv`.
