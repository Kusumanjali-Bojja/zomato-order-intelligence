
# Part B — ETA Delivery-Time Prediction

## 1. Project Overview

**Project:** Zomato Order Intelligence Platform

**Component:** ETA Regression

**Objective:** Predict delivery time in minutes while maintaining
reproducible preprocessing, leakage prevention and reliable model evaluation.

**Final selected model:** Lasso Regression

### Dataset

| Dataset | Rows |
|---|---:|
| Original orders | 12,400 |
| Cleaned orders | 11,960 |
| Training dataset | 9,568 |
| Held-out test dataset | 2,392 |
| Model fitting subset | 7,654 |
| Common validation subset | 1,914 |

The original Part A train/test split was preserved.
The common validation split uses random_state=42.

Target variable: `delivery_time_min`.

## 2. Data Leakage Prevention

### Complete Leakage Register

| Original column | Treatment | Reason |
|---|---|---|
| order_id | Excluded | Unique identifier |
| customer_id | Excluded | Avoid customer memorization |
| restaurant_id | Transformed | Metadata lookup and training-only frequency |
| order_ts | Transformed | Hour, peak-hour and cyclic features |
| city | Included | Location information |
| items | Included | Order quantity |
| order_value_inr | Included | Order value |
| distance_km | Included | Delivery distance |
| prep_time_min | Conditional | Estimated preparation time must be available at inference |
| rider_load | Conditional | Current rider workload must be available at inference |
| weather | Included | Weather conditions |
| payment_mode | Included | Payment selection |
| promo_used | Included | Promotion status |
| delivery_time_min | Target | Never included in model inputs |
| cancelled | Excluded | Future outcome |
| refund_issued | Excluded | Post-order outcome |

Additional exclusions:

- `is_value_outlier`: audit-only indicator.
- Raw restaurant ID and timestamp after feature engineering.
- `is_rain` from linear-family model inputs because it is
  redundant with weather dummy variables.

The `is_rain` feature remains available for constructing the
distance-rain interaction and for tree-family models.

### Fold-safe preprocessing

The original implementation calculated restaurant frequencies
before internal validation and cross-validation splitting.

The corrected implementation uses ETAFeatureTransformer in
`src/eta_features.py`.

Each cross-validation fold learns restaurant frequencies only
from its own fitting subset.

Imputation, scaling and categorical encoding are also fitted
inside each model pipeline.

The final saved model uses restaurant frequencies calculated
from all 9,568 training records.

No test outcomes are used for fitting or hyperparameter selection.

### Prediction-time availability

Preparation time and rider load are assumed to represent
information available when the ETA is generated.

If actual future preparation duration is used instead of an
available estimate, it would constitute leakage.

This assumption must be validated before real deployment.

## 3. Feature Engineering

Implemented in `src/features.py`.

The function `build_features(df, freq_counts)` creates:

| Feature | Description |
|---|---|
| hour | Hour extracted from order timestamp |
| is_peak_hour | 1 for hours 19, 20 and 21 |
| hour_sin | sin(2*pi*hour/24) |
| hour_cos | cos(2*pi*hour/24) |
| restaurant_frequency | Count from fitting data |
| is_rain | 1 for rain or heavy rain |
| distance_rain_interaction | Distance multiplied by rain indicator |
| distance_band | Short, medium or long |
| cuisine | Restaurant cuisine |
| rating | Restaurant rating |
| avg_prep_min | Average restaurant preparation time |
| price_tier | Restaurant price category |

Distance bands:

- Short: greater than 0 and up to 3 km.
- Medium: greater than 3 and up to 8 km.
- Long: greater than 8 km.

Restaurant metadata is joined using restaurant_id with
many-to-one merge validation.

Unknown restaurant IDs receive frequency zero.

The restaurant metadata path is resolved relative to the
project source file rather than the working directory.

### Verification

| Check | Result |
|---|---|
| Training rows preserved | 9,568 |
| Test rows preserved | 2,392 |
| Restaurant metadata IDs | 240 |
| Final frequency total | 9,568 |
| Validation fit frequency total | 7,654 |
| Cyclic encoding verification | Passed |
| Peak-hour boundary verification | Passed |
| Distance-band boundary verification | Passed |
| Unknown restaurant frequency | Zero |
| Working-directory portability | Passed |

## 4. Preprocessing

Shared preprocessing is implemented in
`src/eta_preprocessing.py`.

### Linear-family models

- Median imputation for numerical inputs.
- StandardScaler for numerical inputs.
- Most-frequent imputation for categorical inputs.
- OneHotEncoder with drop="first".
- Unknown categories handled using handle_unknown="ignore".
- Redundant is_rain input excluded.

Used for Linear Regression, Ridge, Lasso, ElasticNet and KNN.

### Tree-family models

- Median numerical imputation.
- Most-frequent categorical imputation.
- OneHotEncoder without dropping reference categories.
- No numerical scaling because tree splits do not require it.
- is_rain retained.

Used for Decision Tree, Random Forest and XGBoost.

### Final model inputs

15 numerical inputs:

items, order_value_inr, distance_km, prep_time_min,
rider_load, promo_used, rating, avg_prep_min, price_tier,
hour, is_peak_hour, hour_sin, hour_cos,
restaurant_frequency, distance_rain_interaction.

5 categorical inputs:

city, weather, payment_mode, cuisine, distance_band.

Final transformed feature count: 31.

## 5. Baseline Model

The baseline predicts the mean delivery time of the fitting
dataset.

| Evaluation | Baseline RMSE |
|---|---:|
| Common validation | 14.309301 |
| Held-out test | 14.749624 |

The validation baseline uses the 7,654-row fitting subset.

The test baseline uses the complete 9,568-row training dataset.

The project target is at least 30% RMSE reduction.

The final model achieves 66.6748% test RMSE reduction.

## 6. Model Development and Validation

All corrected candidate models were evaluated using the same
1,914-row validation subset.

Hyperparameter tuning uses only the 7,654-row fitting subset.

### Validation Model Comparison

| Model | Validation RMSE |
|---|---:|
| Mean baseline | 14.309301 |
| Linear Regression | 4.780783 |
| KNN | 7.080845 |
| Ridge - regularization search | 4.779846 |
| Lasso | 4.774776 |
| ElasticNet | 4.779026 |
| Decision Tree | 8.022118 |
| Random Forest - default | 5.247462 |
| XGBoost | 5.002800 |
| Ridge - grid search | 4.780328 |
| Random Forest - tuned | 5.191379 |

Lasso achieved the lowest validation RMSE.

### Linear Regression

| Metric | Result |
|---|---:|
| Validation RMSE | 4.780783 |
| Validation MAE | 3.475164 |
| Validation R2 | 0.888354 |
| Matrix rank including intercept | 32/32 |

The corrected design matrix is full rank.

### KNN Regression

Odd k values from 3 to 31 were evaluated using shuffled
5-fold cross-validation with random_state=42.

| Metric | Result |
|---|---:|
| Best k | 15 |
| Best CV RMSE | 7.229301 |
| CV standard deviation | 0.176843 |
| Validation RMSE | 7.080845 |
| Validation MAE | 5.412059 |
| Validation R2 | 0.755085 |

KNN performed worse than the linear-family alternatives.

### Regularized Regression

Ten logarithmically spaced alpha values between 0.001 and
1000 were evaluated for each model using 5-fold CV.

ElasticNet used l1_ratio=0.5.

| Model | Best alpha | CV RMSE | CV SD | Validation RMSE |
|---|---:|---:|---:|---:|
| Ridge | 2.154435 | 4.810758 | 0.131806 | 4.779846 |
| Lasso | 0.021544 | 4.805306 | 0.130245 | 4.774776 |
| ElasticNet | 0.001000 | 4.810322 | 0.131931 | 4.779026 |

Ridge applies L2 regularization.

Lasso applies L1 regularization and can shrink coefficients
to zero.

ElasticNet combines L1 and L2 regularization.

The validation-stage Lasso model produced 13 zero coefficients
among 31 transformed features.

ElasticNet selected the lower alpha search boundary.
Further search was not performed because the existing
candidates already substantially exceeded the baseline target.

### Decision Tree and Random Forest

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Training RMSE | 0.000000 | 1.959526 |
| Validation RMSE | 8.022118 | 5.247462 |
| Validation MAE | 5.988819 | 3.888758 |
| Validation R2 | 0.685643 | 0.865493 |
| Train-validation RMSE gap | 8.022118 | 3.287936 |

Decision Tree depth: 34.

Decision Tree leaves: 7,519.

The default Random Forest uses 300 trees, bootstrap sampling
and random_state=42.

Random Forest OOB R2: 0.868063.

The single tree exhibits substantial overfitting.
Random Forest reduces the generalization gap through averaging.

OOB performance is supplementary because preprocessing was
fitted on the complete fitting subset.

### Random Forest Feature Importance

Impurity and permutation importance were compared using
the same transformed feature representation.

Permutation importance uses five repeats and random_state=42.

| Feature | Impurity | Permutation RMSE increase | Permutation SD |
|---|---:|---:|---:|
| distance_km | 0.622966 | 10.271908 | 0.097003 |
| prep_time_min | 0.146382 | 3.269012 | 0.091957 |
| distance_rain_interaction | 0.055594 | 1.480313 | 0.060013 |
| rider_load | 0.028429 | 0.770350 | 0.060320 |
| is_peak_hour | 0.021421 | 0.704352 | 0.049232 |

Both methods identified the same five leading features.

Impurity importance may favor certain feature types.
Permutation importance can be affected by correlated features.

Independent permutation of transformed columns may create
feature combinations that do not occur naturally.

These importance values describe predictive associations,
not causal effects.

### XGBoost

Configuration:

- Objective: reg:squarederror.
- Evaluation metric: RMSE.
- Maximum boosting rounds: 1000.
- Learning rate: 0.05.
- Maximum depth: 6.
- Subsample: 0.8.
- Column subsample: 0.8.
- Early stopping patience: 30 rounds.
- Random state: 42.

Early stopping uses a separate split inside the fitting subset.

| Dataset | Rows |
|---|---:|
| Inner training | 6,123 |
| Inner early-stopping subset | 1,531 |
| Full fitting subset | 7,654 |
| Common validation | 1,914 |

| Metric | Result |
|---|---:|
| Best iteration, zero-based | 133 |
| Selected boosting rounds | 134 |
| Actual rounds before stopping | 164 |
| Inner stopping RMSE | 5.126302 |
| Inner training RMSE at best iteration | 3.835565 |
| Refit training RMSE | 4.004207 |
| Common validation RMSE | 5.002800 |
| Common validation MAE | 3.641747 |
| Common validation R2 | 0.877744 |

The selected 134 boosting rounds were refitted using all
7,654 fitting records.

The common validation subset was not used for early stopping.

## 7. Hyperparameter Search

All corrected searches use:

- Five-fold cross-validation.
- shuffle=True.
- random_state=42.
- Negative root mean squared error scoring.
- Fold-safe feature engineering and preprocessing.
- The 7,654-row fitting subset only.

### GridSearchCV - Ridge

Alpha search space:

0.001, 0.01, 0.1, 1, 10, 100, 500, 1000.

| Metric | Result |
|---|---:|
| Configurations | 8 |
| CV fits | 40 |
| Best alpha | 1 |
| Best CV RMSE | 4.810787 |
| CV standard deviation | 0.131553 |
| Validation RMSE | 4.780328 |
| Validation MAE | 3.474989 |
| Validation R2 | 0.888375 |

### RandomizedSearchCV - Random Forest

Search space:

- n_estimators: 100, 150, 200, 250.
- max_depth: None, 10, 20, 30.
- min_samples_split: 2, 5, 10.
- min_samples_leaf: 1, 2, 4.
- max_features: sqrt, 0.7, 1.0.

Best parameters:

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | 30 |
| min_samples_split | 10 |
| min_samples_leaf | 2 |
| max_features | 0.7 |

| Metric | Result |
|---|---:|
| Configurations | 20 |
| CV fits | 100 |
| Best CV RMSE | 5.330763 |
| CV standard deviation | 0.099820 |
| Validation RMSE | 5.191379 |
| Validation MAE | 3.837557 |
| Validation R2 | 0.868353 |

Total corrected HPO configurations: 28.

Total corrected CV fits: 140.

Best-estimator refits: 2.

### Experiment Log

Canonical path:

`experiments/experiment_log.csv`

| Record category | Count |
|---|---:|
| Historical Ridge | 8 |
| Historical Random Forest | 20 |
| Historical final Linear Regression | 1 |
| Corrected Ridge | 8 |
| Corrected Random Forest | 20 |
| Corrected final Lasso | 1 |
| Total | 58 |

The canonical log contains 11 columns:

run_id, model, data_version, params_json, cv_rmse_mean,
cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes.

All 58 run IDs are unique.

Test metrics are blank for all 56 HPO records.

Supporting artifacts:

- experiments/eta_experiment_log_historical.csv
- experiments/eta_hpo_corrected.csv
- experiments/eta_final_corrected.csv

Historical and corrected evaluation protocols are explicitly
identified in the notes column.

The two protocols should not be treated as one directly
comparable hyperparameter search.

The reconciliation script is idempotent and preserves the
original historical log byte-for-byte.

Training dataset SHA256:

36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef

## 8. Final Model Selection

Lasso Regression was selected based on the lowest corrected
validation RMSE.

Final hyperparameters:

- alpha: 0.021544346900318832.
- max_iter: 10000.

| Metric | Linear Regression | Lasso |
|---|---:|---:|
| Corrected validation RMSE | 4.780783 | 4.774776 |
| Corrected validation MAE | 3.475164 | 3.475399 |
| Corrected validation R2 | 0.888354 | 0.888634 |

The accuracy difference is small.

Lasso was selected because it combines slightly lower
validation RMSE with a sparser coefficient representation.

The selected hyperparameters were frozen before final
audit test evaluation.

The final pipeline was refitted on all 9,568 training records.

## 9. Final Test Evaluation

| Metric | Result |
|---|---:|
| Test rows | 2,392 |
| Test RMSE | 4.915343 |
| Test MAE | 3.527675 |
| Test R2 | 0.888934 |
| Baseline test RMSE | 14.749624 |
| Baseline test MAE | 11.361671 |
| RMSE reduction | 66.6748% |

RMSE improvement is calculated as:

100 * (1 - model_RMSE / baseline_RMSE).

The model exceeds the required 30% RMSE improvement.

### Historical comparison

| Metric | Historical Linear Regression | Corrected Lasso |
|---|---:|---:|
| Test RMSE | 4.922600 | 4.915343 |
| Test MAE | 3.539400 | 3.527675 |
| Test R2 | 0.888600 | 0.888934 |

The corrected model provides a marginal accuracy improvement.

The main improvements are evaluation methodology,
full-rank preprocessing and coefficient sparsity.

### Evaluation disclosure

The held-out test dataset was previously evaluated during
the historical implementation.

The corrected results are therefore an audit re-evaluation,
not a completely unseen first evaluation.

The corrected model was selected using validation results,
and no additional tuning was performed using its test metrics.

## 10. Residual Analysis

Residual = actual delivery time - predicted delivery time.

| Statistic | Minutes |
|---|---:|
| Mean | -0.048788 |
| Standard deviation | 4.915101 |
| Minimum | -16.073420 |
| Maximum | 53.511527 |

The near-zero mean indicates little average signed bias.

However, individual predictions may have substantial errors.

The largest positive residual indicates significant
underestimation for at least one delivery.

## 11. Performance by City

| City | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Bengaluru | 518 | 4.623361 | 3.471977 |
| Delhi | 450 | 4.730033 | 3.361020 |
| Hyderabad | 426 | 4.924408 | 3.408428 |
| Mumbai | 525 | 4.819133 | 3.548234 |
| Pune | 473 | 5.465379 | 3.831800 |

Total evaluated orders: 2,392.

Bengaluru has the lowest RMSE.

Pune has the highest RMSE.

All five cities have RMSE below 5.5 minutes.

## 12. Performance by Distance Band

| Distance band | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Short (0-3 km) | 950 | 3.594054 | 2.811749 |
| Medium (3-8 km) | 1,132 | 4.296161 | 3.414916 |
| Long (>8 km) | 219 | 5.795060 | 4.451724 |
| Missing distance | 91 | 13.777213 | 10.180486 |

Total evaluated orders: 2,392.

Prediction error increases with delivery distance.

Missing-distance orders represent approximately 3.80%
of the test dataset but contribute approximately 29.9%
of total squared prediction error.

Their RMSE is approximately 2.80 times the overall RMSE.

Missing distance is the most important observed data-quality
limitation.

## 13. Sample Predictions

| Actual ETA | Predicted ETA | Absolute error |
|---|---:|---:|
| 44.000000 | 49.500868 | 5.500868 |
| 60.500000 | 56.912999 | 3.587001 |
| 57.000000 | 59.059229 | 2.059229 |
| 38.600000 | 35.467879 | 3.132121 |
| 58.000000 | 58.589114 | 0.589114 |

All five predictions were reproduced independently
from the saved model.

## 14. Saved Model and Integrity

Model path:

`models/eta_pipeline.joblib`

Pipeline architecture:

1. FunctionTransformer.
2. ColumnTransformer.
3. Lasso.

The first step uses build_features with a frequency
dictionary derived from the complete training dataset.

| Verification | Result |
|---|---|
| Model size | 8,441 bytes |
| Model size below 25 MB | Passed |
| Training frequency dictionary | Passed |
| Serialization and reload | Passed |
| Prediction equivalence | Passed |
| Independent metric reproduction | Passed |
| Working-directory portability | Passed |
| Leakage exclusion | Passed |
| Full-rank design matrix | Passed |

Model SHA256:

7200c01cdead0b3c30c2c87ff7793ecd03b2ec62d3531602df3b0de8c579174c

Test dataset SHA256:

1f948266327a5df7b49d728e8ac5362a1060faf2b267970306dc2e7e5cd77c32

Machine-readable evaluation:

`reports/partB_eta_final_metrics.json`

The saved pipeline requires the compatible Python environment,
source modules and data/restaurants.csv at inference time.

## 15. Linear Design Matrix Verification

The actual fitted saved pipeline was used for transformation.

No separate independently fitted preprocessing matrix was used.

| Metric | Result |
|---|---:|
| Training observations | 9,568 |
| Encoded features | 31 |
| Columns including intercept | 32 |
| Matrix rank | 32 |
| Rank deficiency | 0 |

The historical saved model had rank 32 with 33 columns
including the intercept.

The redundant is_rain feature was removed from the linear
preprocessing inputs while retaining weather categories
and distance_rain_interaction.

The corrected matrix is full rank.

### Final Lasso coefficient sparsity

| Metric | Result |
|---|---:|
| Total coefficients | 31 |
| Zero coefficients | 15 |
| Non-zero coefficients | 16 |
| Zero coefficient percentage | 48.3871% |

Leading coefficients:

| Feature | Coefficient |
|---|---:|
| weather_heavy_rain | 13.395832 |
| distance_km | 11.148724 |
| weather_rain | 5.517926 |
| prep_time_min | 4.830422 |
| rider_load | 2.544499 |
| is_peak_hour | 2.443499 |

Numerical coefficients refer to standardized inputs.

Categorical coefficients represent differences from
reference categories.

Coefficient magnitude does not establish causality.

All 31 transformed features are still computed by the
pipeline, even when some coefficients are zero.

## 16. Limitations

1. The dataset is synthetic and may not represent real
   operational delivery conditions.
2. Preparation time and rider load availability must be
   confirmed for real-time prediction.
3. Missing-distance orders exhibit substantially higher error.
4. Long-distance orders have greater prediction uncertainty.
5. Some individual deliveries have large residuals.
6. The held-out test dataset was previously evaluated.
7. Restaurant metadata remains an external inference dependency.
8. Random train/test splitting does not establish future
   temporal generalization.
9. Fresh-environment reproducibility remains a project-level
   verification task.
10. Coefficient sparsity does not remove the corresponding
    feature computation from the saved pipeline.

## 17. Business Recommendations

- Improve delivery-distance collection and validation.
- Monitor missing-distance rates and associated errors.
- Monitor performance by city and distance segment.
- Validate preparation-time and rider-load availability.
- Consider calibrated prediction intervals in future work.
- Monitor changes in weather and operational conditions.
- Evaluate temporal generalization using future delivery data.
- Avoid treating predicted ETA as a guaranteed delivery time.

## 18. Reproduction Commands

Run from the repository root:

```bash
python scripts/partB_eta_pipeline.py
python scripts/partB_regularized.py
python scripts/partB_tree_models.py
python scripts/partB_xgboost.py
python scripts/partB_hyperparameter_search.py
python scripts/partB_eta_final_evaluation.py
python scripts/partB_verify_linear_rank.py
python scripts/partB_reconcile_eta_experiments.py
```

The independent verification script does not retrain
or overwrite the model.

The final evaluation script retrains the model and updates
its machine-readable metrics and corrected final record.

Reconciliation preserves historical experiment records
and regenerates the canonical experiment log.

## 19. Audit Correction Register

| ID | Issue | Resolution |
|---|---|---|
| B-ETA-001 | Relative metadata path | Source-relative path |
| B-ETA-002 | Missing merge cardinality validation | Many-to-one validation |
| B-ETA-003 | Validation-fold frequency leakage | Fold-safe transformer |
| B-ETA-004 | Saved feature transformer integration | Independently verified |
| B-ETA-005 | Rank-deficient saved design matrix | Redundant input excluded |
| B-ETA-006 | Hardcoded dataset hash and logged validation RMSE | Dynamic calculation |
| B-ETA-007 | Rank check inconsistent with saved model | Actual saved pipeline verified |
| B-ETA-008 | Common validation used for early stopping | Separate inner stopping subset |
| B-ETA-009 | Historical experiment overwrite risk | Separate artifacts and reconciliation |

## 20. Conclusion

The corrected ETA component evaluates Linear Regression,
KNN, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest
and XGBoost.

Lasso was selected using corrected validation performance.

Final test RMSE: 4.915343 minutes.

Final test MAE: 3.527675 minutes.

Final test R2: 0.888934.

Baseline RMSE reduction: 66.6748%.

The saved pipeline has a full-rank design matrix,
15 zero coefficients and verified prediction reproducibility.

Missing distance remains the most important observed
data-quality limitation.

The ETA implementation and independent artifact
verification are complete.
