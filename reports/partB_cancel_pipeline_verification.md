# Final Cancellation Pipeline Verification

## Model and preprocessing

- Selected classifier: Default Logistic Regression.
- Selection criterion: training CV average precision.
- Mean CV PR-AUC: 0.274547
- First step: FunctionTransformer(src.features.build_features).
- Restaurant frequency counts stored in kw_args.
- Counts use training data only and no target values.
- Nine approved inputs retained by ColumnTransformer.
- Additional engineered features are not used by this classifier.
- Median/mode imputation and scaling fitted on training only.
- Drop-first one-hot encoding.
- Encoded features: 34
- Design matrix rank: 35/35
- Reference pipeline prediction equivalence: PASSED.

## Test results

- Threshold: 0.10
- TN: 1895, FP: 340, FN: 61, TP: 96
- PR-AUC: 0.331291
- ROC-AUC: 0.808783
- Cost per 1000 orders: INR 5192.31
- Results are audit re-evaluations.

## Five example predictions

|      order_id |   actual |   probability |   flagged |
|--------------:|---------:|--------------:|----------:|
| 100376.000000 | 0.000000 |      0.016224 |  0.000000 |
| 105045.000000 | 0.000000 |      0.264870 |  1.000000 |
| 105272.000000 | 0.000000 |      0.011280 |  0.000000 |
| 104708.000000 | 0.000000 |      0.008522 |  0.000000 |
| 101619.000000 | 1.000000 |      0.514613 |  1.000000 |

## Saved artifacts

- models/cancel_pipeline.joblib
- models/cancel_threshold.json
- Model size: 3488 bytes
- Model SHA-256: 14c1a482ae52532801bcb0a4bd7211451761a391e509ec4016be059c52ebe601
- Training SHA-256: 36d96ffe54cd047906ccdbb84b6eac932f3fd67033a5465f75761f3c2a9b60ef
- Test SHA-256: 1f948266327a5df7b49d728e8ac5362a1060faf2b267970306dc2e7e5cd77c32
- Threshold metadata contains the matching model hash.
- Serialization and prediction equality checks: PASSED.
- Never load a joblib artifact from an untrusted source.
- Independent fresh-process loading verification follows.
