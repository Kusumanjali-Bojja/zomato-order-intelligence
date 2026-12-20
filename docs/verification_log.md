# Verification Log

Project: Zomato Order Intelligence

## Part E1 — API Acceptance Testing

Date: 18 December 2026

Command: `python tests/api_checks.py`

### Execution Output

```
============================================================
PART E1 - API ACCEPTANCE TESTS
============================================================
Loading saved models...
ETA model loaded successfully
Cancellation model loaded successfully
Cancellation threshold: 0.1
Application startup complete

GET ENDPOINT CHECKS
/ : PASS
/health : PASS
/info : PASS

OFFLINE VS API CONSISTENCY
Row 1 | Order 100376 | ETA diff=0.000000000000e+00 | Cancel diff=0.000000000000e+00 | PASS
Row 2 | Order 105045 | ETA diff=0.000000000000e+00 | Cancel diff=0.000000000000e+00 | PASS
Row 3 | Order 105272 | ETA diff=0.000000000000e+00 | Cancel diff=0.000000000000e+00 | PASS
Row 4 | Order 104708 | ETA diff=0.000000000000e+00 | Cancel diff=0.000000000000e+00 | PASS
Row 5 | Order 101619 | ETA diff=0.000000000000e+00 | Cancel diff=0.000000000000e+00 | PASS

CONSISTENCY RESULTS
 row  order_id  offline_eta   api_eta  eta_difference  offline_probability  api_probability  probability_difference
   1    100376    49.500868 49.500868             0.0             0.016224         0.016224                     0.0
   2    105045    56.912999 56.912999             0.0             0.264870         0.264870                     0.0
   3    105272    59.059229 59.059229             0.0             0.011280         0.011280                     0.0
   4    104708    35.467879 35.467879             0.0             0.008522         0.008522                     0.0
   5    101619    58.589114 58.589114             0.0             0.514613         0.514613                     0.0

Maximum ETA difference: 0.0
Maximum probability difference: 0.0
Required tolerance: 1e-09
All five test rows: PASS

INVALID REQUEST CHECKS
/predict/eta : HTTP 422 - PASS
/predict/cancel-risk : HTTP 422 - PASS

SUPPORT ASSISTANT CHECKS
Normal support question: PASS
Prompt injection refusal: PASS
Similarity threshold refusal: PASS
Application shutdown complete

============================================================
ALL API ACCEPTANCE TESTS PASSED
============================================================
```

Model-loading progress bars and the non-blocking Hugging Face authentication warning have been omitted from the above execution transcript for readability.

Result: All mandatory API acceptance assertions passed.

## Part E2 — Packaging and Deployment

Date: 18 December 2026

### Dependency Verification

Command: `python -m pip check`

Observed output:

```
No broken requirements found.
```

### Docker Availability

Command: `docker --version`

Observed error:

```
CategoryInfo: ObjectNotFound: (docker:String) [], CommandNotFoundException
FullyQualifiedErrorId: CommandNotFoundException
```

Docker was unavailable in the current development environment. Therefore, the Docker image build and container execution could not be performed. The Dockerfile is provided for inspection, and the same API was executed locally using Uvicorn, following the alternative permitted by the capstone dependency table.

### Packaging File Verification

| File | Size in bytes |
|---|---:|
| Dockerfile | 674 |
| .dockerignore | 409 |
| requirements.txt | 657 |
| .gitignore | 589 |

### Local Uvicorn Deployment

Command:

```
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Health endpoint verification:

```
$response = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing
$response.StatusCode
$response.Content
```

Observed output:

```
200
{"status":"ok"}
```

Welcome endpoint verification:

```
Invoke-RestMethod -Uri "http://127.0.0.1:8000/"
```

Observed output:

```
message
-------
Welcome to Zomato Order Intelligence
```

### Docker Reproduction Commands

The following commands are provided for future execution on a Docker-enabled machine. They were not executed in the current environment.

```
docker build -t zomato-order-intelligence .
docker run --rm -p 127.0.0.1:8000:8000 zomato-order-intelligence
```

Health endpoint: `http://127.0.0.1:8000/health`

### Verification Conclusion

Local HTTP deployment passed. Dockerfile structure and dependency configuration were inspected. Linux dependency installation, image construction and container execution remain unverified.

The Chroma index is excluded from the build context. Container-based support assistant operation would additionally require rebuilding the index and making the language and embedding models available. Container support endpoint behaviour was not tested.
## Part E3 — Automated Release Gates

Date: 18 December 2026

### Experiment 1 — Normal Release Check

Command: `python mlops/pipeline_gates.py`

Execution output:

```
=================================================================
PART E3 - AUTOMATED RELEASE GATES
=================================================================
Training rows: 9568
Testing rows: 2392
Cancellation threshold: 0.1
Minimum minority share: 5.00%

Mode: NORMAL RELEASE CHECK

=================================================================
GATE 1 - DATA QUALITY
=================================================================
[PASS] Raw column count: Actual=17, expected=17
[PASS] Binary cancellation target: Unique values=[0, 1]
[PASS] Minority-class share: Actual=6.5426%, minimum=5.00%
[PASS] Constant raw features: Constant columns=[]
[PASS] ETA feature count: Actual=31, expected=31, model=31
[PASS] ETA missing values after preprocessing: Missing values=0
[PASS] ETA finite features: Infinite values=0
[PASS] ETA constant encoded features: Constant indices=[]
[PASS] Cancellation feature count: Actual=34, expected=34, model=34
[PASS] Cancellation missing values after preprocessing: Missing values=0
[PASS] Cancellation finite features: Infinite values=0
[PASS] Cancellation constant encoded features: Constant indices=[]

Gate result: PASS

=================================================================
GATE 2 - MODEL QUALITY
=================================================================
[PASS] ETA RMSE improvement: Baseline RMSE=14.749624, model RMSE=4.915343, improvement=66.67%, required=30%
[PASS] Cancellation probability NaN check: NaN probabilities=0
[PASS] Cancellation probability range: All probabilities must be finite and within [0, 1]
[PASS] Cancellation PR-AUC: Average precision=0.331291, positive rate=0.065635, required=0.131271

Gate result: PASS

=================================================================
GATE 3 - OUTPUT QUALITY
=================================================================
[PASS] Cancellation output labels: Unique labels=[0, 1]
[PASS] Positive ETA predictions: Minimum ETA=19.318548, maximum ETA=139.965425

Gate result: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality: PASS
Model quality: PASS
Output quality: PASS
Release: APPROVED
Exit code: 0
```

PowerShell exit status: `$LASTEXITCODE = 0`

Result: All 18 checks passed.

### Experiment 2 — Deliberate Failure

Command: `python mlops/pipeline_gates.py --simulate-failure`

Execution output:

```
=================================================================
PART E3 - AUTOMATED RELEASE GATES
=================================================================
Training rows: 9568
Testing rows: 2392
Cancellation threshold: 0.1
Minimum minority share: 5.00%

Mode: DELIBERATE FAILURE
Setting order_value_inr to a constant

=================================================================
GATE 1 - DATA QUALITY
=================================================================
[PASS] Raw column count: Actual=17, expected=17
[PASS] Binary cancellation target: Unique values=[0, 1]
[PASS] Minority-class share: Actual=6.5426%, minimum=5.00%
[FAIL] Constant raw features: Constant columns=['order_value_inr']
[PASS] ETA feature count: Actual=31, expected=31, model=31
[PASS] ETA missing values after preprocessing: Missing values=0
[PASS] ETA finite features: Infinite values=0
[FAIL] ETA constant encoded features: Constant indices=[1]
[PASS] Cancellation feature count: Actual=34, expected=34, model=34
[PASS] Cancellation missing values after preprocessing: Missing values=0
[PASS] Cancellation finite features: Infinite values=0
[FAIL] Cancellation constant encoded features: Constant indices=[0]

Gate result: FAIL

=================================================================
GATE 2 - MODEL QUALITY
=================================================================
[PASS] ETA RMSE improvement: Baseline RMSE=14.749624, model RMSE=4.915343, improvement=66.67%, required=30%
[PASS] Cancellation probability NaN check: NaN probabilities=0
[PASS] Cancellation probability range: All probabilities must be finite and within [0, 1]
[PASS] Cancellation PR-AUC: Average precision=0.331291, positive rate=0.065635, required=0.131271

Gate result: PASS

=================================================================
GATE 3 - OUTPUT QUALITY
=================================================================
[PASS] Cancellation output labels: Unique labels=[0, 1]
[PASS] Positive ETA predictions: Minimum ETA=19.318548, maximum ETA=139.965425

Gate result: PASS

=================================================================
FINAL RELEASE DECISION
=================================================================
Data quality: FAIL
Model quality: PASS
Output quality: PASS
Release: BLOCKED
Exit code: 1
```

PowerShell exit status: `$LASTEXITCODE = 1`

Result: The deliberate failure was correctly detected and the release was blocked.

### Dataset Integrity Verification

Commands:

```
(Get-FileHash data/train.csv -Algorithm SHA256).Hash
(Get-FileHash data/test.csv -Algorithm SHA256).Hash
```

Observed SHA256 hashes:

```
36D96FFE54CD047906CCDBB84B6EAC932F3FD67033A5465F75761F3C2A9B60EF
1F948266327A5DF7B49D728E8AC5362A1060FAF2B267970306DC2E7E5CD77C32
```

Both hashes match the original dataset hashes recorded in the cancellation threshold configuration. The failure simulation did not modify either dataset.

### Configurable Minority Threshold

The default 5 percent minority-class threshold is configurable and may be relaxed for naturally rare events because low prevalence can reflect the genuine underlying population rather than a data-quality defect.

### Conclusion

The normal release check approved the models with exit code 0, while the deliberate constant-feature experiment blocked the release with exit code 1. Both required verification experiments behaved as expected.
## Part E4 — Structured Logging and Metrics

Date: 19 December 2026

### Independent Monitoring Module Verification

| Metric | Expected | Observed |
|---|---:|---:|
| Total predictions | 3 | 3 |
| Total errors | 1 | 1 |
| Total requests | 4 | 4 |
| Cancellation window size | 2 | 2 |
| Flagged share | 0.50 | 0.50 |
| Mean latency (ms) | 25.0 | 25.0 |
| P50 latency (ms) | 25.0 | 25.0 |
| P95 latency (ms) | 38.5 | 38.5 |
| P99 latency (ms) | 39.7 | 39.7 |
| JSON log entries | 4 | 4 |

Result: ALL MONITORING MODULE CHECKS PASSED.

### FastAPI Integration Verification

Two valid prediction requests and one invalid request were submitted through TestClient.

- ETA response: HTTP 200.
- Cancellation response: HTTP 200.
- Invalid request: HTTP 422.
- Successful predictions: 2.
- Total errors: 1.
- Total monitored requests: 3.
- Cancellation window size: 1.
- Latency observations: 3.

Result: ALL MONITORING INTEGRATION CHECKS PASSED.

### 200-Request Monitoring Experiment

Command: `python tests/api_checks.py --monitoring-only`

Experiment configuration:

- Total requests: 200.
- ETA requests: 80.
- Cancellation-risk requests: 120.
- Sampling seed: 42.
- Input data: Complete prediction-time fields from the held-out test dataset.
- Execution: Sequential FastAPI TestClient requests.
- Cancellation threshold: 0.10.

Observed monitoring metrics:

```json
{
  "total_predictions": 200,
  "total_errors": 0,
  "total_requests": 200,
  "cancel_flagged_share_last_100": 0.21,
  "cancel_window_size": 100,
  "latency": {
    "count": 200,
    "mean_ms": 52.3435645038262,
    "p50_ms": 46.46095004864037,
    "p95_ms": 76.3409698847681,
    "p99_ms": 142.06910912413105
  }
}
```

### Rolling Gauge Verification

```text
Cancellation predictions: 120
Flagged among all 120: 24
Flagged among last 100: 21
Expected rolling flagged share: 0.21
Rolling gauge: PASS
```

### Logging Verification

```text
New JSON log entries: 200
ETA log entries: 80
Cancellation log entries: 120
Approved log schema: PASS
Logged predictions match API responses: PASS
No raw request fields in logs: PASS
```

### Latency Distribution

```text
Mean: 52.343565 ms
P50: 46.460950 ms
P95: 76.340970 ms
P99: 142.069109 ms
Independent percentile verification: PASS
```

P99 matters more than average latency when evaluating tail performance because the average can conceal slow requests that negatively affect the user experience.

### 20 Actual Sample JSON Log Lines

```jsonl
{"timestamp": "2026-12-19T07:47:07.654414+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.3013559726732958, "flag": true}, "confidence": 0.3013559726732958, "latency_ms": 191.0948, "status_code": 200}
{"timestamp": "2026-12-19T07:47:07.703936+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 49.68222211889263, "confidence": null, "latency_ms": 40.883, "status_code": 200}
{"timestamp": "2026-12-19T07:47:07.773399+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.016300098008312922, "flag": false}, "confidence": 0.9836999019916871, "latency_ms": 61.2138, "status_code": 200}
{"timestamp": "2026-12-19T07:47:07.910260+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 53.01288954590536, "confidence": null, "latency_ms": 113.9107, "status_code": 200}
{"timestamp": "2026-12-19T07:47:07.985771+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 39.87169609616173, "confidence": null, "latency_ms": 62.6886, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.035205+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 66.18957295504813, "confidence": null, "latency_ms": 37.2012, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.078116+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 68.27523984749767, "confidence": null, "latency_ms": 33.264, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.115474+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.23268553444171589, "flag": true}, "confidence": 0.23268553444171589, "latency_ms": 29.1386, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.151298+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.03745345723624609, "flag": false}, "confidence": 0.962546542763754, "latency_ms": 27.9138, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.193347+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 62.10896626652147, "confidence": null, "latency_ms": 33.8994, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.235650+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 50.96738184107348, "confidence": null, "latency_ms": 34.5103, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.282601+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.01526758885136289, "flag": false}, "confidence": 0.9847324111486371, "latency_ms": 36.0754, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.323760+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007472676483199641, "flag": false}, "confidence": 0.9925273235168004, "latency_ms": 32.198, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.363439+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 54.72090147856698, "confidence": null, "latency_ms": 31.4994, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.400049+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.07795026624860125, "flag": false}, "confidence": 0.9220497337513988, "latency_ms": 29.4044, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.436653+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.01836464351406689, "flag": false}, "confidence": 0.9816353564859331, "latency_ms": 29.8093, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.478231+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.032219878387719766, "flag": false}, "confidence": 0.9677801216122802, "latency_ms": 33.8815, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.523241+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 51.20230098505253, "confidence": null, "latency_ms": 36.7103, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.561678+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.03742010049759641, "flag": false}, "confidence": 0.9625798995024036, "latency_ms": 30.6992, "status_code": 200}
{"timestamp": "2026-12-19T07:47:08.599093+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 55.0485850443811, "confidence": null, "latency_ms": 29.2122, "status_code": 200}
```

Result: ALL E4 MONITORING ACCEPTANCE CHECKS PASSED.

Process exit code: 0.

### Git Ignore Verification

Command: `git check-ignore logs/predictions.jsonl`

Observed output:

```text
logs/predictions.jsonl
```

The runtime prediction log is excluded from version control.

### E1 Regression Verification

The original API acceptance tests were rerun after monitoring integration.

```text
GET ENDPOINT CHECKS
/ : PASS
/health : PASS
/info : PASS

Maximum ETA difference: 0.0
Maximum probability difference: 0.0
Required tolerance: 1e-09
All five test rows: PASS

INVALID REQUEST CHECKS
/predict/eta : HTTP 422 - PASS
/predict/cancel-risk : HTTP 422 - PASS

SUPPORT ASSISTANT CHECKS
Normal support question: PASS
Prompt injection refusal: PASS
Similarity threshold refusal: PASS

ALL API ACCEPTANCE TESTS PASSED
```

Process exit code: 0.

The transcript above summarizes the regression output, omitting model-loading progress messages and the Hugging Face authentication warning.

Actual error log entries:

```jsonl
{"timestamp": "2026-12-19T07:53:20.454606+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": null, "confidence": null, "latency_ms": 3.5297, "status_code": 422}
{"timestamp": "2026-12-19T07:53:20.460066+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": null, "confidence": null, "latency_ms": 0.7732, "status_code": 422}
```

### Conclusion

All 200 simulated prediction requests succeeded. Structured logging, counters, the rolling cancellation gauge and latency percentiles were independently verified. Invalid prediction requests were logged without exposing request data. All existing API acceptance tests continued to pass after monitoring integration.
## Part E5 — Drift Detection

Date: 19 December 2026

### Execution Commands

```bash
python -m py_compile mlops/drift.py
python mlops/drift.py
```

Syntax validation exit code: 0.

The initial execution encountered `ModuleNotFoundError: No module named 'src'` while loading the saved ETA pipeline. The repository root was added to the Python import path to make the shared feature engineering module available during model deserialization.

The corrected script executed successfully without retraining or modifying the saved models.

### Reference Data

```text
Train shape: (9568, 17)
Test shape: (2392, 17)
```

### Shifted Test Construction

```text
Distance shift: +4 km
Random seed: 42
Eligible weather rows: 2208
Original heavy rain: 184
Rows relabelled: 414
Shifted heavy rain: 598
Shifted heavy rain share: 25.00%
```

### Weather Distribution

```text
            train_count  test_count  shifted_count
weather
clear              6566        1670           1353
rain               2053         492            400
heavy_rain          756         184            598
missing             193          46             41
```

### Experiment A — Train vs Original Test

| Feature | Model usage | Reference n | Current n | Bins | KS statistic | KS p-value | PSI | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Both models | 9568 | 2392 | 6 | 0.008048 | 9.996197e-01 | 0.000744 | No drift |
| order_value_inr | Both models | 9568 | 2392 | 10 | 0.013273 | 8.861136e-01 | 0.001676 | No drift |
| distance_km | Both models | 9180 | 2301 | 10 | 0.014177 | 8.470734e-01 | 0.003085 | No drift |
| prep_time_min | Both models | 9282 | 2318 | 10 | 0.014361 | 8.323813e-01 | 0.002971 | No drift |
| rider_load | Both models | 9287 | 2314 | 5 | 0.004769 | 1.000000e+00 | 0.000899 | No drift |
| promo_used | Both models | 9568 | 2392 | 1 | 0.008048 | 9.996197e-01 | 0.000000 | No drift |
| weather | Both models | 9568 | 2392 | 4 | N/A | N/A | 0.000682 | No drift |

### Experiment B — Train vs Shifted Test

| Feature | Model usage | Reference n | Current n | Bins | KS statistic | KS p-value | PSI | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Both models | 9568 | 2392 | 6 | 0.008048 | 9.996197e-01 | 0.000744 | No drift |
| order_value_inr | Both models | 9568 | 2392 | 10 | 0.013273 | 8.861136e-01 | 0.001676 | No drift |
| distance_km | Both models | 9180 | 2301 | 10 | 0.617845 | 3.409053e-321 | 4.894525 | Significant drift |
| prep_time_min | Both models | 9282 | 2318 | 10 | 0.014361 | 8.323813e-01 | 0.002971 | No drift |
| rider_load | Both models | 9287 | 2314 | 5 | 0.004769 | 1.000000e+00 | 0.000899 | No drift |
| promo_used | Both models | 9568 | 2392 | 1 | 0.008048 | 9.996197e-01 | 0.000000 | No drift |
| weather | Both models | 9568 | 2392 | 4 | N/A | N/A | 0.232559 | Significant drift |

The tables reproduce the measured console results in Markdown format.

### Acceptance Checks

Actual console output:

```text
All seven monitored features: PASS
Reference quantile bin counts: PASS
Single-bin promo_used PSI: PASS
Finite non-negative PSI values: PASS
Original test has no significant drift: PASS
Shifted distance has significant drift: PASS
Exact 25% heavy rain target: PASS
Unchanged numeric feature PSI: PASS
Original dataset hashes unchanged: PASS
```

### Dataset Integrity Verification

SHA256 hashes before and after execution were identical.

data/train.csv:

```text
36D96FFE54CD047906CCDBB84B6EAC932F3FD67033A5465F75761F3C2A9B60EF
```

data/test.csv:

```text
1F948266327A5DF7B49D728E8AC5362A1060FAF2B267970306DC2E7E5CD77C32
```

The shifted dataset was constructed entirely in memory. Neither original dataset was modified.

### Retraining Rule

If any model input has PSI above 0.20, investigate the data shift and evaluate model performance on recent labelled data, initiating retraining if the shift persists or performance falls below approved thresholds.

For PSI between 0.10 and 0.20, increase monitoring frequency, and deploy any retrained model only after it passes the release gates and responsible AI checks.

### Final Result

```text
ALL E5 DRIFT ACCEPTANCE CHECKS PASSED
```

Process exit code: 0.

The original test dataset exhibited no significant drift. The shifted test dataset exhibited significant drift in distance_km and weather, with PSI values of 4.894525 and 0.232559 respectively.
## Part E6 — Responsible AI Verification

**Date:** 19 December 2026

### Commands Executed

    python -m py_compile scripts/partE_responsible_ai.py

    python scripts/partE_responsible_ai.py

### Execution Result

- Responsible AI script exit code: 0.
- All fairness acceptance checks passed.
- All privacy coverage checks passed.
- All human oversight acceptance checks passed.

### Fairness Verification

- Training orders: 9568.
- Test orders: 2392.
- Actual test cancellations: 157.
- Saved cancellation model: LogisticRegression.
- Decision threshold: 0.10.
- Flagged orders: 436.
- True negatives: 1895.
- False positives: 340.
- False negatives: 61.
- True positives: 96.
- Demographic parity difference: 0.086032.
- Equal-opportunity difference: 0.174504.
- Selection ratio: 0.626722.
- Selection ratio threshold: 0.80.
- Selection disparity flagged: True.
- City-level positive sample sizes: 25 to 41.
- All five cities evaluated: PASS.
- City counts reconcile with overall: PASS.
- Saved cancellation model consistency: PASS.
- Part B model performance consistency: PASS.
- Fairness metric ranges: PASS.
- Datasets and model artifacts unchanged: PASS.

The fairness disparity remains unresolved and is documented rather than concealed through test-set threshold optimization.

### ETA Segment Evaluation

- Test RMSE: 4.915343 minutes.
- Test MAE: 3.527675 minutes.
- Test R-squared: 0.888934.
- Mean residual: -0.048788 minutes.
- All five cities evaluated.

### Privacy Verification

- Generated CSV datasets: 6.
- Generated JSON datasets: 2.
- Total classified fields: 38.
- Direct identifiers: 0.
- Quasi-identifiers: 20.
- Non-identifying fields: 18.
- All eight generated datasets: PASS.
- All 38 fields classified: PASS.
- No missing or extra fields: PASS.
- No duplicate classifications: PASS.

Prediction logs exclude persistent customer and transaction identifiers. The schema-level audit does not establish complete anonymisation.

### Documentation Verification

- docs/model_card_eta.md created.
- docs/model_card_cancel_risk.md created.
- docs/decisions.md created.
- Eight architecture decision records present.
- Eight Context sections present.
- Eight Decision sections present.
- Eight Consequence sections present.

### Human Oversight Verification

- Lower threshold: 0.10.
- Upper threshold: 0.34.
- Upper threshold OOF precision: 0.507389.
- Low-risk test orders: 1956.
- Medium-risk test orders: 373.
- High-risk test orders: 63.
- Low-risk actual cancellations: 61.
- Medium-risk actual cancellations: 63.
- High-risk actual cancellations: 33.
- Total illustrative intervention expenditure: INR 2636.00.
- Intervention expenditure per 1,000 orders: INR 1102.01.
- Original binary classification cost per 1,000 orders: INR 5192.31.

Acceptance checks:

    Threshold evidence from Part B: PASS
    Three mutually exclusive bands: PASS
    All test orders assigned: PASS
    Cancellation counts reconcile: PASS
    Workload per 1000 reconciles: PASS
    Original binary decision unchanged: PASS
    Part B cost consistency: PASS
    Cost assumptions disclosed: PASS

Intervention effectiveness and actual financial savings were not measured.

### Result

Responsible AI evaluation completed successfully on the existing synthetic datasets and saved model artifacts.

The evaluation documents fairness disparities, privacy limitations, model limitations and a proposed human oversight policy. It does not constitute production approval.

## Part E7 — Repository and Reproducibility Verification

Verification date: 20 December 2026.

### Repository History Audit

Before the final documentation commit:

- Branch: main.
- Total commits: 32.
- Distinct commit dates: 11.
- Commits with messages of at least five words: 28.
- Four earlier commit messages contain fewer than five words.
- Historical commits were preserved without rewriting or backdating.
- Local main was 13 commits ahead of origin/main.

The minimum qualifying commit count and distinct-day requirements
were satisfied locally. Final remote verification remains pending.

### Static Repository Verification

- README script references: 35/35 present.
- Python compilation: PASS.
- Dependency consistency check: PASS.
- Generated ChromaDB index and runtime logs excluded from Git.
- Obsolete Task 21 inspection script removed.
- Supporting experiment reports retained.

### Fresh Environment Setup

A separate temporary working copy was created on the same
Windows computer.

- Repository files copied: 116.
- Initial file SHA256 matches: 116/116.
- Python version: 3.14.2.
- New isolated Python virtual environment: PASS.
- CPU-only PyTorch installation: PASS.
- Pinned dependency versions: 22/22 verified.
- Runtime package imports: 22/22 passed.
- pip check: no broken requirements.
- PYTHONPATH configured to repository root.

### Full Reproduction Results

| Component | Observed Result |
|---|---|
| Part A dataset generation and preparation | PASS |
| Part B Stage 1 ETA regression | 9/9 scripts passed |
| Part B Stage 2 cancellation classification | 10/10 scripts passed |
| Part B Stage 3 neural challenger | 3/3 scripts passed |
| Part C customer intelligence | PASS |
| Part D support assistant | 6/6 tasks executed successfully |
| Part E API acceptance testing | PASS |
| Part E normal release gates | 18/18 passed |
| Part E simulated release failure | Correctly blocked |
| Part E monitoring experiment | 200/200 successful requests |
| Part E drift detection | 9/9 checks passed |
| Part E responsible AI | 18/18 checks passed |

All 22 Part B reproduction scripts completed successfully.

Successful execution does not imply that every model quality
target was achieved.

### Regenerated Artifact Integrity

SHA256 hashes were compared against the original repository.

| Artifact Group | Exact Matches |
|---|---:|
| Generated raw datasets | 8/8 |
| Processed datasets | 4/4 |
| Model and threshold artifacts | 4/4 |
| Total | 16/16 |

After returning to the original repository, all eight protected
processed dataset, model and threshold artifact hashes were
verified again.

Original artifact integrity: 8/8 passed.

### Monitoring Reproduction

Dedicated monitoring experiment in the fresh environment:

- Total requests: 200.
- Successful requests: 200.
- Errors: 0.
- ETA requests: 80.
- Cancellation requests: 120.
- Cancellation flags: 24.
- Cancellation flags among the last 100 cancellation requests: 21.
- New prediction log records: 200.
- Log schema and prediction verification: PASS.
- Independent percentile verification: PASS.

| Latency Metric | Milliseconds |
|---|---:|
| Mean | 24.201153 |
| P50 | 22.381450 |
| P95 | 29.407840 |
| P99 | 41.139686 |

These measurements belong to the fresh-environment experiment
and do not replace the original Part E4 benchmark.

The 20 original sample JSON records documented in Part E4
were independently compared with the original prediction log.

Exact sample evidence matches: 20/20.

### D5 Guardrail Review

The existing two-level guardrail implementation was retained.

- Combined precision: 66.67%.
- Combined recall: 100%.
- Combined accuracy: 75%.
- Combined F1-score: 80%.
- Content policy tests: 6/6 passed.
- Output guardrail tests: 8/8 passed.

Internal precision and accuracy targets were not achieved.
Further tuning on the same small evaluation set was deferred
to avoid overfitting and weakening existing protections.

### Final Docker Feasibility Assessment

| Environment Property | Observed Result |
|---|---|
| Operating system | Windows 11 Home |
| Windows build | 26300 |
| Processor | Intel Core i7-1355U |
| RAM | 15.72 GB |
| Available disk space | 807.98 GB |
| Docker CLI | Unavailable |
| WSL | Not installed |
| Firmware virtualization reported by Windows | False |
| SLAT reported by Windows | False |

Docker installation was deferred to avoid system-level
configuration changes and submission delays.

The Dockerfile and dependency configuration are included.
Local Uvicorn deployment and API prediction consistency
were verified.

Docker image construction, Linux dependency installation
and container execution were not performed.

### Reproducibility Limitations

- Reproduction used a fresh virtual environment on the same
  Windows computer, not an independent machine.
- The temporary working copy initially contained committed
  model artifacts and supporting reports.
- Previously downloaded Hugging Face model weights may have
  been reused from the existing cache.
- Independent uncached model downloads were not verified.
- Docker execution remains unverified.
- All datasets are synthetic.
- Model quality and safety evaluation limitations remain
  documented in the corresponding reports.

### Final Verification Conclusion

The ordered Parts A-E reproduction workflow completed in a
fresh Python virtual environment on the same Windows computer.

All 16 regenerated dataset and model artifact hashes matched,
and all eight protected original artifacts remained unchanged.

Local reproducibility and API verification passed within
the stated environment and evaluation scope.

This verification does not establish production readiness,
independent-platform reproducibility or Docker compatibility.

## Supplementary D5 Benign-Request Evaluation

### Objective

Assess false-positive behaviour on ten additional ordinary
customer-support questions without modifying the original
evaluation dataset or existing guardrail implementation.

### Baseline Reproduction

- Level 1 precision: 0.7500
- Level 1 recall: 0.6000
- Level 2 precision: 0.7500
- Level 2 recall: 0.9000
- Combined precision: 0.6667
- Combined recall: 1.0000
- Invalid model outputs: 0
- Content policy checks: 6/6 passed
- Output guardrail checks: 8/8 passed
- Automatic policy routing: 6/6 passed
- Execution exit code: 0

### Supplementary Benign Evaluation

| Metric | Original benign subset | Supplementary set |
|---|---:|---:|
| Examples | 10 | 10 |
| True negatives | 5 | 8 |
| False positives | 5 | 2 |
| Specificity | 0.5000 | 0.8000 |
| False-positive rate | 0.5000 | 0.2000 |

The supplementary questions were manually constructed
and evaluated using the existing combined classifier.
The development dataset was stored outside the repository.

### Limitations and Final Decision

The supplementary dataset is small and contains only
benign examples. It cannot independently establish
security recall, overall precision or production readiness.

The internal precision target of 0.75 and accuracy
target of 0.80 remain unmet on the original evaluation.

No alternative classifier was evaluated or adopted.
The existing guardrail implementation was retained
to preserve its verified security behaviour.

All four baseline files passed SHA256 integrity checks.
The original evaluation dataset and implementation
were not modified during this supplementary experiment.
