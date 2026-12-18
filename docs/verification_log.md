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