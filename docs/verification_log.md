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