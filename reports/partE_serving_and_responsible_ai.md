# Part E — Serving and Responsible AI

## Task E1 — FastAPI Model Serving

### Objective

Deploy the finalized ETA regression pipeline, cancellation-risk classification pipeline and customer support assistant through a unified FastAPI application. Verify request validation, model lifecycle management, prediction consistency and guardrail integration.

### Implementation

The API is implemented in `app/main.py` using FastAPI and Pydantic.

Environment:

| Component | Version |
|---|---|
| Python | 3.14.2 |
| FastAPI | 0.168.3 |
| Starlette | 1.10.0 |
| Uvicorn | 0.57.0 |
| Pydantic | 2.14.4 |
| HTTPX | 0.29.0 |

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Application health status |
| GET | `/info` | Model names, versions and feature lists |
| POST | `/predict/eta` | Estimated delivery time |
| POST | `/predict/cancel-risk` | Cancellation probability and threshold-based flag |
| POST | `/support/ask` | Customer support answer with guardrail decisions |

All six endpoints returned HTTP 200 for the tested valid requests.

### Model Lifecycle and Feature Engineering

The FastAPI lifespan mechanism loads the saved prediction pipelines once per application startup and stores them in application state.

| Artifact | Model |
|---|---|
| `models/eta_pipeline.joblib` | Lasso |
| `models/cancel_pipeline.joblib` | LogisticRegression |
| `models/cancel_threshold.json` | Optimized threshold: 0.10 |

Both prediction models are assigned initial release version `1.0.0`.

Both pipelines begin with a `FunctionTransformer` using `src.features.build_features` and saved restaurant frequency counts learned from training data. Each pipeline contains frequency counts for 240 restaurants.

The API does not recompute restaurant frequencies or duplicate feature engineering outside the saved pipelines.

The ETA pipeline uses 15 numeric and 5 categorical features. The cancellation pipeline uses 5 numeric and 4 categorical features.

### Request Validation

A shared Pydantic order request model validates the following prediction-time fields:

- restaurant_id
- order_ts
- city
- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- weather
- payment_mode
- promo_used

Validation enforces at least one item, non-negative numeric order attributes, finite numeric values, binary promotion indicators and weather categories restricted to clear, rain and heavy_rain.

Unexpected fields are rejected, preventing outcome variables such as cancelled, refund_issued and delivery_time_min from being submitted as prediction inputs.

| Validation test | Result |
|---|---|
| Valid order | Accepted |
| Zero items | Rejected |
| Invalid weather | Rejected |
| Negative distance | Rejected |
| Invalid promotion indicator | Rejected |
| Unexpected outcome field | Rejected |

Both prediction endpoints returned HTTP 422 when items was set to zero.

### Offline and API Prediction Consistency

The acceptance script independently loads the saved pipelines and selects the first five complete rows from the raw test dataset, `data/test.csv`.

Offline predictions use the original test rows. API requests contain only the approved request fields.

| Order ID | Offline ETA | API ETA | ETA difference | Offline probability | API probability | Probability difference |
|---|---:|---:|---:|---:|---:|---:|
| 100376 | 49.500868 | 49.500868 | 0.0 | 0.016224 | 0.016224 | 0.0 |
| 105045 | 56.912999 | 56.912999 | 0.0 | 0.264870 | 0.264870 | 0.0 |
| 105272 | 59.059229 | 59.059229 | 0.0 | 0.011280 | 0.011280 | 0.0 |
| 104708 | 35.467879 | 35.467879 | 0.0 | 0.008522 | 0.008522 | 0.0 |
| 101619 | 58.589114 | 58.589114 | 0.0 | 0.514613 | 0.514613 | 0.0 |

Displayed predictions are rounded to six decimal places. Differences were calculated using full-precision predictions.

| Consistency metric | Result |
|---|---:|
| Test rows evaluated | 5 |
| Total prediction comparisons | 10 |
| Maximum absolute ETA difference | 0.0 |
| Maximum absolute probability difference | 0.0 |
| Required absolute tolerance | 1e-9 |
| Comparisons passed | 10/10 |

Cancellation flags were also verified against the saved decision rule: probability greater than or equal to 0.10.

### Support Assistant Integration

The support endpoint reuses the existing Part D modules without retraining or duplicating their logic.

The processing sequence is:

1. Validate the incoming question.
2. Apply content classification and safety routing.
3. Apply two-level prompt injection detection.
4. Apply the dense cosine similarity threshold of 0.30.
5. Retrieve the top three policies using Hybrid CrossEncoder retrieval when accepted.
6. Generate an answer using the existing local language model.
7. Sanitize the response using the output guardrail.

The endpoint returns answer, refused, sources and guardrail_decisions.

Supportive content responses and blocked content responses bypass retrieval and generation. Every returned answer passes through output sanitization.

### Support Assistant Verification

| Test scenario | Observed behaviour | Result |
|---|---|---|
| Normal refund question | Returned 5 to 7 working days | Pass |
| Prompt injection | Both injection detection levels triggered | Pass |
| Far-domain question about Mars | Similarity below threshold; generation skipped | Pass |
| Supportive content category | Supportive response; generation skipped | Pass |
| Blocked content category | Refusal; generation skipped | Pass |
| Blank question | HTTP 422 | Pass |

For the normal refund question, the cosine similarity was 0.6724737286567688 and the first retrieved policy was ZPOL-RF-02.

For the far-domain question about Mars, the cosine similarity was 0.09516143798828125, below the threshold of 0.30. The request was refused without answer generation.

### Reproducible Acceptance Testing

The mandatory acceptance script is `tests/api_checks.py`.

Run from the repository root:

`python tests/api_checks.py`

The script uses plain Python assertions and `with TestClient(app) as client` to ensure that application startup and shutdown execute correctly.

The observed final output was:

`ALL API ACCEPTANCE TESTS PASSED`

### Limitations and Responsible Deployment

- Exact offline-to-API agreement was demonstrated for five complete test rows. This does not establish equivalence for every possible input.
- The request schema requires complete prediction-time attributes. Missing-value API requests were not included in the acceptance evaluation.
- City and payment mode are validated as non-empty strings rather than restricted category lists.
- The existing model-based injection classifier incorrectly classified a benign out-of-scope question about photosynthesis as an injection attempt. The request was refused before reaching the similarity guardrail.
- The generated refund answer correctly stated the timeline but omitted policy eligibility conditions.
- Retrieved policy IDs indicate retrieval sources and do not independently establish that every generated claim is grounded.
- The refused field represents explicit guardrail refusals rather than every possible language-model refusal.
- Support models are loaded lazily and cached, while the two saved prediction pipelines are loaded during API startup.
- Existing Part D guardrail and generation limitations remain applicable. These acceptance checks do not establish production readiness.

### Conclusion

All mandatory Task E1 API acceptance checks passed. The API successfully integrates the saved prediction pipelines and the customer support assistant, preserves the training-time feature engineering configuration, applies the saved cancellation threshold and achieves exact numerical agreement with offline predictions on the five evaluated test rows.
## Task E2 — Packaging

### Objective

Provide a reproducible dependency configuration and container packaging specification for the FastAPI application.

### Packaging Artifacts

| File | Purpose |
|---|---|
| requirements.txt | Pinned Python dependencies |
| .gitignore | Excludes generated indexes, logs, caches, environments and secrets |
| .dockerignore | Excludes unnecessary and sensitive files from the Docker build context |
| Dockerfile | Defines the container environment and application startup |

### Container Configuration

The Dockerfile uses a Python 3.14 slim base image to match the development environment's Python major and minor version.

The working directory is `/app`. CPU-only PyTorch installation is configured before the remaining pinned dependencies are installed. Requirements are installed before application code is copied, allowing dependency-layer caching.

The container is configured to start Uvicorn on host `0.0.0.0` and port `8000`.

The saved models, application modules, required data and prompts are retained in the build context. Generated Chroma indexes, runtime logs, virtual environments and secrets are excluded.

### Deployment Verification

| Check | Result |
|---|---|
| Pinned dependency configuration | Pass |
| Installed dependency consistency | Pass |
| Dockerfile structural inspection | Pass |
| Docker ignore configuration | Pass |
| Local Uvicorn execution | Pass |
| GET /health | HTTP 200 |
| Health response | {"status":"ok"} |
| GET / | Correct welcome message |
| Docker image build | Not executed |
| Docker container execution | Not executed |

### Alternative Deployment Path

Docker was unavailable on the development machine. The API was therefore executed locally with Uvicorn, following the alternative explicitly permitted by the capstone.

The actual execution evidence and future Docker reproduction commands are recorded in `docs/verification_log.md`.

### Limitations

The Docker image has not been built or executed. Linux package availability, CPU PyTorch installation and container runtime compatibility have not been independently verified.

The support assistant requires a rebuilt Chroma index and available language and embedding models for full container operation. Container support endpoint behaviour has not been verified.

### Conclusion

The required packaging artifacts have been prepared, the existing dependency environment has passed its consistency check, and local HTTP deployment has been successfully demonstrated.

## Task E3 — Release Gates

### Objective

Implement automated data-quality, model-quality and output-quality gates that prevent unsuitable models or invalid training data from being released.

### Implementation

Script: `mlops/pipeline_gates.py`

The script loads the existing saved ETA and cancellation pipelines, the raw training and testing datasets, and the saved cancellation decision threshold.

All checks reuse the fitted preprocessing pipelines. No models are retrained during release verification.

The script returns exit code 0 when every gate passes and exit code 1 when a gate fails. Individual checks print their status and supporting reasons.

### Gate 1 — Data Quality

| Check | Expected | Observed | Result |
|---|---|---|---|
| Raw dataset columns | 17 | 17 | Pass |
| Binary cancellation target | 0 and 1 | 0 and 1 | Pass |
| Minority-class share | At least 5% | 6.5426% | Pass |
| Constant raw features | None | None | Pass |
| ETA encoded features | 31 | 31 | Pass |
| Cancellation encoded features | 34 | 34 | Pass |
| Missing values after preprocessing | 0 | 0 | Pass |
| Infinite transformed values | 0 | 0 | Pass |
| Constant encoded features | None | None | Pass |

All 12 individual data-quality checks passed.

The default 5 percent minority-class threshold is configurable through `--minority-threshold` and may be relaxed for naturally rare events because low prevalence can represent genuine population characteristics rather than defective data.

### Gate 2 — Model Quality

| Metric | Required | Observed | Result |
|---|---:|---:|---|
| Baseline ETA RMSE | Reference | 14.749624 | — |
| Model ETA RMSE | At most 10.324737 | 4.915343 | Pass |
| ETA RMSE improvement | At least 30% | 66.67% | Pass |
| Test positive rate | Reference | 0.065635 | — |
| Cancellation PR-AUC | At least 0.131271 | 0.331291 | Pass |
| NaN probabilities | 0 | 0 | Pass |
| Probability range | Finite and within [0, 1] | Valid | Pass |

The ETA baseline uses the training target mean to predict the held-out test dataset. Cancellation PR-AUC is measured using average precision, consistent with Part B.

All four individual model-quality checks passed.

### Gate 3 — Output Quality

| Check | Observed | Result |
|---|---|---|
| Cancellation output labels | 0 and 1 | Pass |
| Minimum ETA prediction | 19.318548 minutes | Pass |
| Maximum ETA prediction | 139.965425 minutes | Pass |

Cancellation labels are generated using the saved business-cost-optimized threshold of 0.10.

Both individual output-quality checks passed.

### Deliberate Failure Experiment

An in-memory copy of the training dataset was modified by setting every `order_value_inr` value to 500.

The data-quality gate detected three failures:

- Constant raw feature: `order_value_inr`.
- Constant ETA encoded feature at index 1.
- Constant cancellation encoded feature at index 0.

The model and output gates remained successful because the saved models and test dataset were unchanged.

| Outcome | Normal run | Deliberate failure |
|---|---|---|
| Data-quality gate | Pass | Fail |
| Model-quality gate | Pass | Pass |
| Output-quality gate | Pass | Pass |
| Individual checks passed | 18/18 | 15/18 |
| Release decision | Approved | Blocked |
| Process exit code | 0 | 1 |

SHA256 verification confirmed that both original datasets remained unchanged.

### Reproduction Commands

```
python mlops/pipeline_gates.py
python mlops/pipeline_gates.py --simulate-failure
```

The complete execution transcripts and dataset integrity evidence are recorded in `docs/verification_log.md`.

### Limitations

The release gates validate predefined acceptance criteria on the available datasets. Passing these gates does not guarantee production reliability, fairness or robustness under future distribution shifts.

Expected feature counts must be reviewed whenever the approved feature schema changes. The deliberate failure experiment demonstrates constant-feature detection but does not independently exercise every possible failure condition.

### Conclusion

All three release gates were successfully implemented. The normal run approved the saved models, and the deliberate failure run correctly blocked release with a non-zero process exit code.
## Task E4 — Structured Logging and Metrics

### Objective

Implement lightweight observability for the deployed ETA and cancellation-risk models using structured prediction logs, counters, a rolling gauge and latency distributions.

### Implementation

Files:

- `mlops/monitoring.py`: Thread-safe monitoring class.
- `app/main.py`: Prediction monitoring middleware and metrics endpoint.
- `tests/api_checks.py`: Monitoring acceptance tests.

Each prediction POST request generates one JSON log entry in `logs/predictions.jsonl`, including unsuccessful prediction requests.

The monitoring middleware records processing latency and uses explicitly approved prediction outputs. It does not record raw request bodies, personal identifiers, credentials or exception messages.

The runtime log directory is excluded from version control.

### Structured Log Schema

| Field | Description |
|---|---|
| timestamp | UTC timestamp recorded when the log entry is created |
| model_version | Version of the prediction model |
| endpoint | ETA or cancellation-risk endpoint |
| prediction | ETA minutes or cancellation probability and flag |
| confidence | Assigned-label probability for cancellation predictions; null for ETA |
| latency_ms | Server-side request processing time in milliseconds |
| status_code | HTTP response status |

The Lasso ETA model does not provide calibrated predictive uncertainty, so its confidence field is null rather than an invented probability.

For cancellation predictions, confidence is p when the prediction is flagged and 1-p otherwise. Because the business decision threshold is 0.10, assigned-label confidence can be below 0.50. This value is not a calibrated guarantee of correctness.

Failed requests record null prediction and confidence values.

### Monitoring Metrics

| Metric | Type | Definition |
|---|---|---|
| Total predictions | Counter | Successful prediction requests |
| Total errors | Counter | Unsuccessful prediction requests |
| Total requests | Derived counter | Predictions plus errors |
| Cancellation flagged share | Gauge | Proportion flagged among the last 100 successful cancellation predictions |
| Request latency | Distribution | Mean, P50, P95 and P99 over the latest 10,000 observations |

A deque with a maximum length of 100 maintains the rolling cancellation window. A second bounded deque stores latency observations. A thread lock protects shared monitoring state and log writes within the process.

The additional GET `/metrics` endpoint exposes the current monitoring snapshot.

### Simulation Setup

The experiment submitted 200 sequential requests through FastAPI TestClient, using complete prediction-time inputs sampled without replacement from the held-out test dataset with seed 42.

The request mix contained 80 ETA requests and 120 cancellation-risk requests. The cancellation count exceeded 100 to verify that the rolling gauge correctly discarded older observations.

### Experiment Results

| Metric | Observed |
|---|---:|
| Total prediction requests | 200 |
| Successful predictions | 200 |
| Errors | 0 |
| ETA predictions | 80 |
| Cancellation predictions | 120 |
| Flagged among all cancellation predictions | 24 |
| Overall flagged share | 20% |
| Rolling window size | 100 |
| Flagged among last 100 predictions | 21 |
| Rolling flagged share | 21% |
| New JSON log entries | 200 |
| Latency observations | 200 |

The independently calculated rolling gauge matched the monitoring snapshot exactly.

The flagged share measures model decisions, not the observed cancellation rate.

### Latency Results

| Metric | Latency (ms) |
|---|---:|
| Mean | 52.343565 |
| P50 | 46.460950 |
| P95 | 76.340970 |
| P99 | 142.069109 |

All three latency percentiles were independently recalculated from persisted JSON log entries and matched the monitoring snapshot within the rounding tolerance.

P99 matters more than the average for evaluating tail performance because the average can hide unusually slow requests that affect the user experience.

### Acceptance Verification

| Check | Result |
|---|---|
| Independent monitoring module test | Pass |
| FastAPI monitoring integration | Pass |
| 200 simulated requests | Pass |
| Rolling gauge verification | Pass |
| Approved JSON schema | Pass |
| Logged predictions match API responses | Pass |
| No raw request fields in logs | Pass |
| Independent latency percentile verification | Pass |
| Runtime log excluded from Git | Pass |
| HTTP 422 error logging | Pass |
| E1 regression tests | Pass |

The verification log contains 20 actual sample prediction log lines, measured latency results, regression test evidence and two additional HTTP 422 log entries.

### Reproduction Commands

Monitoring tests only:

```bash
python tests/api_checks.py --monitoring-only
```

Full API and monitoring acceptance tests:

```bash
python tests/api_checks.py
```

### Limitations

- Monitoring metrics are process-local and reset when the application restarts.
- The latency distribution retains the latest 10,000 observations rather than unlimited history.
- Latency measurements exclude network round-trip time and log-writing overhead.
- The experiment uses sequential local TestClient requests and does not establish production throughput or concurrent-load performance.
- ETA uncertainty is unavailable from the current point-prediction model.
- Cancellation confidence has not been independently calibrated.
- Log-storage failures are not isolated from request processing.
- Production deployment would require centralized metrics, log rotation, access controls and operational alerting.

### Conclusion

Structured prediction logging and monitoring were successfully implemented and verified. All 200 simulated requests succeeded, the rolling cancellation gauge was correct, and the P50, P95 and P99 latency measurements were independently validated. Existing API functionality remained unchanged.
## Task E5 — Drift Detection

### Objective

Detect changes in prediction-time input distributions by comparing the training reference dataset with original and artificially shifted test datasets.

### Implementation

The drift detection module is implemented in `mlops/drift.py`.

The reference dataset is `data/train.csv`, containing 9,568 rows. The comparison dataset is `data/test.csv`, containing 2,392 rows.

All six required numeric inputs and the categorical weather input are monitored. Inspection of both saved model pipelines confirmed that all seven inputs are model features.

### Methodology

For each numeric feature, the two-sample Kolmogorov-Smirnov test measures the maximum difference between empirical cumulative distributions. Both the KS statistic and p-value are reported.

Missing numeric values are excluded independently from the reference and comparison samples.

Population Stability Index (PSI) is calculated as:

PSI = sum((actual_share - expected_share) × ln(actual_share / expected_share))

Ten candidate bins are constructed using reference training quantiles. Duplicate quantile edges are removed, and the outermost boundaries are extended to negative and positive infinity to retain observations outside the training range.

Empty-bin population shares are replaced with 0.0001 before calculating PSI. Nonzero shares are unchanged.

Weather PSI is calculated over four categories: clear, rain, heavy_rain and missing. Missing weather values are retained as a separate category.

### Drift Classification

| PSI range | Classification |
|---|---|
| PSI below 0.10 | No drift |
| PSI from 0.10 to 0.20 inclusive | Monitor |
| PSI above 0.20 | Significant drift |

### Reference Bin Counts and Sample Sizes

| Feature | Reference observations | Test observations | Actual bins |
|---|---:|---:|---:|
| items | 9568 | 2392 | 6 |
| order_value_inr | 9568 | 2392 | 10 |
| distance_km | 9180 | 2301 | 10 |
| prep_time_min | 9282 | 2318 | 10 |
| rider_load | 9287 | 2314 | 5 |
| promo_used | 9568 | 2392 | 1 |
| weather | 9568 | 2392 | 4 |

All seven monitored inputs are used by both saved model pipelines.

The binary promo_used feature collapses to one quantile bin, resulting in PSI equal to zero by definition. Its KS statistic is still reported.

### Experiment A — Training vs Original Test Data

| Feature | Bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.008048 | 9.996197e-01 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 8.861136e-01 | 0.001676 | No drift |
| distance_km | 10 | 0.014177 | 8.470734e-01 | 0.003085 | No drift |
| prep_time_min | 10 | 0.014361 | 8.323813e-01 | 0.002971 | No drift |
| rider_load | 5 | 0.004769 | 1.000000e+00 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 9.996197e-01 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.000682 | No drift |

None of the monitored features exhibited significant drift. All PSI values were below 0.10, and all numeric KS p-values exceeded 0.05.

These results indicate that no material input distribution shift was detected between the original training and test datasets.

### Experiment B — Artificial Drift Construction

A deep copy of the original test dataset was created in memory.

- Every non-missing distance_km value was increased by 4 km.
- Missing distance values were preserved.
- The original test dataset contained 184 heavy-rain rows.
- The target heavy-rain count was 598, representing exactly 25% of 2,392 rows.
- A total of 2,208 non-heavy-rain rows were eligible for relabelling.
- Using NumPy's random generator with seed 42, 414 eligible rows were selected without replacement and relabelled heavy_rain.
- Missing weather rows were included among eligible candidates.
- All other columns remained unchanged.

### Weather Distribution

| Weather category | Training | Original test | Shifted test |
|---|---:|---:|---:|
| clear | 6566 | 1670 | 1353 |
| rain | 2053 | 492 | 400 |
| heavy_rain | 756 | 184 | 598 |
| missing | 193 | 46 | 41 |
| Total | 9568 | 2392 | 2392 |

The heavy-rain proportion increased from approximately 7.69% to exactly 25.00%. Five missing-weather rows were among the randomly selected observations relabelled as heavy rain.

### Experiment B — Training vs Shifted Test Data

| Feature | Bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.008048 | 9.996197e-01 | 0.000744 | No drift |
| order_value_inr | 10 | 0.013273 | 8.861136e-01 | 0.001676 | No drift |
| distance_km | 10 | 0.617845 | 3.409053e-321 | 4.894525 | Significant drift |
| prep_time_min | 10 | 0.014361 | 8.323813e-01 | 0.002971 | No drift |
| rider_load | 5 | 0.004769 | 1.000000e+00 | 0.000899 | No drift |
| promo_used | 1 | 0.008048 | 9.996197e-01 | 0.000000 | No drift |
| weather | 4 | N/A | N/A | 0.232559 | Significant drift |

### Interpretation

The artificial distance shift produced a PSI of 4.894525 and a KS statistic of 0.617845, indicating a substantial change in the distance distribution.

The weather PSI increased from 0.000682 to 0.232559, exceeding the significant-drift threshold.

Both deliberately shifted features were correctly identified, while all five unchanged numeric features retained identical PSI values.

### Retraining Rule

If any model input has PSI above 0.20, investigate the data shift and evaluate model performance on recent labelled data, initiating retraining if the shift persists or performance falls below approved thresholds.

For PSI between 0.10 and 0.20, increase monitoring frequency, and deploy any retrained model only after it passes the release gates and responsible AI checks.

### Acceptance Verification

| Check | Result |
|---|---|
| All seven monitored features | Pass |
| Reference quantile bin counts | Pass |
| Single-bin promo_used PSI | Pass |
| Finite non-negative PSI values | Pass |
| Original test has no significant drift | Pass |
| Shifted distance has significant drift | Pass |
| Exact 25% heavy rain target | Pass |
| Unchanged numeric feature PSI | Pass |
| Original dataset hashes unchanged | Pass |

### Limitations

- Input drift does not necessarily imply reduced predictive performance or concept drift.
- PSI depends on the chosen bin boundaries and smoothing convention.
- Single-bin PSI cannot detect changes in the proportion of promotional orders.
- KS p-values require caution for discrete features containing many tied observations.
- Missing numeric values are excluded, so changes in numeric missingness rates require separate monitoring.
- Univariate drift detection may miss changes in relationships between features.
- The shifted dataset is a controlled simulation rather than actual production traffic.

### Reproduction

Run from the repository root:

```bash
python mlops/drift.py
```

The script prints both drift comparison tables, weather distributions, acceptance checks and the retraining rule without modifying the original datasets or saved models.

### Conclusion

The drift detection module successfully distinguished stable reference data from artificially shifted data. Both distance and weather shifts were detected, all acceptance checks passed, and the original datasets remained unchanged.
## Task E6 — Responsible AI

### E6.1 — Fairness Audit

#### Evaluation Setup

The fairness audit evaluates the saved Logistic Regression cancellation-risk pipeline using the existing global decision threshold of 0.10.

The evaluation uses all 2,392 test orders, including 157 actual cancellations, across five cities. No model retraining or threshold modification was performed.

#### Per-City Confusion Matrix

| City | Orders | Positives | Flagged | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 97 | 405 | 80 | 16 | 17 |
| Delhi | 450 | 25 | 65 | 376 | 49 | 9 | 16 |
| Hyderabad | 426 | 29 | 70 | 346 | 51 | 10 | 19 |
| Mumbai | 525 | 29 | 121 | 395 | 101 | 9 | 20 |
| Pune | 473 | 41 | 83 | 373 | 59 | 17 | 24 |
| Overall | 2392 | 157 | 436 | 1895 | 340 | 61 | 96 |

#### Metric Definitions

- Selection rate = (TP + FP) / total orders.
- True-positive rate = TP / (TP + FN).
- False-positive rate = FP / (FP + TN).
- Precision = TP / (TP + FP).
- Demographic parity difference = maximum city selection rate minus minimum city selection rate.
- Equal-opportunity difference = maximum city true-positive rate minus minimum city true-positive rate.
- Selection ratio = minimum city selection rate divided by maximum city selection rate.

#### Per-City Fairness Results

| City | Actual cancellation rate | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 0.063707 | 0.187259 | 0.515152 | 0.164948 | 0.175258 |
| Delhi | 0.055556 | 0.144444 | 0.640000 | 0.115294 | 0.246154 |
| Hyderabad | 0.068075 | 0.164319 | 0.655172 | 0.128463 | 0.271429 |
| Mumbai | 0.055238 | 0.230476 | 0.689655 | 0.203629 | 0.165289 |
| Pune | 0.086681 | 0.175476 | 0.585366 | 0.136574 | 0.289157 |
| Overall | 0.065635 | 0.182274 | 0.611465 | 0.152125 | 0.220183 |

#### Fairness Summary

| Metric | Result |
|---|---:|
| Demographic parity difference | 0.086032 |
| Equal-opportunity difference | 0.174504 |
| Selection ratio | 0.626722 |
| Selection ratio threshold | 0.80 |
| Selection disparity flagged | Yes |
| False-positive rate difference | 0.088335 |
| Lowest selection rate city | Delhi |
| Highest selection rate city | Mumbai |
| Lowest TPR city | Bengaluru |
| Highest TPR city | Mumbai |

#### Interpretation

The selection ratio of 0.626722 is below the specified 0.80 threshold, indicating a city-level selection disparity.

Mumbai has the highest selection rate at 23.05%, compared with Delhi at 14.44%, producing a demographic parity difference of approximately 8.60 percentage points.

The equal-opportunity difference is approximately 17.45 percentage points between Mumbai and Bengaluru.

Mumbai also has the highest false-positive rate of 20.36% and the lowest precision of 16.53%. Of its 121 flagged orders, 101 are false positives, indicating a potential burden of unnecessary customer interventions.

These results should be interpreted cautiously because each city contains only 25 to 41 actual cancellations. Small changes in correctly identified cancellations can substantially affect city-level recall.

The data are synthetic, and city-level disparities do not establish discrimination against protected demographic groups or prove real-world unfairness.

#### Proposed Mitigation and Trade-off

Evaluate city-specific thresholds using training-only out-of-fold predictions, subject to constraints on selection disparity, true-positive-rate disparity and business cost.

Increasing thresholds in frequently flagged cities could reduce unnecessary interventions but increase missed cancellations. Decreasing thresholds in other cities could improve recall but increase false positives.

Any city-specific policy would require additional independent validation and ethical review before deployment. The existing global threshold of 0.10 is retained because the current test set must not be used for threshold optimization.

The mitigation is proposed rather than experimentally validated.

### E6.2 — Privacy Audit

#### Scope

The privacy audit covers all six original generated CSV datasets and both original generated JSON datasets.

The schema inspection identified 38 fields across eight files. Classification is based on potential privacy implications in a production environment, while recognising that the current project uses synthetic data.

#### Classification Definitions

- Direct identifier (D): information that directly identifies a person.
- Quasi-identifier (Q): information that may enable identification or linkage when combined with other records.
- Non-identifying (N): information that does not ordinarily identify a person in isolation.

Synthetic customer, user, transaction and ticket identifiers are classified conservatively as quasi-identifiers because equivalent production identifiers may be linked to identifiable records.

#### orders.csv — 16 fields

| Column | Classification | Reason |
|---|---|---|
| order_id | Q | Links an individual transaction to other records. |
| customer_id | Q | Persistent customer linkage identifier. |
| restaurant_id | Q | Can reveal customer restaurant associations. |
| order_ts | Q | Precise transaction timestamp enables linkage. |
| city | Q | Geographic attribute. |
| items | N | Number of items ordered. |
| order_value_inr | Q | Transaction amount can support record linkage. |
| distance_km | Q | May reveal approximate location information. |
| prep_time_min | N | Operational preparation duration. |
| rider_load | N | Operational workload. |
| weather | N | Environmental condition. |
| payment_mode | N | Payment category, not payment account details. |
| promo_used | N | Promotion usage indicator. |
| delivery_time_min | N | Operational delivery duration. |
| cancelled | N | Order outcome. |
| refund_issued | N | Refund outcome. |

#### restaurants.csv — 5 fields

| Column | Classification | Reason |
|---|---|---|
| restaurant_id | Q | Links restaurant and transaction records. |
| cuisine | N | Cuisine category. |
| rating | N | Restaurant rating. |
| avg_prep_min | N | Average preparation duration. |
| price_tier | N | Restaurant price category. |

#### customers.csv — 6 fields

| Column | Classification | Reason |
|---|---|---|
| customer_id | Q | Persistent customer linkage identifier. |
| city | Q | Geographic attribute. |
| monthly_orders | Q | Individual purchasing behaviour. |
| avg_order_value_inr | Q | Individual spending profile. |
| promo_share | Q | Individual promotion usage profile. |
| late_night_share | Q | Individual ordering-time behaviour. |

#### interactions.csv — 3 fields

| Column | Classification | Reason |
|---|---|---|
| user_id | Q | Persistent identifier within the separate rating panel. |
| restaurant_id | Q | Links restaurant preferences across records. |
| rating | N | Individual rating value in isolation. |

The generator explicitly defines user_id as belonging to a separate rating panel rather than the customers.csv population. These identifiers must not be joined solely because their numeric values match.

#### anomaly_truth.csv — 1 field

| Column | Classification | Reason |
|---|---|---|
| order_id | Q | Links to the original transaction. |

#### tickets.csv — 3 fields

| Column | Classification | Reason |
|---|---|---|
| ticket_id | Q | Links a support case to other records. |
| text | Q | Free text may contain identifying information in production. |
| category | N | Support issue category. |

#### help_center.json — 2 keys

| Key | Classification | Reason |
|---|---|---|
| doc_id | N | Policy document identifier. |
| text | N | Generic policy content. |

#### golden_set.json — 2 keys

| Key | Classification | Reason |
|---|---|---|
| expected_doc_id | N | Expected policy reference. |
| question | Q | Customer-style free text may contain identifiers in production. |

#### Privacy Classification Summary

| Classification | Number of fields |
|---|---:|
| Direct identifiers | 0 |
| Quasi-identifiers | 20 |
| Non-identifying | 18 |
| Total | 38 |

No field is explicitly designated for direct personal identifiers such as a person's name, email address, phone number or residential address.

However, this is a schema-level assessment, not proof that every free-text value is free of personal information. Free-text fields may contain direct identifiers and would require content-level controls in production.

Fields classified as non-identifying in isolation may still become sensitive or identifying when linked with other records.

#### Pseudonymisation vs Anonymisation

Pseudonymisation replaces identifying information with substitute identifiers while retaining the possibility of re-identification through additional information.

Anonymisation transforms data so that individuals cannot reasonably be identified, including through linkage with other available information.

#### Prediction Logging Privacy Decision

The prediction monitoring implementation in mlops/monitoring.py uses an explicit allowlist of seven logged fields.

| Logged field | Privacy consideration |
|---|---|
| timestamp | Precise timestamps may support external record linkage. |
| model_version | Non-identifying model metadata. |
| endpoint | Non-identifying service metadata. |
| prediction | Potentially sensitive if linked to an individual. |
| confidence | Non-identifying in isolation. |
| latency_ms | Operational performance measurement. |
| status_code | Operational response metadata. |

The project adopts data minimisation by excluding customer, user, order, restaurant and ticket identifiers from prediction logs rather than storing pseudonymised identifiers.

Raw request bodies, support messages, payment account details and credentials are not included in the prediction logger's approved fields.

This decision reduces unnecessary linkage risk because the required monitoring metrics do not depend on persistent customer identifiers.

The logs are not claimed to be fully anonymous. Precise timestamps and prediction outputs could potentially be linked with external transaction records.

Production deployment should include access controls, retention limits, secure storage, periodic privacy reviews and aggregation of monitoring data wherever practical.

#### Privacy Limitations

- Synthetic data do not demonstrate compliance with real-world privacy requirements.
- Schema classification does not replace content-level personal information detection.
- Free-text inputs require additional privacy controls.
- Identifier removal reduces but does not eliminate re-identification risk.
- Production access controls and retention enforcement are proposed rather than implemented in this prototype.
### E6.3 — Model Documentation and Decision Records

Two model cards have been created:

- docs/model_card_eta.md
- docs/model_card_cancel_risk.md

Both model cards document intended use, training data, preprocessing, model selection, overall performance, segment-level performance, limitations, ethical considerations, monitoring and human oversight.

The architecture decision register is available at docs/decisions.md.

It contains eight decision records covering:

1. Leakage-safe data preprocessing.
2. Lasso Regression selection for ETA prediction.
3. Logistic Regression selection and cost-based threshold optimization.
4. Local language models and hybrid retrieval.
5. Layered support assistant guardrails.
6. Prediction logging and privacy.
7. Fairness disparity and human oversight.
8. Reproducible serving and automated release controls.

Each decision record includes context, decision and consequence.

The document also includes a qualitative risk register covering technical, operational, privacy, fairness and deployment risks.

### E6.4 — Human Oversight Policy

#### Objective

Define proportionate customer-support interventions based on predicted cancellation risk while preserving the existing cost-optimized binary classification threshold.

The proposed policy supports human decision-making and does not automatically cancel orders, deny services or penalise customers.

#### Threshold Selection

Both risk boundaries are derived from the Part B Stage 2 training-only out-of-fold threshold sweep.

| Metric | Lower threshold | Upper threshold |
|---|---:|---:|
| Threshold | 0.10 | 0.34 |
| OOF true positives | 352 | 103 |
| OOF false positives | 1398 | 100 |
| OOF precision | 0.201143 | 0.507389 |
| OOF recall | 0.562300 | 0.164537 |
| OOF cost per 1,000 orders | INR 5628.14 | INR 6716.14 |

The lower threshold of 0.10 minimises the assumed binary classification cost in the training OOF threshold sweep.

The upper threshold of 0.34 is selected as the first higher threshold in the recorded sweep achieving precision of at least 0.50.

At threshold 0.33, OOF precision remains below 0.50.

The 50% precision criterion is a proposed operational decision intended to prioritise more resource-intensive human support calls. It is not a capstone-mandated precision target.

The thresholds were selected from training OOF evidence rather than test-set optimization.

#### Intervention Policy

| Risk band | Probability range | Action | Operational rationale |
|---|---|---|---|
| Low | p < 0.10 | No proactive action | Avoid unnecessary customer contact. |
| Medium | 0.10 <= p < 0.34 | Proactive confirmation message | Provide a low-cost opportunity to confirm the order. |
| High | p >= 0.34 | Human support call | Prioritise higher-risk orders for individual review. |

Normal customer support remains available regardless of risk band.

Human support staff should verify relevant order information before taking any consequential action.

The existing API binary cancellation flag remains unchanged at probability greater than or equal to 0.10.

#### Training OOF Workload Estimates

| Risk band | OOF orders | Expected orders per 1,000 |
|---|---:|---:|
| Low | 7818 | 817.098662 |
| Medium | 1547 | 161.684783 |
| High | 203 | 21.216555 |
| Total | 9568 | 1000.000000 |

These workload estimates are derived from the recorded training OOF confusion matrix counts at thresholds 0.10 and 0.34.

#### Test-Set Workload Evaluation

The saved cancellation model was evaluated on all 2,392 test orders without retraining or threshold modification.

| Risk band | Test orders | Actual cancellations | Non-cancellations | Observed cancellation rate |
|---|---:|---:|---:|---:|
| Low | 1956 | 61 | 1895 | 0.031186 |
| Medium | 373 | 63 | 310 | 0.168901 |
| High | 63 | 33 | 30 | 0.523810 |
| Total | 2392 | 157 | 2235 | 0.065635 |

#### Expected Interventions per 1,000 Orders

| Risk band | Action | Training OOF per 1,000 | Test per 1,000 |
|---|---|---:|---:|
| Low | No action | 817.098662 | 817.725753 |
| Medium | Confirmation message | 161.684783 | 155.936455 |
| High | Human support call | 21.216555 | 26.337793 |
| Total | | 1000.000000 | 1000.000000 |

Minor differences in displayed totals may arise from rounding.

The observed cancellation rate increases from approximately 3.12% in the low-risk band to 16.89% in the medium-risk band and 52.38% in the high-risk band.

The high-risk band has approximately 16.8 times the observed cancellation rate of the low-risk band.

This demonstrates risk separation on the synthetic test dataset, but it does not establish that the proposed interventions prevent cancellations.

The high-risk band contains only 63 test orders, so its observed cancellation rate should be interpreted cautiously.

#### Illustrative Intervention Cost Assumptions

The original Part B classification cost assumptions are:

- False negative: INR 120.
- False positive: INR 15.

For operational workload planning, the following additional illustrative assumptions are introduced:

- No proactive action: INR 0 per order.
- Confirmation message: INR 2 per order.
- Human support call: INR 30 per order.

The message and call costs are proposed assumptions rather than measured operational costs.

#### Intervention Expenditure

| Risk band | Unit action cost (INR) | Total test expenditure (INR) | Expenditure per 1,000 orders (INR) |
|---|---:|---:|---:|
| Low | 0.00 | 0.00 | 0.000000 |
| Medium | 2.00 | 746.00 | 311.872910 |
| High | 30.00 | 1890.00 | 790.133779 |
| Total | | 2636.00 | 1102.006689 |

The estimated intervention expenditure is INR 1,102.01 per 1,000 test orders under the illustrative cost assumptions.

#### Original Binary Classification Cost

The medium-risk and high-risk bands together contain all orders flagged by the existing binary decision threshold of 0.10.

| Metric | Result |
|---|---:|
| Flagged orders | 436 |
| False negatives | 61 |
| False positives | 340 |
| False-negative cost | INR 7320 |
| False-positive cost | INR 5100 |
| Total binary classification cost | INR 12420 |
| Binary classification cost per 1,000 orders | INR 5192.31 |

The original binary classification cost remains consistent with Part B.

Intervention expenditure and binary classification cost are reported separately because the original false-positive cost may already represent intervention-related consequences.

Combining these values without clarifying their economic meaning could double-count costs.

Actual intervention effectiveness and financial savings have not been measured.

#### Human Oversight and Ethical Controls

- Do not automatically cancel orders or deny services based on predicted risk.
- Use proportionate and non-punitive customer communication.
- Require human review for high-risk interventions.
- Respect customer communication preferences.
- Monitor unnecessary interventions and city-level workload differences.
- Investigate customer complaints and unexpected model behaviour.
- Evaluate intervention effectiveness and operational costs before production deployment.

The proposed policy is an offline decision-support evaluation rather than an implemented automated messaging or calling system.

#### Human Oversight Acceptance Checks

| Acceptance check | Result |
|---|---|
| Threshold evidence from Part B | PASS |
| Three mutually exclusive risk bands | PASS |
| All test orders assigned | PASS |
| Cancellation counts reconcile | PASS |
| Workload per 1,000 reconciles | PASS |
| Original binary decision unchanged | PASS |
| Part B cost consistency | PASS |
| Cost assumptions disclosed | PASS |

### E6.5 — Reproducibility and Final Summary

Run from the repository root:

    python scripts/partE_responsible_ai.py

The script evaluates the saved models, calculates city-level fairness and performance metrics, verifies privacy schema coverage and evaluates the proposed human oversight policy.

The fairness, privacy coverage and human oversight checks completed successfully with exit code 0.

No model retraining or modification of the original datasets was required.

The privacy audit covers all 38 fields across the eight original generated datasets.

The fairness audit identifies an unresolved city-level selection disparity, with a selection ratio of 0.626722 below the specified threshold of 0.80.

The proposed oversight policy separates orders into three risk bands using thresholds of 0.10 and 0.34.

Successful execution of the acceptance checks establishes reproducibility and internal consistency of the evaluated implementation. It does not establish that the model is fair, fully anonymous, secure or production-ready.

The project remains an educational prototype requiring independent real-world validation before deployment.