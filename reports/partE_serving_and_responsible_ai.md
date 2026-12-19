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