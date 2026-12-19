# Architecture Decision Records and Risk Register

## Project Information

| Attribute | Details |
|---|---|
| Project | Zomato Order Intelligence |
| Document | Architecture Decision Records and Risk Register |
| Date | 19 December 2026 |
| Status | Educational prototype |
| Model version | 1.0.0 |

This document records significant technical and responsible AI decisions made during the project, including their context, rationale, consequences and remaining risks.

## ADR-001 — Leakage-Safe Data Preprocessing

### Context

The original synthetic orders dataset contained duplicate records, impossible values, missing information and extreme order values.

Applying preprocessing before splitting the dataset could allow information from the test partition to influence model training.

Post-order outcomes could also introduce target leakage into prediction models.

### Decision

Remove duplicate and impossible records before creating an 80:20 stratified train-test split using random seed 42.

Fit imputation, scaling, categorical encoding and training-dependent feature transformations using training data only.

Use fold-specific preprocessing during classical model cross-validation.

Exclude post-order outcomes and inappropriate identifiers from predictive features.

### Consequence

The cleaned dataset contains 11,960 orders, with 9,568 training orders and 2,392 test orders.

This approach reduces preprocessing leakage and improves reproducibility.

The additional pipeline structure increases implementation complexity but makes training and inference more consistent.

Earlier project experiments examined the test dataset, so the final reported results remain retrospective audit estimates rather than pristine holdout estimates.

## ADR-002 — Select Lasso Regression for ETA Prediction

### Context

Several regression approaches were evaluated to predict delivery duration.

More complex models do not necessarily provide better generalisation, and a simpler model is easier to maintain and interpret.

### Decision

Select Lasso Regression using training-only validation performance.

Use a shared feature engineering function and serialize the complete preprocessing and prediction pipeline.

### Consequence

The final saved model achieves:

- Test RMSE: 4.915343 minutes.
- Test MAE: 3.527675 minutes.
- Test R-squared: 0.888934.
- RMSE improvement over the mean baseline: approximately 66.67%.

The final model has 16 non-zero coefficients and 15 zero coefficients, excluding the intercept.

Lasso provides a relatively compact and interpretable model.

However, nonlinear operational relationships may not be captured adequately, and missing distance information substantially increases prediction error.

## ADR-003 — Select Logistic Regression and a Cost-Based Cancellation Threshold

### Context

Cancellation is an imbalanced classification problem, with approximately 6.5% positive examples.

Accuracy alone is misleading because predicting every order as non-cancelled would produce high accuracy while identifying no cancellations.

False negatives and false positives have different assumed business consequences.

### Decision

Select default Logistic Regression using mean training cross-validation average precision.

Use five-fold out-of-fold training probabilities to evaluate thresholds from 0.05 to 0.95.

Apply the assumed business costs of INR 120 per false negative and INR 15 per false positive.

Select the threshold of 0.10, which minimises the training out-of-fold classification cost.

### Consequence

The saved model achieves test average precision of 0.331291 and ROC-AUC of 0.808783.

At threshold 0.10, test recall is 0.611465 and precision is 0.220183.

The assumed test classification cost is INR 5,192.31 per 1,000 orders, approximately 28.50% lower than the default threshold cost.

The lower threshold identifies more cancellations but also increases false positives and potential customer intervention workload.

The cost assumptions and probability calibration require further validation before production deployment.

## ADR-004 — Use Local Models and Hybrid Retrieval for Customer Support

### Context

The project requires a customer support assistant that operates through a free-path implementation without depending on paid language model APIs.

Dense retrieval alone may miss relevant policy documents, while keyword retrieval may fail when customers paraphrase policy terminology.

### Decision

Use the local Qwen2.5-0.5B-Instruct model for ticket triage and grounded answer generation.

Use all-MiniLM-L6-v2 embeddings and a persistent ChromaDB policy index.

Compare dense retrieval, BM25, reciprocal rank fusion and hybrid cross-encoder reranking.

Select the hybrid cross-encoder retriever based on retrieval evaluation results.

Use a dense similarity threshold of 0.30 to refuse insufficiently supported questions.

Use a deterministic rubric-based judge stub after the local judge model failed to produce sufficiently reliable structured evaluations.

### Consequence

The selected retriever achieves Hit@3 of 0.875 on the 16 golden questions.

The similarity threshold accepts all 16 golden questions and refuses four of eight out-of-scope questions.

The implementation avoids paid inference APIs but still requires local model downloads and computing resources.

Retrieval misses, unsupported near-domain questions and inaccurate generated answers remain significant limitations.

The deterministic judge is reproducible but cannot reliably evaluate all semantic contradictions.

The assistant must not be treated as an authoritative production policy system.

## ADR-005 — Apply Layered Support Assistant Guardrails

### Context

Customer support inputs may contain prompt injection attempts, inappropriate content or requests unrelated to the supported policy documents.

Generated outputs may contain unapproved links or identifying information.

### Decision

Use keyword-based and local-model-based injection detection.

Combine injection detector decisions using an OR rule to prioritise detection recall.

Apply content handling, similarity-based refusal and output sanitisation as additional guardrail layers.

Use an explicit approved-domain allowlist and pattern-based masking of common identifying information.

### Consequence

The combined injection detector achieves recall of 1.00, precision of approximately 0.6667 and accuracy of 0.75 on the 20-example evaluation set.

All eight output sanitisation tests pass.

The OR rule reduces missed injection attempts but increases false positives.

The detector does not meet every desired precision and accuracy target, and the small evaluation dataset does not establish production security.

Additional evaluation and human escalation are required.

## ADR-006 — Minimise Identifiers in Prediction Logs

### Context

Operational monitoring requires prediction counts, error counts, cancellation flag rates and latency measurements.

Persistent customer identifiers are unnecessary for these aggregate monitoring requirements and could increase privacy and linkage risks.

### Decision

Use an explicit prediction logging allowlist containing timestamp, model version, endpoint, prediction, confidence, latency and status code.

Exclude customer, user, order, restaurant and ticket identifiers from prediction logs rather than storing pseudonymised versions.

Do not store raw request bodies, customer support messages or credentials in prediction logs.

Exclude generated prediction logs from version control.

### Consequence

The logging design supports operational monitoring while reducing unnecessary identifier exposure.

The privacy schema audit covers all 38 fields across the eight original generated datasets.

The classification contains zero explicitly designated direct identifier fields, 20 quasi-identifiers and 18 non-identifying fields.

Identifier omission limits persistent customer-level tracing.

Precise timestamps and prediction outputs may still enable linkage with external records, so the logs are not claimed to be fully anonymous.

Production access controls, retention enforcement and secure storage remain necessary.

## ADR-007 — Retain the Global Threshold and Require Human Oversight

### Context

The city-level fairness audit identifies differences in selection rates, true-positive rates and false-positive rates.

The selection ratio is 0.626722, below the specified threshold of 0.80.

The demographic parity difference is 0.086032, and the equal-opportunity difference is 0.174504.

Each city contains only 25 to 41 positive cancellation examples.

### Decision

Retain the existing global cancellation threshold of 0.10.

Report the observed disparities rather than modifying thresholds using test-set outcomes.

Propose future evaluation of city-specific thresholds using training-only out-of-fold predictions and independent validation.

Use a proposed three-band human oversight policy with proportionate interventions instead of automatic adverse decisions.

### Consequence

The project preserves the existing cost-based model configuration and avoids test-driven threshold optimisation.

The observed fairness disparity remains unresolved.

City-specific thresholds may reduce disparities but could increase missed cancellations, false positives or operational costs.

Human oversight can reduce inappropriate automated decisions but introduces additional workload and requires staff training.

The proposed intervention policy and fairness mitigation are not experimentally validated production controls.

## ADR-008 — Use Reproducible Serving and Automated Release Controls

### Context

Models must be served consistently with offline predictions.

Deployment should also detect invalid inputs, deteriorating model performance and changes in input distributions.

The development environment does not currently provide a verified Docker installation.

### Decision

Use FastAPI with saved preprocessing and model pipelines loaded during application startup.

Validate prediction requests using Pydantic schemas.

Use pinned dependencies, a Dockerfile and a Docker ignore file.

Verify the API locally through Uvicorn and FastAPI TestClient.

Implement automated data, model and output release gates, structured monitoring and input drift detection.

### Consequence

The API consistency checks reproduce offline predictions within the required numerical tolerance.

The normal release-gate run passes all 18 checks.

The simulated constant-feature failure is detected and produces a non-zero exit code.

The monitoring test successfully processes 200 prediction requests.

The drift simulation identifies significant distance and weather distribution changes.

The Dockerfile has been prepared, but container build and runtime compatibility have not yet been verified.

Local API validation does not establish container or production deployment readiness.

## Risk Register

The following risk ratings are qualitative engineering assessments rather than statistically estimated probabilities.

| Risk ID | Risk | Likelihood | Impact | Mitigation or control | Status |
|---|---|---|---|---|---|
| R-01 | Target or preprocessing leakage | Medium | High | Training-only preprocessing, fold-safe classical CV and leakage checks | Controlled within evaluated pipelines |
| R-02 | Synthetic-to-real distribution mismatch | High | High | Independent real-world validation before deployment | Open |
| R-03 | Cancellation false positives and unnecessary interventions | High | Medium | Proportionate messages, human review and workload monitoring | Partially controlled |
| R-04 | City-level selection and recall disparities | High | High | Periodic fairness audits and independently validated mitigation | Open |
| R-05 | Unreliable ETA predictions when distance is missing | Medium | High | Input quality monitoring and human review of exceptional estimates | Partially controlled |
| R-06 | Unsupported or incorrect RAG answers | High | High | Grounded retrieval, refusal threshold, evaluation and human escalation | Partially controlled |
| R-07 | Prompt injection and benign-input false refusals | Medium | High | Layered injection detection and expanded evaluation | Partially controlled |
| R-08 | Personal information exposure or record linkage | Medium | High | Identifier omission, output sanitisation, restricted access and retention controls | Partially controlled |
| R-09 | Model or input distribution drift | Medium | High | KS and PSI monitoring, investigation and release-gated retraining | Detection implemented |
| R-10 | Docker or dependency incompatibility | Medium | Medium | Pinned dependencies, local API verification and container testing | Open |
| R-11 | Overreliance on automated predictions | Medium | High | Human oversight and prohibition of automatic adverse decisions | Policy proposed |
| R-12 | Unreliable probability calibration and intervention cost assumptions | Medium | High | Calibration assessment, operational cost measurement and controlled intervention evaluation | Open |

## Risk Review and Escalation

Before any real-world deployment, unresolved high-impact risks must be reviewed by the responsible engineering and operational teams.

Significant input drift, deteriorating performance, persistent fairness disparities or privacy incidents should trigger investigation.

Automated predictions must not be used as the sole basis for consequential decisions affecting customers, restaurants or delivery partners.

Any model update must pass the release gates, API consistency tests and relevant responsible AI evaluations before deployment.

## Supporting Documentation

- docs/model_card_eta.md
- docs/model_card_cancel_risk.md
- docs/verification_log.md
- reports/partB_eta_model.md
- reports/partB_cancel_risk.md
- reports/partD_support_assistant.md
- reports/partE_serving_and_responsible_ai.md

This decision register documents the current educational prototype, including its unresolved risks. It does not constitute production approval or certification.