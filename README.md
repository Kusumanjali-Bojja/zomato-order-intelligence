# Zomato Order Intelligence Platform

End-to-end machine learning capstone project using
synthetic food-delivery and customer-support data.

## Project Objectives

- Part A: Data Foundation
- Part B: ETA Regression, Cancellation Risk and Neural Network
- Part C: Customer Segmentation, Anomaly Detection and Recommendation
- Part D: Intelligent Customer Support Assistant
- Part E: Deployment and MLOps

## Environment Setup

Current development environment: Python 3.14.2.

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Validate installed dependencies:

```powershell
python -m pip check
```

Expected result: No broken requirements found.

## Dataset Generation

The project uses synthetic data generated using the
supplied deterministic generator with random seed 2026.

Run from the repository root:

```powershell
python data/generate_data.py
```

Expected output:

- Raw orders: 12,400
- Unique order IDs: 12,000
- Duplicate rows: 400
- Restaurants: 240
- Customers: 1,800
- Cancellation rate: approximately 6.53%
- Rating interactions: 19,694
- Support tickets: 600
- Help-center policies: 18
- Golden retrieval questions: 16

The generated datasets are already included in the repository.
Regeneration is not necessary for normal model evaluation.

## Data Dictionary

### orders.csv

Raw order data containing 12,400 rows and 16 columns,
including deliberately introduced data-quality problems.

| Column | Type | Description |
|---|---|---|
| order_id | Integer | Unique order identifier before duplicate injection |
| customer_id | Integer | Customer identifier; joins to customers.csv |
| restaurant_id | Integer | Restaurant identifier; joins to restaurants.csv |
| order_ts | String | Order timestamp in YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM format |
| city | String | Customer city with inconsistent case, spaces and Bangalore spelling |
| items | Integer | Number of items in the order |
| order_value_inr | Mixed | Basket value in Indian Rupees; some values contain INR prefixes and commas |
| distance_km | Float | Restaurant-to-customer distance in kilometres |
| prep_time_min | Float | Kitchen preparation time in minutes |
| rider_load | Numeric | Number of orders already assigned to the rider |
| weather | String | clear, rain, heavy_rain or NA |
| payment_mode | String | upi, card, cod or wallet |
| promo_used | Binary | Whether a promotion was used: 0 or 1 |
| delivery_time_min | Float | Delivery duration in minutes; ETA regression target |
| cancelled | Binary | Order cancellation indicator; classification target |
| refund_issued | Binary | Refund indicator recorded after the order outcome; leakage feature |

### Supporting Datasets

| File | Records | Columns and meaning |
|---|---:|---|
| restaurants.csv | 240 | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3) |
| customers.csv | 1800 | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share; three hidden behavioural segments |
| anomaly_truth.csv | 120 | order_id of injected anomalous orders; used only to evaluate anomaly detectors |
| interactions.csv | 19694 | user_id, restaurant_id, rating (1 to 5); separate collaborative filtering rating panel |
| tickets.csv | 600 | ticket_id, text, category; six customer-support categories |
| help_center.json | 18 | doc_id and text of synthetic help-center policy documents |
| golden_set.json | 16 | question and expected_doc_id for retrieval evaluation |

### Dataset Notes

- The rating panel contains 2,996 observed users and
  80 restaurants, with approximately 91.78% sparsity.
- Rating-panel user_id is not the customer_id in
  customers.csv.
- Injected anomalies contain unusually large baskets
  of 25 to 39 items and values from approximately
  INR 14,000 to INR 40,000.
- Support ticket categories are delivery_delay, refund,
  wrong_item, payment_failure, food_quality and account.
- Help-center policies are synthetic and do not represent
  official Zomato policies.

## Deliberately Introduced Data-Quality Issues

| Issue | Generator configuration |
|---|---|
| Exact duplicate rows | 400 |
| Mixed timestamp formats | 2400 rows |
| City formatting noise | 1800 selected rows |
| Currency text formatting | 1200 rows |
| Missing distance | 4% |
| Missing preparation time | 3% |
| Missing rider load | 3% |
| Missing weather | 240 rows |
| Zero-item orders | 25 |
| Negative-distance orders | 15 |
| Injected anomalies | 120 |

## Data Leakage Prevention

- refund_issued is recorded after the order outcome
  and must not be used as a prediction feature.
- Target variables must not be included in their own
  model feature sets.
- Imputation and preprocessing statistics must be
  learned from training data only.
- Anomaly ground truth is used for evaluation only.
- Golden retrieval questions are evaluation data.

## Reproducibility

- Data generation seed: 2026.
- Required ML experiment seed: 42.
- Dependencies are pinned in requirements.txt.
- Scripts should be executed from the repository root.
- Experiment results are recorded in Markdown reports
  and experiments/experiment_log.csv.
- Generated ChromaDB indexes and Python cache files
  are excluded from Git tracking.

## Repository Structure

| Directory | Purpose |
|---|---|
| data/ | Generator, raw datasets and processed datasets |
| src/ | Data cleaning and feature engineering |
| scripts/ | Model training and evaluation scripts |
| reports/ | Markdown reports and evaluation results |
| experiments/ | Hyperparameter experiment log |
| models/ | Saved machine learning models |
| prompts/ | Support assistant prompts |
| chroma_store/ | Locally generated retrieval index |

## Final Results Summary

The following results reflect the corrected audit evaluations and the final committed model artifacts.

| Component | Result |
|---|---|
| Clean orders | 11,960 |
| Training / test orders | 9,568 / 2,392 |
| ETA production model | Lasso Regression |
| ETA test RMSE | 4.915343 minutes |
| ETA test MAE | 3.527675 minutes |
| ETA test R² | 0.888934 |
| ETA improvement over mean baseline | 66.67% |
| Cancellation production model | Logistic Regression |
| Cancellation test PR-AUC (average precision) | 0.331291 |
| Cancellation decision threshold | 0.10 |
| Cancellation recall | 0.611465 |
| Cancellation cost per 1,000 orders | INR 5,192.31 |
| Neural challenger test PR-AUC | 0.307021 |
| Neural challenger cost per 1,000 orders | INR 5,223.66 |
| Customer segmentation | 3 clusters |
| Z-score anomaly detection F1 | 1.0000 |
| Item-based recommender RMSE | 1.0055 |
| Few-shot ticket triage overall accuracy | 92% |
| Best retrieval Hit@3 | 0.8750 |
| Best retrieval MRR | 0.863095 |
| RAG similarity threshold | 0.30 |
| Combined injection detection recall | 100% |
| Valid judge evaluations | 16/16 |
| Normal release gates | 18/18 passed |
| Monitoring requests | 200/200 successful |
| Drift acceptance checks | 9/9 passed |
| Privacy audit | 38 fields across 8 datasets |
| City-level fairness selection ratio | 0.626722; flagged |

These results are based on synthetic data and retrospective audit evaluations. They do not establish production readiness.

## Additional Repository Directories

| Directory | Purpose |
|---|---|
| app/ | FastAPI application, ticket triage, retrieval and RAG |
| guardrails/ | Input security, content routing and output sanitisation |
| mlops/ | Release gates, monitoring and drift detection |
| tests/ | Executable API acceptance checks |
| docs/ | Verification evidence, model cards and architecture decisions |
| logs/ | Generated prediction logs; excluded from Git |

The repository retains supporting experiment reports and intermediate metrics required by the reproduction scripts.

## Reproduction Commands

Execute commands from the repository root.

For Windows PowerShell:

```powershell
$env:PYTHONPATH = "."
```

For Linux or macOS:

```bash
export PYTHONPATH=.
```

Use Python 3.14.2 and the pinned dependencies in requirements.txt.

For CPU-only PyTorch installation:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pip check
```

Expected result: No broken requirements found.

Two workflows are provided:

- Quick verification uses the committed datasets and trained models.
- Full reproduction regenerates datasets, model artifacts, experiment results and reports.

Full reproduction should be performed in a separate working copy because several scripts overwrite generated artifacts and reports.

### Quick Verification

Run the following commands in order:

| Command | Expected result |
|---|---|
| `python scripts/partD_build_index.py` | 18 indexed policies with 384-dimensional embeddings |
| `python scripts/test_load_cancel_pipeline.py` | Saved cancellation pipeline verification passes |
| `python mlops/pipeline_gates.py` | 18/18 release gates pass; exit code 0 |
| `python tests/api_checks.py` | API acceptance and 200-request monitoring checks pass |
| `python mlops/drift.py` | 9/9 drift acceptance checks pass |
| `python scripts/partE_responsible_ai.py` | Fairness, privacy and human oversight checks pass |

The support assistant requires local model weights and a generated ChromaDB index. Model weights may be downloaded on first use.

### Part A — Data Foundation

| Command | Expected result |
|---|---|
| `python data/generate_data.py` | 12,400 raw orders and supporting synthetic datasets |
| `python scripts/partA_clean_and_audit.py` | 11,960 clean orders; 9,568 training and 2,392 test orders |

The cleaning workflow removes 400 duplicate rows and 40 impossible orders. Imputation statistics and outlier thresholds are learned from training data.

Main report: `reports/partA_data_audit.md`

### Part B — Stage 1: ETA Regression

Execute in the following order.

| Command | Expected result |
|---|---|
| `python scripts/partB_eta.py` | Mean test baseline RMSE 14.7496; feature checks pass |
| `python scripts/partB_eta_pipeline.py` | Linear validation RMSE 4.780783; KNN RMSE 7.080845 |
| `python scripts/partB_regularized.py` | Lasso validation RMSE 4.774776 |
| `python scripts/partB_tree_models.py` | Random Forest validation RMSE 5.247462 |
| `python scripts/partB_xgboost.py` | XGBoost validation RMSE 5.002800 |
| `python scripts/partB_hyperparameter_search.py` | Corrected hyperparameter search results |
| `python scripts/partB_eta_final_evaluation.py` | Final Lasso test RMSE 4.915343; R² 0.888934 |
| `python scripts/partB_verify_linear_rank.py` | Full-rank linear design matrix, 32/32 |
| `python scripts/partB_reconcile_eta_experiments.py` | 58 consolidated experiment records |

The final ETA model is selected using training-only validation. The saved pipeline includes shared feature engineering, preprocessing and Lasso Regression.

Final artifact: `models/eta_pipeline.joblib`

Main report: `reports/partB_eta_model.md`

Historical experiment records are retained and labelled separately from corrected experiments. They are required by the experiment reconciliation script.

### Part B — Stage 2: Cancellation Risk

| Command | Expected result |
|---|---|
| `python scripts/partB_cancel_risk_audit.py` | Rare-event class imbalance and dummy baseline |
| `python scripts/partB_cancel_leakage_demo.py` | Clean ROC-AUC 0.808783 versus leaky ROC-AUC 0.998102 |
| `python scripts/partB_logistic_regression.py` | Default and balanced Logistic Regression comparison |
| `python scripts/partB_imbalance_cv.py` | Logistic Regression selected; mean CV AP 0.274547 |
| `python scripts/partB_decision_tree_pruning.py` | Pruned tree depth 4; manual Gini verification |
| `python scripts/partB_cancel_threshold_tuning.py` | Training OOF threshold 0.10; test cost INR 5,192.31 per 1,000 |
| `python scripts/partB_cancel_shap_explanation.py` | XGBoost SHAP feature importance and additivity checks |
| `python scripts/partB_cancel_pipeline.py` | Final Logistic Regression pipeline and threshold metadata |
| `python scripts/test_load_cancel_pipeline.py` | Independent saved artifact verification passes |
| `python scripts/partB_consolidate_cancel_report.py` | Eight source reports consolidated; all checks pass |

The classifier is selected using training cross-validation average precision. The business threshold is selected using training out-of-fold predictions and costs of INR 120 per false negative and INR 15 per false positive.

Final artifacts:

- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`

Main report: `reports/partB_cancel_risk.md`

SHAP explains a separate XGBoost experiment rather than the deployed Logistic Regression model.

### Part B — Stage 3: Neural Network Challenger

Complete Stage 2 before running these commands.

| Command | Expected result |
|---|---|
| `python scripts/partB_cancel_neural_network.py` | 4,545 parameters; best epoch 9; validation AP 0.281644 |
| `python scripts/partB_neural_threshold_tuning.py` | Validation-selected threshold 0.71 |
| `python scripts/partB_task21_model_comparison.py` | Neural test AP 0.307021; Logistic Regression retained |

The neural challenger uses the fitted Stage 2 preprocessing and a PyTorch multilayer perceptron.

Final artifact: `models/cancel_mlp.pt`

Main report: `reports/partB_neural_challenger.md`

Logistic Regression remains the production classifier because it offers stronger observed ranking performance, slightly lower observed operating cost and simpler deployment.

### Part C — Customer Intelligence

| Command | Expected result |
|---|---|
| `python scripts/partC_customer_intelligence.py` | 3 customer clusters; Z-score F1 1.0000; recommender RMSE 1.0055 |

The customer intelligence workflow includes KMeans clustering, PCA, anomaly detection and item-based collaborative filtering.

Main report: `reports/partC_customer_intelligence.md`

### Part D — Support Assistant

| Command | Expected result |
|---|---|
| `python scripts/partD_ticket_triage.py` | Zero-shot accuracy 48%; few-shot overall accuracy 92% |
| `python scripts/partD_build_index.py` | 18 policies indexed; 384-dimensional embeddings |
| `python scripts/partD_retrieval_comparison.py` | Hybrid CrossEncoder Hit@3 0.8750; MRR 0.863095 |
| `python scripts/partD_rag_answer.py` | Similarity threshold 0.30; 16 golden and 8 out-of-scope questions evaluated |
| `python scripts/partD_guardrails.py` | Combined injection recall 100%; output sanitisation checks pass |
| `python scripts/partD_judge.py` | 16 valid deterministic judge evaluations |

Main report: `reports/partD_support_assistant.md`

The support assistant uses synthetic help-center policies. These are not official Zomato policies.

### Part E — Serving, MLOps and Responsible AI

| Command | Expected result |
|---|---|
| `python tests/api_checks.py` | Prediction consistency, validation, support and monitoring checks pass |
| `python mlops/pipeline_gates.py` | 18/18 gates pass; exit code 0 |
| `python mlops/pipeline_gates.py --simulate-failure` | Intentional failure detected; exit code 1 |
| `python tests/api_checks.py --monitoring-only` | 200 successful requests; P50, P95 and P99 latency reported |
| `python mlops/drift.py` | 9/9 acceptance checks pass; simulated distance and weather drift detected |
| `python scripts/partE_responsible_ai.py` | Fairness, privacy and human oversight checks pass |

The simulated gate failure is intentional and must not be interpreted as a failed normal release.

Monitoring latency measurements vary with hardware and system load.

Main report: `reports/partE_serving_and_responsible_ai.md`

## Running the API

Ensure the project dependencies are installed and the saved model artifacts are available.

Rebuild the local support retrieval index if necessary:

```powershell
python scripts/partD_build_index.py
```

Start the API:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Expected result: Uvicorn starts and loads the saved ETA and cancellation models.

Open the interactive API documentation:

`http://127.0.0.1:8000/docs`

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | Welcome message |
| GET | /health | Service health |
| GET | /info | Model and feature metadata |
| GET | /metrics | Monitoring counters and latency statistics |
| POST | /predict/eta | Delivery-time prediction |
| POST | /predict/cancel-risk | Cancellation probability and risk flag |
| POST | /support/ask | Guarded support assistant |

### Health Check

From a second PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

### Prediction Example

```powershell
$order = @{
    restaurant_id = 1
    order_ts = "2026-12-19T19:30:00"
    city = "Hyderabad"
    items = 3
    order_value_inr = 650
    distance_km = 4.5
    prep_time_min = 18
    rider_load = 2
    weather = "clear"
    payment_mode = "upi"
    promo_used = 0
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/predict/eta" `
    -ContentType "application/json" `
    -Body $order

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/predict/cancel-risk" `
    -ContentType "application/json" `
    -Body $order
```

Expected result: A finite ETA prediction and a cancellation probability between zero and one, together with the corresponding model metadata.

Invalid requests, including zero-item orders, are rejected with HTTP status 422.

### Support Assistant Example

```powershell
$question = @{
    question = "How long does a cancelled order refund take?"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/support/ask" `
    -ContentType "application/json" `
    -Body $question
```

Expected result: A support response containing an answer or refusal, source identifiers and guardrail decisions.

The support assistant is experimental. Generated answers must not be treated as authoritative customer-service decisions.

## Docker Deployment

The Dockerfile uses a slim Python base image, pinned dependencies and CPU-only PyTorch.

Build the image:

```powershell
docker build -t zomato-order-intelligence .
```

Run the container:

```powershell
docker run --rm -p 127.0.0.1:8000:8000 zomato-order-intelligence
```

Verify the health endpoint:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected result, if the container builds and starts successfully: HTTP 200 and status ok.

### Current Deployment Verification Status

- Dockerfile and .dockerignore are included.
- Local Uvicorn deployment has been verified.
- Local API prediction consistency has been verified.
- Docker CLI and WSL are unavailable in the current Windows development environment. Firmware virtualization was reported as disabled.
- Docker installation was deferred to avoid system-level changes and submission delays. Docker image build and container execution were not performed. Local Uvicorn deployment was used as the alternative.
- Fresh-environment dependency installation was verified using Python 3.14.2 in a new virtual environment. All 22 pinned dependencies and runtime imports passed verification, with no dependency conflicts.

The generated ChromaDB index and downloaded model weights are not bundled as tracked repository artifacts. Container-based support answering requires additional index and model setup.

## Free-Path Technology Choices

| Component | Selected implementation |
|---|---|
| Data analysis | pandas, NumPy and SciPy |
| Classical machine learning | scikit-learn and XGBoost |
| Neural network | PyTorch on CPU |
| Local language model | Qwen/Qwen2.5-0.5B-Instruct |
| Dense embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Sparse retrieval | BM25 |
| Vector database | ChromaDB |
| Hybrid retrieval | Reciprocal Rank Fusion and CrossEncoder reranking |
| CrossEncoder | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Answer evaluation | Deterministic judge stub |
| API | FastAPI and Uvicorn |
| Packaging | Dockerfile with local Uvicorn fallback |
| Monitoring | Local JSONL logs and in-process metrics |

No paid language-model API is required. Initial model downloads require internet access.

The deterministic judge stub is used because the local generative judge did not produce sufficiently reliable structured evaluations. Stub scores are approximate evaluation signals rather than independent proof of answer correctness.

## Monitoring and Release Controls

Prediction requests generate structured JSONL records in `logs/predictions.jsonl`.

The monitoring implementation records timestamps, model versions, endpoint names, predictions, confidence fields, latency and response status without logging raw request bodies.

ETA confidence is currently null because calibrated per-request regression uncertainty is not implemented.

The metrics endpoint exposes successful prediction counts, errors, recent cancellation flag rates and latency statistics.

Release gates validate data quality, feature matrices, model performance and prediction validity.

Drift detection uses KS statistics and Population Stability Index. Significant drift triggers investigation and evaluation before any retraining or deployment decision.

Monitoring is process-local and resets when the application restarts.

## Responsible AI and Known Limitations

- All datasets are synthetic. Real-world model validity has not been established.
- The held-out test set was previously evaluated during development. Final results are retrospective audit evaluations.
- Cancellation probabilities and ETA predictions do not establish calibrated uncertainty.
- City-level fairness analysis identifies a selection-rate ratio of 0.626722, below the illustrative 0.80 screening threshold.
- Fairness disparities require investigation; they are not proof of unlawful discrimination.
- The human oversight policy proposes no proactive action, confirmation messages or human support calls according to risk bands. Actual interventions are not implemented.
- No customer order should be automatically cancelled or denied solely because of a model prediction.
- The privacy audit covers dataset schemas. It does not establish complete anonymisation or regulatory compliance.
- The RAG similarity threshold accepts all 16 golden questions but refuses only 4 of 8 out-of-scope questions.
- Combined injection detection achieved 100% recall but only 66.67% precision on the small evaluation set.
- Generated support answers may be incorrect, incomplete or unsupported.
- The deterministic judge can overrate incorrect answers and underrate correct answers.
- Full Parts A-E reproduction passed in a separate working copy with a fresh Python virtual environment on the same Windows computer. All 22 Part B reproduction scripts completed successfully. All 16 regenerated dataset and model artifact SHA256 hashes matched the original artifacts, and all eight protected original artifacts remained unchanged. Independent-machine reproduction, uncached model downloads and Docker execution remain unverified. The reproduction copy initially contained committed artifacts and reports.

## Verification and Documentation

| Document | Purpose |
|---|---|
| `docs/verification_log.md` | Executed acceptance checks and observed results |
| `docs/model_card_eta.md` | ETA model intended use, performance and limitations |
| `docs/model_card_cancel_risk.md` | Cancellation model performance, fairness and limitations |
| `docs/decisions.md` | Architecture decisions and risk register |
| `experiments/experiment_log.csv` | Historical and corrected experiment records |

Expected numerical results refer to the recorded development environment. Small numerical differences may occur across platforms and hardware.

Never load joblib or PyTorch model artifacts from untrusted sources.

The committed reports and verification log distinguish executed checks from proposed or unverified deployment activities.
