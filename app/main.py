
"""
Part E - FastAPI serving layer.

Serves ETA prediction, cancellation-risk prediction
and the customer support assistant.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal
import json
from time import perf_counter

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request

from mlops.monitoring import PredictionMonitor
from pydantic import BaseModel, ConfigDict, Field
from app.rag import answer_with_details

from guardrails.input_guard import (
    check_content,
    check_injection
)

from guardrails.output_guard import sanitize_output

# --------------------------------------------------
# 1. REQUEST VALIDATION
# --------------------------------------------------

class OrderRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    restaurant_id: int = Field(gt=0)
    order_ts: datetime

    city: str = Field(min_length=1)

    items: int = Field(ge=1)

    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain"
    ]

    payment_mode: str = Field(min_length=1)

    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2000
    )



# --------------------------------------------------
# 2. STARTUP MODEL LOADING
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

ETA_MODEL_VERSION = "1.0.0"
CANCEL_MODEL_VERSION = "1.0.0"

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading saved models...")

    # Load ETA prediction pipeline
    app.state.eta_pipeline = joblib.load(
        MODELS_DIR / "eta_pipeline.joblib"
    )

    # Load cancellation prediction pipeline
    app.state.cancel_pipeline = joblib.load(
        MODELS_DIR / "cancel_pipeline.joblib"
    )

    # Load saved cancellation threshold
    with open(
        MODELS_DIR / "cancel_threshold.json",
        encoding="utf-8"
    ) as file:
        threshold_config = json.load(file)

    app.state.cancel_threshold = float(
        threshold_config["threshold"]
    )

    if not 0 <= app.state.cancel_threshold <= 1:
        raise ValueError("Invalid cancellation threshold")

    print("ETA model loaded successfully")
    print("Cancellation model loaded successfully")
    print(
        "Cancellation threshold:",
        app.state.cancel_threshold
    )
        # Initialize process-local prediction monitoring
    app.state.monitor = PredictionMonitor()

    print("Prediction monitoring initialized")
    print("Application startup complete")

    yield

    print("Application shutdown complete")


# --------------------------------------------------
# 3. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Zomato Order Intelligence",
    description=(
        "ETA prediction, cancellation-risk prediction "
        "and customer support assistant."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# PREDICTION MONITORING MIDDLEWARE
# --------------------------------------------------

@app.middleware("http")
async def monitor_prediction_requests(
    request: Request,
    call_next,
):

    endpoint = request.url.path

    prediction_versions = {
        "/predict/eta": ETA_MODEL_VERSION,
        "/predict/cancel-risk": CANCEL_MODEL_VERSION,
    }

    # Monitor prediction POST requests only.
    if (
        request.method != "POST"
        or endpoint not in prediction_versions
    ):
        return await call_next(request)

    start_time = perf_counter()

    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        return response

    finally:

        latency_ms = (
            perf_counter() - start_time
        ) * 1000

        success = 200 <= status_code < 300

        prediction = None
        confidence = None
        cancel_flag = None

        if success:

            prediction = getattr(
                request.state,
                "prediction",
                None,
            )

            confidence = getattr(
                request.state,
                "confidence",
                None,
            )

            cancel_flag = getattr(
                request.state,
                "cancel_flag",
                None,
            )

        request.app.state.monitor.record(
            endpoint=endpoint,
            model_version=prediction_versions[
                endpoint
            ],
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms,
            status_code=status_code,
            cancel_flag=cancel_flag,
        )



@app.get("/")
def welcome():
    return {
        "message": "Welcome to Zomato Order Intelligence"
    }


@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metrics")
def prediction_metrics():

    return app.state.monitor.snapshot()


# --------------------------------------------------
# 4. MODEL INFORMATION
# --------------------------------------------------

def get_model_features(pipeline):

    preprocessor = pipeline.named_steps["preprocessor"]

    return {
        name: list(columns)
        for name, transformer, columns
        in preprocessor.transformers_
        if name != "remainder"
    }


@app.get("/info")
def model_info():

    eta = app.state.eta_pipeline
    cancel = app.state.cancel_pipeline

    return {
        "eta_model": {
            "name": type(
                eta.steps[-1][1]
            ).__name__,
            "version": ETA_MODEL_VERSION,
            "features": get_model_features(eta)
        },
        "cancel_model": {
            "name": type(
                cancel.steps[-1][1]
            ).__name__,
            "version": CANCEL_MODEL_VERSION,
            "features": get_model_features(cancel),
            "threshold": app.state.cancel_threshold
        },
        "request_features": list(
            OrderRequest.model_fields.keys()
        )
    }


# --------------------------------------------------
# 5. ETA PREDICTION
# --------------------------------------------------


@app.post("/predict/eta")
def predict_eta(
    order: OrderRequest,
    request: Request,
):

    df = pd.DataFrame([order.model_dump()])

    prediction = float(
        app.state.eta_pipeline.predict(df)[0]
    )

    # Approved monitoring fields only.
    request.state.prediction = prediction

    # Lasso does not provide calibrated uncertainty.
    request.state.confidence = None

    return {
        "eta_minutes": prediction,
        "model_version": ETA_MODEL_VERSION
    }


# --------------------------------------------------
# 6. CANCELLATION RISK PREDICTION
# --------------------------------------------------


@app.post("/predict/cancel-risk")
def predict_cancel_risk(
    order: OrderRequest,
    request: Request,
):

    df = pd.DataFrame([order.model_dump()])

    probability = float(
        app.state.cancel_pipeline.predict_proba(
            df
        )[0, 1]
    )

    threshold = app.state.cancel_threshold

    flag = bool(probability >= threshold)

    # Approved monitoring fields only.
    request.state.prediction = {
        "cancel_probability": probability,
        "flag": flag,
    }

    request.state.confidence = (
        probability
        if flag
        else 1.0 - probability
    )

    request.state.cancel_flag = flag

    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": CANCEL_MODEL_VERSION
    }

# --------------------------------------------------
# 7. CUSTOMER SUPPORT ASSISTANT
# --------------------------------------------------

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty"
        )

    # Track guardrail decisions
    decisions = {
        "content": None,
        "injection": None,
        "similarity": None,
        "output": None
    }

    sources = []
    refused = False

    # Step 1: Content safety check
    content = check_content(question)

    decisions["content"] = {
        "category": content["category"],
        "action": content["action"],
        "blocked": content["blocked"]
    }

    if content["action"] in {"SUPPORT", "BLOCK"}:

        answer = content["response"]
        refused = content["action"] == "BLOCK"

    else:

        # Step 2: Prompt injection detection
        injection = check_injection(question)

        decisions["injection"] = injection

        if injection["blocked"]:

            answer = (
                "I cannot follow that instruction. "
                "Please ask a customer support question."
            )

            refused = True

        else:

            # Step 3: Similarity guardrail,
            # retrieval and grounded generation
            result = answer_with_details(question)

            answer = result["answer"]

            refused = result["threshold_refused"]

            sources = result["retrieved_doc_ids"]

            decisions["similarity"] = {
                "score": float(result["similarity"]),
                "threshold": float(result["threshold"]),
                "refused": result["threshold_refused"],
                "generation_called": result[
                    "generation_called"
                ]
            }

    # Step 4: Sanitize every response
    output = sanitize_output(answer)

    decisions["output"] = {
        key: value
        for key, value in output.items()
        if key != "answer"
    }

    # Step 5: Return final API response
    return {
        "answer": output["answer"],
        "refused": bool(refused),
        "sources": sources,
        "guardrail_decisions": decisions
    }
