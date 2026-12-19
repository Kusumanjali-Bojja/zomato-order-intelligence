
"""Part E4: Structured prediction logging and monitoring."""

import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

LOG_PATH = ROOT / "logs" / "predictions.jsonl"


class PredictionMonitor:
    """Thread-safe, process-local prediction monitoring."""

    def __init__(self, log_path=LOG_PATH):

        self.log_path = Path(log_path)

        self.lock = Lock()

        self.total_predictions = 0
        self.total_errors = 0

        # Retain the last 100 cancellation decisions.
        self.recent_cancel_flags = deque(maxlen=100)

        # Bound memory usage for latency observations.
        self.latencies_ms = deque(maxlen=10000)

    def record(
        self,
        endpoint,
        model_version,
        prediction,
        confidence,
        latency_ms,
        status_code,
        cancel_flag=None,
    ):
        """Record one prediction request."""

        success = 200 <= status_code < 300

        entry = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 6),
            "status_code": int(status_code),
        }

        with self.lock:

            # Store only explicitly approved output fields.
            self.log_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.log_path.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(
                    json.dumps(
                        entry,
                        allow_nan=False,
                    ) + "\n"
                )

            if success:

                self.total_predictions += 1

                if (
                    endpoint == "/predict/cancel-risk"
                    and cancel_flag is not None
                ):
                    self.recent_cancel_flags.append(
                        int(cancel_flag)
                    )

            else:

                self.total_errors += 1

            self.latencies_ms.append(
                float(latency_ms)
            )

    def snapshot(self):
        """Return current counters, gauge and percentiles."""

        with self.lock:

            flag_count = len(
                self.recent_cancel_flags
            )

            flagged_share = (
                sum(self.recent_cancel_flags) / flag_count
                if flag_count else None
            )

            latencies = np.asarray(
                self.latencies_ms,
                dtype=float,
            )

            if len(latencies):

                p50, p95, p99 = np.percentile(
                    latencies,
                    [50, 95, 99],
                )

                latency_metrics = {
                    "count": len(latencies),
                    "mean_ms": float(latencies.mean()),
                    "p50_ms": float(p50),
                    "p95_ms": float(p95),
                    "p99_ms": float(p99),
                }

            else:

                latency_metrics = {
                    "count": 0,
                    "mean_ms": None,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None,
                }

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "total_requests": (
                    self.total_predictions
                    + self.total_errors
                ),
                "cancel_flagged_share_last_100": flagged_share,
                "cancel_window_size": flag_count,
                "latency": latency_metrics,
            }
