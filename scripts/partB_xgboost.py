
"""Fold-safe XGBoost ETA regression with independent early stopping."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from xgboost import XGBRegressor

from src.eta_features import ETAFeatureTransformer

from src.eta_preprocessing import (
    make_eta_preprocessor,
    make_eta_pipeline
)


def main():

    # 1. Load training data only

    train = pd.read_csv(
        PROJECT_ROOT / "data" / "train.csv"
    )

    X = train.drop(columns=["delivery_time_min"])
    y = train["delivery_time_min"]

    # 2. Common validation split

    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 3. Independent early-stopping split

    X_inner, X_stop, y_inner, y_stop = train_test_split(
        X_fit,
        y_fit,
        test_size=0.2,
        random_state=42
    )

    print("=" * 65)
    print("ETA XGBOOST REGRESSION")
    print("=" * 65)

    print("Training rows:", len(X))
    print("Fit rows:", len(X_fit))
    print("Common validation rows:", len(X_val))
    print("Inner training rows:", len(X_inner))
    print("Early-stopping rows:", len(X_stop))

    # Verify separation of datasets

    assert set(X_inner.index).isdisjoint(X_stop.index)
    assert set(X_inner.index).isdisjoint(X_val.index)
    assert set(X_stop.index).isdisjoint(X_val.index)

    print("Dataset separation: PASSED")

    # 4. Fit preprocessing on inner training only

    preprocessing = Pipeline([
        ("features", ETAFeatureTransformer()),
        (
            "preprocessor",
            make_eta_preprocessor(
                linear_family=False
            )
        )
    ])

    X_inner_processed = preprocessing.fit_transform(
        X_inner
    )

    X_stop_processed = preprocessing.transform(
        X_stop
    )

    inner_frequency_total = sum(
        preprocessing.named_steps[
            "features"
        ].freq_counts_.values()
    )

    assert inner_frequency_total == len(X_inner)

    print(
        "\nInner fit frequency total:",
        inner_frequency_total
    )

    print(
        "Transformed features:",
        X_inner_processed.shape[1]
    )

    # 5. Preserve original XGBoost parameters

    base_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1
    }

    early_stop_model = XGBRegressor(
        **base_params,
        n_estimators=1000,
        early_stopping_rounds=30
    )

    print("\n--- EARLY-STOPPING TRAINING ---")

    early_stop_model.fit(
        X_inner_processed,
        y_inner,
        eval_set=[
            (X_inner_processed, y_inner),
            (X_stop_processed, y_stop)
        ],
        verbose=False
    )

    # XGBoost best_iteration is zero-indexed

    best_iteration = early_stop_model.best_iteration

    best_rounds = best_iteration + 1

    best_score = float(
        early_stop_model.best_score
    )

    evaluation_history = (
        early_stop_model.evals_result()
    )

    print("\n--- EARLY-STOPPING RESULTS ---")

    print("Best iteration:", best_iteration)
    print("Selected boosting rounds:", best_rounds)
    print("Best early-stopping RMSE:", round(best_score, 6))

    print(
        "Actual rounds trained:",
        len(evaluation_history["validation_1"]["rmse"])
    )

    print(
        "Inner training RMSE at best iteration:",
        round(
            evaluation_history[
                "validation_0"
            ]["rmse"][best_iteration],
            6
        )
    )

    assert 1 <= best_rounds <= 1000

    # 6. Refit on complete fit subset
    # No early stopping on common validation

    final_xgb = XGBRegressor(
        **base_params,
        n_estimators=best_rounds
    )

    final_pipeline = make_eta_pipeline(
        final_xgb,
        linear_family=False
    )

    print("\n--- REFITTING SELECTED CONFIGURATION ---")

    final_pipeline.fit(X_fit, y_fit)

    final_frequency_total = sum(
        final_pipeline.named_steps[
            "features"
        ].freq_counts_.values()
    )

    assert final_frequency_total == len(X_fit)

    print("Fit frequency total:", final_frequency_total)

    actual_rounds = (
        final_pipeline.named_steps["model"]
        .get_booster()
        .num_boosted_rounds()
    )

    assert actual_rounds == best_rounds

    print("Final boosting rounds:", actual_rounds)

    # 7. Evaluate on independent common validation

    fit_predictions = final_pipeline.predict(X_fit)
    val_predictions = final_pipeline.predict(X_val)

    train_rmse = np.sqrt(
        mean_squared_error(y_fit, fit_predictions)
    )

    val_rmse = np.sqrt(
        mean_squared_error(y_val, val_predictions)
    )

    val_mae = mean_absolute_error(
        y_val, val_predictions
    )

    val_r2 = r2_score(
        y_val, val_predictions
    )

    print("\n--- XGBOOST VALIDATION RESULTS ---")

    print("Training RMSE:", round(train_rmse, 6))
    print("Validation RMSE:", round(val_rmse, 6))
    print("Validation MAE:", round(val_mae, 6))
    print("Validation R2:", round(val_r2, 6))

    print(
        "Generalization gap:",
        round(val_rmse - train_rmse, 6)
    )

    # 8. Compare against mean baseline

    baseline_predictions = np.full(
        len(y_val),
        y_fit.mean()
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_val, baseline_predictions
        )
    )

    improvement = 100 * (
        1 - val_rmse / baseline_rmse
    )

    print("\n--- BASELINE COMPARISON ---")

    print("Baseline RMSE:", round(baseline_rmse, 6))
    print("RMSE improvement (%):", round(improvement, 4))

    print("\nHeld-out test dataset used: NO")
    print("Common validation used for early stopping: NO")
    print("Saved model overwritten: NO")
    print("Experiment log overwritten: NO")

    print("\nXGBOOST EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
