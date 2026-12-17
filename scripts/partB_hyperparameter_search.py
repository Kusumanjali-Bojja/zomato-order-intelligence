
"""Fold-safe ETA hyperparameter search and experiment logging."""

import sys
import json
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    KFold,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.eta_preprocessing import make_eta_pipeline


TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"

LOG_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "experiment_log.csv"
)

AUDIT_LOG_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "eta_hpo_corrected.csv"
)


def collect_results(
    search,
    model_name,
    run_prefix,
    data_hash,
    X_val,
    y_val,
    fit_rows
):

    results = search.cv_results_

    best_pipeline = search.best_estimator_

    frequency_total = sum(
        best_pipeline.named_steps[
            "features"
        ].freq_counts_.values()
    )

    assert frequency_total == fit_rows

    predictions = best_pipeline.predict(X_val)

    val_rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    val_mae = mean_absolute_error(
        y_val, predictions
    )

    val_r2 = r2_score(
        y_val, predictions
    )

    print(f"\n--- {model_name.upper()} BEST RESULTS ---")

    print("Best parameters:", search.best_params_)
    print("Best CV RMSE:", round(-search.best_score_, 6))

    print(
        "CV STD:",
        round(
            results["std_test_score"][
                search.best_index_
            ],
            6
        )
    )

    print("Validation RMSE:", round(val_rmse, 6))
    print("Validation MAE:", round(val_mae, 6))
    print("Validation R2:", round(val_r2, 6))
    print("Fit frequency total:", frequency_total)

    rows = []

    for i, params in enumerate(results["params"]):

        is_best = i == search.best_index_

        notes = (
            "Corrected fold-safe 5-fold CV; "
            "shuffle=True; seed=42; "
            "fit subset only"
        )

        if is_best:
            notes += "; best CV candidate"

        rows.append({
            "run_id": f"{run_prefix}_{i + 1:02d}",
            "model": model_name,
            "data_version": data_hash,
            "params_json": json.dumps(
                params,
                sort_keys=True
            ),
            "cv_rmse_mean": (
                -results["mean_test_score"][i]
            ),
            "cv_rmse_std": (
                results["std_test_score"][i]
            ),
            "val_rmse": (
                val_rmse if is_best else np.nan
            ),
            "test_rmse": np.nan,
            "test_mae": np.nan,
            "test_r2": np.nan,
            "notes": notes
        })

    summary = {
        "model": model_name,
        "cv_rmse": -search.best_score_,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "val_r2": val_r2
    }

    return rows, summary


def main():

    print("=" * 65)
    print("ETA HYPERPARAMETER SEARCH")
    print("=" * 65)

    # 1. Record original file hashes

    data_hash = hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest()

    original_log_hash = hashlib.sha256(
        LOG_PATH.read_bytes()
    ).hexdigest()

    train = pd.read_csv(TRAIN_PATH)

    X = train.drop(columns=["delivery_time_min"])
    y = train["delivery_time_min"]

    # 2. Common validation split

    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Training rows:", len(X))
    print("Fit rows:", len(X_fit))
    print("Validation rows:", len(X_val))
    print("Training data SHA256:", data_hash)

    assert set(X_fit.index).isdisjoint(X_val.index)

    # 3. Common fold-safe cross-validation

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # 4. Ridge GridSearchCV

    ridge_pipeline = make_eta_pipeline(
        Ridge(),
        linear_family=True
    )

    ridge_param_grid = {
        "model__alpha": [
            0.001,
            0.01,
            0.1,
            1,
            10,
            100,
            500,
            1000
        ]
    }

    grid_search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid=ridge_param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise",
        return_train_score=False
    )

    print("\n--- RIDGE GRID SEARCH ---")

    grid_search.fit(X_fit, y_fit)

    ridge_rows, ridge_summary = collect_results(
        grid_search,
        "Ridge",
        "RIDGE_GRID_V2",
        data_hash,
        X_val,
        y_val,
        len(X_fit)
    )

    assert len(ridge_rows) == 8

    # 5. Random Forest RandomizedSearchCV

    rf_pipeline = make_eta_pipeline(
        RandomForestRegressor(
            random_state=42,
            n_jobs=1,
            bootstrap=True
        ),
        linear_family=False
    )

    rf_param_distributions = {
        "model__n_estimators": [
            100, 150, 200, 250
        ],
        "model__max_depth": [
            None, 10, 20, 30
        ],
        "model__min_samples_split": [
            2, 5, 10
        ],
        "model__min_samples_leaf": [
            1, 2, 4
        ],
        "model__max_features": [
            "sqrt", 0.7, 1.0
        ]
    }

    random_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=rf_param_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise",
        return_train_score=False
    )

    print("\n--- RANDOM FOREST RANDOMIZED SEARCH ---")

    random_search.fit(X_fit, y_fit)

    rf_rows, rf_summary = collect_results(
        random_search,
        "RandomForest",
        "RF_RANDOM_V2",
        data_hash,
        X_val,
        y_val,
        len(X_fit)
    )

    assert len(rf_rows) == 20

    # 6. Compare best configurations

    summary = pd.DataFrame([
        ridge_summary,
        rf_summary
    ]).sort_values("val_rmse")

    print("\n--- HYPERPARAMETER SEARCH COMPARISON ---")

    print(
        summary.round(6).to_string(index=False)
    )

    # 7. Create corrected experiment records

    experiment_df = pd.DataFrame(
        ridge_rows + rf_rows
    )

    assert len(experiment_df) == 28

    assert experiment_df["run_id"].is_unique

    assert experiment_df[
        "val_rmse"
    ].notna().sum() == 2

    assert experiment_df[
        ["test_rmse", "test_mae", "test_r2"]
    ].isna().all().all()

    assert np.isfinite(
        experiment_df["cv_rmse_mean"]
    ).all()

    assert np.isfinite(
        experiment_df["cv_rmse_std"]
    ).all()

    assert experiment_df[
        "data_version"
    ].eq(data_hash).all()

    # Preserve the original experiment log

    original_log = pd.read_csv(LOG_PATH)

    assert (
        experiment_df.columns.tolist()
        == original_log.columns.tolist()
    )

    AUDIT_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    experiment_df.to_csv(
        AUDIT_LOG_PATH,
        index=False
    )

    # 8. Verify saved audit records

    saved_log = pd.read_csv(AUDIT_LOG_PATH)

    assert len(saved_log) == 28

    assert saved_log["run_id"].is_unique

    assert saved_log[
        ["test_rmse", "test_mae", "test_r2"]
    ].isna().all().all()

    assert hashlib.sha256(
        LOG_PATH.read_bytes()
    ).hexdigest() == original_log_hash

    assert hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest() == data_hash

    print("\n--- EXPERIMENT LOG VERIFICATION ---")

    print("Ridge configurations:", len(ridge_rows))
    print("RF configurations:", len(rf_rows))

    print("Ridge CV fits:", len(ridge_rows) * 5)
    print("RF CV fits:", len(rf_rows) * 5)

    print("Total CV fits:", len(saved_log) * 5)

    print("Best-estimator refits: 2")
    print("Corrected experiment records:", len(saved_log))
    print("Experiment columns:", len(saved_log.columns))

    print(
        "Validation results recorded:",
        saved_log["val_rmse"].notna().sum()
    )

    print("Test metrics blank: PASSED")
    print("Unique run IDs: PASSED")
    print("Dataset SHA256 verification: PASSED")
    print("Original experiment log unchanged: PASSED")

    print(
        "\nCorrected log:",
        AUDIT_LOG_PATH.relative_to(PROJECT_ROOT)
    )

    print("\nHeld-out test dataset used: NO")
    print("Saved ETA model overwritten: NO")

    print("\nHYPERPARAMETER SEARCH COMPLETED")


if __name__ == "__main__":
    main()
