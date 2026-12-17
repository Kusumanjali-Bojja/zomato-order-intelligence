
"""ETA Linear Regression and KNN experiments.

All preprocessing is fitted within each training fold.
The held-out test dataset is not used for model selection.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_val_score,
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from src.eta_preprocessing import make_eta_pipeline


def main():

    # 1. Load training data only

    train = pd.read_csv(
        PROJECT_ROOT / "data" / "train.csv"
    )

    X = train.drop(columns=["delivery_time_min"])
    y = train["delivery_time_min"]

    # 2. Create consistent validation split

    X_fit, X_val, y_fit, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("=" * 65)
    print("ETA LINEAR REGRESSION AND KNN")
    print("=" * 65)

    print("Training rows:", len(X))
    print("Fit rows:", len(X_fit))
    print("Validation rows:", len(X_val))

    # 3. Mean baseline on the same validation split

    baseline_predictions = np.full(
        len(y_val),
        y_fit.mean()
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            baseline_predictions
        )
    )

    print("\n--- VALIDATION BASELINE ---")
    print("Mean baseline RMSE:",
          round(baseline_rmse, 6))

    # 4. Linear Regression

    linear_pipeline = make_eta_pipeline(
        LinearRegression(),
        linear_family=True
    )

    linear_pipeline.fit(X_fit, y_fit)

    linear_predictions = linear_pipeline.predict(X_val)

    linear_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            linear_predictions
        )
    )

    linear_mae = mean_absolute_error(
        y_val,
        linear_predictions
    )

    linear_r2 = r2_score(
        y_val,
        linear_predictions
    )

    print("\n--- LINEAR REGRESSION ---")

    print("Validation RMSE:", round(linear_rmse, 6))
    print("Validation MAE:", round(linear_mae, 6))
    print("Validation R2:", round(linear_r2, 6))

    print(
        "RMSE improvement (%):",
        round(
            100 * (1 - linear_rmse / baseline_rmse),
            4
        )
    )

    # 5. Verify actual linear design matrix

    engineered = (
        linear_pipeline.named_steps["features"]
        .transform(X_fit)
    )

    encoded = (
        linear_pipeline.named_steps["preprocessor"]
        .transform(engineered)
    )

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    matrix = np.column_stack([
        np.ones(len(encoded)),
        encoded
    ])

    rank = np.linalg.matrix_rank(matrix)

    print("\n--- LINEAR MATRIX RANK ---")
    print("Columns including intercept:", matrix.shape[1])
    print("Matrix rank:", rank)

    assert rank == matrix.shape[1]

    print("Full rank: PASSED")

    # 6. KNN hyperparameter comparison
    # Tune only within the fit subset.

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    knn_results = []

    print("\n--- KNN CROSS-VALIDATION ---")

    for k in range(3, 32, 2):

        knn_pipeline = make_eta_pipeline(
            KNeighborsRegressor(n_neighbors=k),
            linear_family=True
        )

        scores = -cross_val_score(
            knn_pipeline,
            X_fit,
            y_fit,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            error_score="raise"
        )

        knn_results.append({
            "k": k,
            "cv_rmse_mean": scores.mean(),
            "cv_rmse_std": scores.std()
        })

        print(
            f"k={k:2d} | "
            f"CV RMSE={scores.mean():.6f} | "
            f"STD={scores.std():.6f}",
            flush=True
        )

    results = pd.DataFrame(knn_results)

    best_row = results.loc[
        results["cv_rmse_mean"].idxmin()
    ]

    best_k = int(best_row["k"])

    print("\n--- BEST KNN CONFIGURATION ---")

    print("Best k:", best_k)
    print("Best CV RMSE:",
          round(best_row["cv_rmse_mean"], 6))
    print("CV standard deviation:",
          round(best_row["cv_rmse_std"], 6))

    # 7. Evaluate tuned KNN on the same validation set

    best_knn = make_eta_pipeline(
        KNeighborsRegressor(n_neighbors=best_k),
        linear_family=True
    )

    best_knn.fit(X_fit, y_fit)

    knn_predictions = best_knn.predict(X_val)

    knn_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            knn_predictions
        )
    )

    knn_mae = mean_absolute_error(
        y_val,
        knn_predictions
    )

    knn_r2 = r2_score(
        y_val,
        knn_predictions
    )

    print("\n--- KNN VALIDATION RESULTS ---")
    print("Validation RMSE:", round(knn_rmse, 6))
    print("Validation MAE:", round(knn_mae, 6))
    print("Validation R2:", round(knn_r2, 6))

    # 8. Compare models on identical validation data

    comparison = pd.DataFrame([
        {
            "model": "LinearRegression",
            "rmse": linear_rmse,
            "mae": linear_mae,
            "r2": linear_r2
        },
        {
            "model": f"KNN(k={best_k})",
            "rmse": knn_rmse,
            "mae": knn_mae,
            "r2": knn_r2
        }
    ]).sort_values("rmse")

    print("\n--- VALIDATION MODEL COMPARISON ---")
    print(comparison.round(6).to_string(index=False))

    print("\nBest validation model:",
          comparison.iloc[0]["model"])

    print("\nHeld-out test dataset used: NO")
    print("Saved model overwritten: NO")
    print("Experiment log overwritten: NO")

    print("\nLINEAR AND KNN EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
