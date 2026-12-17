
"""Fold-safe Ridge, Lasso and ElasticNet ETA experiments."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import (
    train_test_split,
    KFold,
    GridSearchCV
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.eta_preprocessing import make_eta_pipeline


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

    print("=" * 65)
    print("ETA REGULARIZED REGRESSION")
    print("=" * 65)

    print("Training rows:", len(X))
    print("Fit rows:", len(X_fit))
    print("Validation rows:", len(X_val))

    # 3. Preserve original alpha search

    alpha_grid = np.logspace(-3, 3, 10)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {
        "Ridge": Ridge(),

        "Lasso": Lasso(
            max_iter=10000
        ),

        "ElasticNet": ElasticNet(
            max_iter=10000,
            l1_ratio=0.5
        )
    }

    results = []
    best_pipelines = {}

    # 4. Tune each model inside fit subset

    for name, model in models.items():

        print(f"\n--- {name.upper()} CROSS-VALIDATION ---")

        pipeline = make_eta_pipeline(
            model,
            linear_family=True
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid={
                "model__alpha": alpha_grid
            },
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            refit=True,
            error_score="raise"
        )

        search.fit(X_fit, y_fit)

        cv_results = search.cv_results_

        for i, params in enumerate(cv_results["params"]):

            alpha = params["model__alpha"]
            mean_rmse = -cv_results["mean_test_score"][i]
            std_rmse = cv_results["std_test_score"][i]

            print(
                f"alpha={alpha:.6f} | "
                f"CV RMSE={mean_rmse:.6f} | "
                f"STD={std_rmse:.6f}"
            )

        best_alpha = search.best_params_["model__alpha"]
        best_cv_rmse = -search.best_score_

        best_cv_std = cv_results[
            "std_test_score"
        ][search.best_index_]

        best_pipeline = search.best_estimator_

        best_pipelines[name] = best_pipeline

        # Verify fit-only frequency learning

        frequency_total = sum(
            best_pipeline.named_steps[
                "features"
            ].freq_counts_.values()
        )

        assert frequency_total == len(X_fit)

        # 5. Independent validation evaluation

        predictions = best_pipeline.predict(X_val)

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        mae = mean_absolute_error(
            y_val, predictions
        )

        r2 = r2_score(
            y_val, predictions
        )

        results.append({
            "model": name,
            "best_alpha": best_alpha,
            "cv_rmse": best_cv_rmse,
            "cv_std": best_cv_std,
            "val_rmse": rmse,
            "val_mae": mae,
            "val_r2": r2
        })

        print(f"\n--- {name.upper()} BEST RESULTS ---")

        print("Best alpha:", best_alpha)
        print("Best CV RMSE:", round(best_cv_rmse, 6))
        print("CV STD:", round(best_cv_std, 6))
        print("Validation RMSE:", round(rmse, 6))
        print("Validation MAE:", round(mae, 6))
        print("Validation R2:", round(r2, 6))
        print("Fit frequency total:", frequency_total)

    # 6. Compare regularized models

    comparison = pd.DataFrame(
        results
    ).sort_values("val_rmse")

    print("\n--- REGULARIZED MODEL COMPARISON ---")

    print(
        comparison.round(6).to_string(index=False)
    )

    print(
        "\nBest regularized validation model:",
        comparison.iloc[0]["model"]
    )

    # 7. Lasso feature selection

    lasso_pipeline = best_pipelines["Lasso"]

    feature_names = (
        lasso_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients = (
        lasso_pipeline.named_steps["model"].coef_
    )

    assert len(feature_names) == len(coefficients)

    coefficient_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients
    })

    coefficient_table["absolute_coefficient"] = (
        coefficient_table["coefficient"].abs()
    )

    zero_features = coefficient_table[
        coefficient_table["absolute_coefficient"] <= 1e-8
    ]

    nonzero_features = coefficient_table[
        coefficient_table["absolute_coefficient"] > 1e-8
    ].sort_values(
        "absolute_coefficient",
        ascending=False
    )

    print("\n--- LASSO FEATURE SELECTION ---")

    print("Total features:", len(coefficients))
    print("Zero coefficients:", len(zero_features))
    print("Non-zero coefficients:", len(nonzero_features))

    print(
        "Feature elimination (%):",
        round(
            100 * len(zero_features) / len(coefficients),
            4
        )
    )

    print("\n--- NON-ZERO LASSO FEATURES ---")

    print(
        nonzero_features[
            ["feature", "coefficient"]
        ].round(6).to_string(index=False)
    )

    print("\n--- ZERO LASSO FEATURES ---")

    print(
        zero_features["feature"].to_string(index=False)
    )

    print("\nHeld-out test dataset used: NO")
    print("Saved model overwritten: NO")
    print("Experiment log overwritten: NO")

    print("\nREGULARIZATION EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
