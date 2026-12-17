
"""Fold-safe ETA tree models and feature importance analysis."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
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
    print("ETA TREE-BASED REGRESSION")
    print("=" * 65)

    print("Training rows:", len(X))
    print("Fit rows:", len(X_fit))
    print("Validation rows:", len(X_val))

    # 3. Define tree-based models

    models = {
        "DecisionTree": DecisionTreeRegressor(
            random_state=42
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            bootstrap=True,
            oob_score=True
        )
    }

    results = []
    fitted_pipelines = {}

    # 4. Train and evaluate models

    for name, model in models.items():

        print(f"\n--- {name.upper()} TRAINING ---")

        pipeline = make_eta_pipeline(
            model,
            linear_family=False
        )

        pipeline.fit(X_fit, y_fit)

        fitted_pipelines[name] = pipeline

        frequency_total = sum(
            pipeline.named_steps[
                "features"
            ].freq_counts_.values()
        )

        assert frequency_total == len(X_fit)

        fit_predictions = pipeline.predict(X_fit)
        val_predictions = pipeline.predict(X_val)

        train_rmse = np.sqrt(
            mean_squared_error(
                y_fit, fit_predictions
            )
        )

        val_rmse = np.sqrt(
            mean_squared_error(
                y_val, val_predictions
            )
        )

        val_mae = mean_absolute_error(
            y_val, val_predictions
        )

        val_r2 = r2_score(
            y_val, val_predictions
        )

        results.append({
            "model": name,
            "train_rmse": train_rmse,
            "val_rmse": val_rmse,
            "val_mae": val_mae,
            "val_r2": val_r2,
            "generalization_gap": val_rmse - train_rmse
        })

        print("Fit frequency total:", frequency_total)
        print("Training RMSE:", round(train_rmse, 6))
        print("Validation RMSE:", round(val_rmse, 6))
        print("Validation MAE:", round(val_mae, 6))
        print("Validation R2:", round(val_r2, 6))

        print(
            "Generalization gap:",
            round(val_rmse - train_rmse, 6)
        )

        fitted_model = pipeline.named_steps["model"]

        if name == "DecisionTree":

            print("Tree depth:", fitted_model.get_depth())
            print("Leaf count:", fitted_model.get_n_leaves())

        if name == "RandomForest":

            print("Number of trees:", len(fitted_model.estimators_))
            print("Bootstrap:", fitted_model.bootstrap)
            print("OOB R2:", round(fitted_model.oob_score_, 6))

    # 5. Compare tree-based models

    comparison = pd.DataFrame(
        results
    ).sort_values("val_rmse")

    print("\n--- TREE MODEL COMPARISON ---")

    print(
        comparison.round(6).to_string(index=False)
    )

    # 6. Random Forest impurity importance

    rf_pipeline = fitted_pipelines["RandomForest"]

    rf_model = rf_pipeline.named_steps["model"]

    preprocessor = rf_pipeline.named_steps[
        "preprocessor"
    ]

    feature_names = preprocessor.get_feature_names_out()

    impurity_values = rf_model.feature_importances_

    assert len(feature_names) == len(impurity_values)

    assert np.isclose(
        impurity_values.sum(), 1.0
    )

    impurity_df = pd.DataFrame({
        "feature": feature_names,
        "impurity_importance": impurity_values
    }).sort_values(
        "impurity_importance",
        ascending=False
    )

    print("\n--- TOP 5 IMPURITY IMPORTANCE ---")

    print(
        impurity_df.head(5)
        .round(6)
        .to_string(index=False)
    )

    # 7. Transform validation data using fitted steps

    engineered_val = (
        rf_pipeline.named_steps["features"]
        .transform(X_val)
    )

    encoded_val = preprocessor.transform(
        engineered_val
    )

    if hasattr(encoded_val, "toarray"):
        encoded_val = encoded_val.toarray()

    assert encoded_val.shape[1] == len(feature_names)

    np.testing.assert_allclose(
        rf_model.predict(encoded_val),
        rf_pipeline.predict(X_val),
        rtol=1e-10,
        atol=1e-10
    )

    print("\nTransformed prediction equivalence: PASSED")

    # 8. Permutation importance on identical features

    print("\n--- COMPUTING PERMUTATION IMPORTANCE ---")

    permutation_result = permutation_importance(
        rf_model,
        encoded_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=1
    )

    permutation_df = pd.DataFrame({
        "feature": feature_names,
        "permutation_mean": (
            permutation_result.importances_mean
        ),
        "permutation_std": (
            permutation_result.importances_std
        )
    }).sort_values(
        "permutation_mean",
        ascending=False
    )

    print("\n--- TOP 5 PERMUTATION IMPORTANCE ---")

    print(
        permutation_df.head(5)
        .round(6)
        .to_string(index=False)
    )

    # 9. Compare both importance rankings

    importance_comparison = impurity_df.merge(
        permutation_df,
        on="feature",
        validate="one_to_one"
    )

    importance_comparison["impurity_rank"] = (
        importance_comparison["impurity_importance"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    importance_comparison["permutation_rank"] = (
        importance_comparison["permutation_mean"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    print("\n--- FEATURE IMPORTANCE COMPARISON ---")

    print(
        importance_comparison.sort_values(
            "permutation_rank"
        ).head(10).round(6).to_string(index=False)
    )

    overlap = set(
        impurity_df.head(5)["feature"]
    ) & set(
        permutation_df.head(5)["feature"]
    )

    print("\nTop-5 feature overlap:", len(overlap))

    print("Common features:", sorted(overlap))

    print("Total transformed features:", len(feature_names))

    print("\nHeld-out test dataset used: NO")
    print("Saved model overwritten: NO")
    print("Experiment log overwritten: NO")

    print("\nTREE MODEL EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
