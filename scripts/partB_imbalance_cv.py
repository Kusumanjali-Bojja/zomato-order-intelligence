"""Fold-safe cancellation model comparison using stratified CV."""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cancel_features import TARGET, FEATURES
from src.cancel_preprocessing import make_cancel_pipeline

REPORT_PATH = ROOT / "reports" / "partB_imbalance_cv.md"

METRICS_PATH = ROOT / "reports" / "partB_cancel_cv_metrics.json"

SEED = 42


def make_models(y_fold):

    negatives = int((y_fold == 0).sum())
    positives = int((y_fold == 1).sum())

    ratio = negatives / positives

    default = make_cancel_pipeline(
        LogisticRegression(max_iter=2000),
        linear=True,
    )

    balanced = make_cancel_pipeline(
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        ),
        linear=True,
    )

    smote_base = make_cancel_pipeline(
        LogisticRegression(max_iter=2000),
        linear=True,
    )

    smote_model = ImbPipeline([
        (
            "build_features",
            smote_base.named_steps["build_features"],
        ),
        (
            "preprocessor",
            smote_base.named_steps["preprocessor"],
        ),
        ("smote", SMOTE(random_state=SEED)),
        ("model", LogisticRegression(max_iter=2000)),
    ])

    forest = make_cancel_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=1,
        ),
        linear=False,
    )

    xgboost = make_cancel_pipeline(
        XGBClassifier(
            scale_pos_weight=ratio,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
        ),
        linear=False,
    )

    return {
        "Logistic Regression - Default": default,
        "Logistic Regression - Balanced": balanced,
        "Logistic Regression - SMOTE": smote_model,
        "Random Forest - Balanced": forest,
        "XGBoost - Weighted": xgboost,
    }


def main():

    train = pd.read_csv(ROOT / "data" / "train.csv")

    X = train.drop(columns=[TARGET])
    y = train[TARGET].astype(int)

    assert len(X) == 9568
    assert int(y.sum()) == 626
    assert len(FEATURES) == 9

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    folds = list(cv.split(X, y))

    fold_results = []

    validation_counts = np.zeros(
        len(X), dtype=int
    )

    print("=" * 65)
    print("FOLD-SAFE CANCELLATION MODEL COMPARISON")
    print("=" * 65)

    print("Training rows:", len(X))
    print("Approved features:", FEATURES)
    print("Test dataset accessed: NO")

    for fold, (fit_idx, val_idx) in enumerate(
        folds, start=1
    ):

        assert not set(fit_idx).intersection(val_idx)

        validation_counts[val_idx] += 1

        X_fit = X.iloc[fit_idx]
        y_fit = y.iloc[fit_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        ratio = (
            int((y_fit == 0).sum())
            / int((y_fit == 1).sum())
        )

        print("\n" + "=" * 65)
        print("FOLD", fold)
        print("Fit rows:", len(fit_idx))
        print("Validation rows:", len(val_idx))
        print("Validation positives:", int(y_val.sum()))
        print("Fold class weight:", round(ratio, 6))

        models = make_models(y_fit)

        for name, model in models.items():

            model.fit(X_fit, y_fit)

            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            predictions = model.predict(X_val)

            assert len(probabilities) == len(val_idx)
            assert np.isfinite(probabilities).all()

            assert (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all()

            row = {
                "Fold": fold,
                "Model": name,
                "Precision": precision_score(
                    y_val, predictions,
                    zero_division=0,
                ),
                "Recall": recall_score(
                    y_val, predictions,
                    zero_division=0,
                ),
                "F1": f1_score(
                    y_val, predictions,
                    zero_division=0,
                ),
                "PR-AUC": average_precision_score(
                    y_val, probabilities,
                ),
                "ROC-AUC": roc_auc_score(
                    y_val, probabilities,
                ),
            }

            fold_results.append(row)

            print(
                name,
                "| PR-AUC:",
                round(row["PR-AUC"], 6),
                "| Recall:",
                round(row["Recall"], 6),
            )

    assert (validation_counts == 1).all()
    assert len(fold_results) == 25

    results = pd.DataFrame(fold_results)

    summary = results.groupby("Model").agg(
        **{
            "Mean Precision": ("Precision", "mean"),
            "Mean Recall": ("Recall", "mean"),
            "Mean F1": ("F1", "mean"),
            "Mean PR-AUC": ("PR-AUC", "mean"),
            "Mean ROC-AUC": ("ROC-AUC", "mean"),
            "PR-AUC SD": ("PR-AUC", "std"),
        }
    ).reset_index()

    summary = summary.sort_values(
        "Mean PR-AUC",
        ascending=False,
    ).reset_index(drop=True)

    best = summary.iloc[0]
    second = summary.iloc[1]

    difference = float(
        best["Mean PR-AUC"]
        - second["Mean PR-AUC"]
    )

    reference_sd = float(max(
        best["PR-AUC SD"],
        second["PR-AUC SD"],
    ))

    near_tie = difference < reference_sd

    print("\n" + "=" * 80)
    print("CORRECTED FIVE-FOLD CV RESULTS")
    print("=" * 80)

    print(summary.round(6).to_string(index=False))

    print("\nSelected model:", best["Model"])
    print("Mean CV PR-AUC:", best["Mean PR-AUC"])
    print("Runner-up:", second["Model"])
    print("PR-AUC difference:", difference)
    print("Reference SD:", reference_sd)
    print("Near tie:", near_tie)

    report = [
        "# Part B - Cancellation Risk Imbalance CV",
        "",
        "## Dataset and validation methodology",
        "",
        "- Source: data/train.csv",
        "- Training rows: 9568",
        "- Positive cases: 626",
        "- Negative cases: 8942",
        "- Approved features: 9",
        "- Stratified five-fold CV, shuffle=True, seed=42.",
        "- Identical folds for all five approaches.",
        "- Imputation and encoding fitted inside each fold.",
        "- Numeric scaling applied to linear models only.",
        "- Linear models use drop-first one-hot encoding.",
        "- Tree models use full one-hot encoding.",
        "- SMOTE applied only during training-fold fitting.",
        "- XGBoost weight calculated from each fitting fold.",
        "- Test dataset not accessed.",
        "- SMOTE on encoded features is retained for the required comparison; interpolated categorical indicators may be fractional.",
        "- PR-AUC refers to average precision.",
        "",
        "## Model comparison",
        "",
        summary.to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "## Individual fold results",
        "",
        results.to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "## Model selection",
        "",
        f"- Selected model: {best['Model']}",
        f"- Mean CV PR-AUC: {best['Mean PR-AUC']:.6f}",
        f"- Standard deviation: {best['PR-AUC SD']:.6f}",
        f"- Runner-up: {second['Model']}",
        f"- PR-AUC difference: {difference:.6f}",
        f"- Reference standard deviation: {reference_sd:.6f}",
        f"- Descriptive near tie: {near_tie}",
        "- Near-tie rule is descriptive, not a significance test.",
        "- Selection criterion: highest mean CV PR-AUC.",
        "- Business-cost threshold tuning follows model selection.",
        "",
        "## Verification",
        "",
        "- All 25 model-fold evaluations completed.",
        "- Each training order appeared in validation exactly once.",
        "- No overlap between fitting and validation indices.",
        "- All predicted probabilities finite and within [0, 1].",
        "",
    ]

    REPORT_PATH.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    payload = {
        "selection_criterion": "mean_cv_average_precision",
        "selected_model": str(best["Model"]),
        "selected_mean_pr_auc": float(
            best["Mean PR-AUC"]
        ),
        "near_tie": bool(near_tie),
        "cv_splits": 5,
        "random_state": SEED,
        "test_accessed": False,
        "summary": summary.to_dict(orient="records"),
        "fold_results": fold_results,
    }

    METRICS_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("\nReport saved:", REPORT_PATH)
    print("Metrics saved:", METRICS_PATH)
    print("Model-fold evaluations:", len(fold_results))
    print("Validation coverage: PASSED")
    print("ALL IMBALANCE CV CHECKS: PASSED")
    print("Test dataset accessed: NO")
    print("Final model overwritten: NO")
    print("Final threshold overwritten: NO")


if __name__ == "__main__":
    main()
