
"""Part E5 - Data drift detection.

Run from the repository root:

    python mlops/drift.py

Compares training data with original and shifted test data.
No source datasets or saved models are modified.
"""

from pathlib import Path
import hashlib
import sys

import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parents[1]

# Make project modules available when loading saved models.
sys.path.insert(0, str(ROOT))

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

SEED = 42
N_BINS = 10
EPSILON = 1e-4

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing",
]


# --------------------------------------------------
# 1. DATASET INTEGRITY
# --------------------------------------------------

def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# --------------------------------------------------
# 2. PSI CALCULATION
# --------------------------------------------------

def calculate_psi(expected_counts, actual_counts):

    expected = np.asarray(
        expected_counts,
        dtype=float,
    )

    actual = np.asarray(
        actual_counts,
        dtype=float,
    )

    if expected.shape != actual.shape:
        raise ValueError("PSI count shapes differ")

    if expected.sum() <= 0 or actual.sum() <= 0:
        raise ValueError("PSI requires non-empty samples")

    # Convert counts to population shares.
    expected = expected / expected.sum()
    actual = actual / actual.sum()

    # Add epsilon to empty bins only.
    expected = np.where(
        expected == 0,
        EPSILON,
        expected,
    )

    actual = np.where(
        actual == 0,
        EPSILON,
        actual,
    )

    psi = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(psi)


# --------------------------------------------------
# 3. REFERENCE QUANTILE BINS
# --------------------------------------------------

def reference_bin_edges(reference):

    reference = np.asarray(
        reference,
        dtype=float,
    )

    if len(reference) == 0:
        raise ValueError("Empty reference sample")

    quantiles = np.linspace(
        0,
        1,
        N_BINS + 1,
    )

    edges = np.unique(
        np.quantile(reference, quantiles)
    )

    # A constant reference has one effective bin.
    if len(edges) < 2:

        return np.array([
            -np.inf,
            np.inf,
        ])

    # Include observations outside the training range.
    edges[0] = -np.inf
    edges[-1] = np.inf

    return edges


# --------------------------------------------------
# 4. NUMERIC DRIFT
# --------------------------------------------------

def numeric_drift(reference, current):

    # Missing values are ignored independently.
    reference = (
        reference.dropna()
        .to_numpy(dtype=float)
    )

    current = (
        current.dropna()
        .to_numpy(dtype=float)
    )

    if not len(reference) or not len(current):
        raise ValueError("Empty numeric sample")

    if not (
        np.isfinite(reference).all()
        and np.isfinite(current).all()
    ):
        raise ValueError("Non-finite numeric input")

    # Two-sample Kolmogorov-Smirnov test.
    ks = ks_2samp(
        reference,
        current,
        alternative="two-sided",
        method="auto",
    )

    # Both samples use training-derived bin edges.
    edges = reference_bin_edges(reference)

    expected_counts, _ = np.histogram(
        reference,
        bins=edges,
    )

    actual_counts, _ = np.histogram(
        current,
        bins=edges,
    )

    # Ensure no observations were lost.
    assert expected_counts.sum() == len(reference)
    assert actual_counts.sum() == len(current)

    psi = calculate_psi(
        expected_counts,
        actual_counts,
    )

    return {
        "reference_n": len(reference),
        "current_n": len(current),
        "bins": len(edges) - 1,
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "psi": psi,
    }


# --------------------------------------------------
# 5. CATEGORICAL WEATHER DRIFT
# --------------------------------------------------

def weather_counts(series):

    values = (
        series.astype("string")
        .fillna("missing")
    )

    unknown = (
        set(values.unique())
        - set(WEATHER_CATEGORIES)
    )

    if unknown:
        raise ValueError(
            f"Unexpected weather categories: {unknown}"
        )

    counts = (
        values.value_counts()
        .reindex(
            WEATHER_CATEGORIES,
            fill_value=0,
        )
    )

    assert counts.sum() == len(series)

    return counts


def weather_drift(reference, current):

    expected_counts = weather_counts(reference)
    actual_counts = weather_counts(current)

    psi = calculate_psi(
        expected_counts.to_numpy(),
        actual_counts.to_numpy(),
    )

    return {
        "reference_n": len(reference),
        "current_n": len(current),
        "bins": len(WEATHER_CATEGORIES),
        "ks_statistic": np.nan,
        "ks_pvalue": np.nan,
        "psi": psi,
    }


# --------------------------------------------------
# 6. DRIFT CLASSIFICATION
# --------------------------------------------------

def classify_drift(psi):

    if psi < 0.1:
        return "No drift"

    if psi <= 0.2:
        return "Monitor"

    return "Significant drift"


# --------------------------------------------------
# 7. SAVED MODEL FEATURE AUDIT
# --------------------------------------------------

def get_model_features(model_name):

    pipeline = joblib.load(
        ROOT / "models" / f"{model_name}.joblib"
    )

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    selected = set()

    for name, transformer, columns in (
        preprocessor.transformers_
    ):

        if name == "remainder":
            continue

        if (
            isinstance(transformer, str)
            and transformer == "drop"
        ):
            continue

        selected.update(columns)

    return selected


def feature_usage(feature, eta_features, cancel_features):

    eta_used = feature in eta_features
    cancel_used = feature in cancel_features

    if eta_used and cancel_used:
        return "Both models"

    if eta_used:
        return "ETA only"

    if cancel_used:
        return "Cancel only"

    return "Not a model feature"


# --------------------------------------------------
# 8. CREATE SHIFTED TEST COPY
# --------------------------------------------------

def create_shifted_test(test):

    shifted = test.copy(deep=True)

    # Shift distance while preserving missing values.
    shifted["distance_km"] = (
        shifted["distance_km"] + 4.0
    )

    current_heavy_rain = int(
        shifted["weather"].eq("heavy_rain").sum()
    )

    target_heavy_rain = round(
        len(shifted) * 0.25
    )

    rows_to_relabel = (
        target_heavy_rain - current_heavy_rain
    )

    # All other weather values, including missing,
    # are eligible for relabelling.
    eligible_mask = (
        shifted["weather"]
        .fillna("missing")
        .ne("heavy_rain")
    )

    eligible_indices = shifted.index[
        eligible_mask
    ].to_numpy()

    if not (
        0 <= rows_to_relabel
        <= len(eligible_indices)
    ):
        raise ValueError("Invalid weather shift target")

    rng = np.random.default_rng(SEED)

    selected_indices = rng.choice(
        eligible_indices,
        size=rows_to_relabel,
        replace=False,
    )

    shifted.loc[
        selected_indices,
        "weather",
    ] = "heavy_rain"

    final_heavy_rain = int(
        shifted["weather"].eq("heavy_rain").sum()
    )

    assert final_heavy_rain == target_heavy_rain

    print("\nSHIFTED TEST CONSTRUCTION")
    print("Distance shift: +4 km")
    print("Random seed:", SEED)
    print("Eligible weather rows:", len(eligible_indices))
    print("Original heavy rain:", current_heavy_rain)
    print("Rows relabelled:", rows_to_relabel)
    print("Shifted heavy rain:", final_heavy_rain)
    print(
        "Shifted heavy rain share:",
        f"{final_heavy_rain / len(shifted):.2%}",
    )

    return shifted


# --------------------------------------------------
# 9. BUILD DRIFT REPORT
# --------------------------------------------------

def compare_datasets(
    reference,
    current,
    eta_features,
    cancel_features,
):

    rows = []

    for feature in NUMERIC_FEATURES:

        result = numeric_drift(
            reference[feature],
            current[feature],
        )

        rows.append({
            "feature": feature,
            "model_usage": feature_usage(
                feature,
                eta_features,
                cancel_features,
            ),
            **result,
            "status": classify_drift(
                result["psi"]
            ),
        })

    result = weather_drift(
        reference["weather"],
        current["weather"],
    )

    rows.append({
        "feature": "weather",
        "model_usage": feature_usage(
            "weather",
            eta_features,
            cancel_features,
        ),
        **result,
        "status": classify_drift(
            result["psi"]
        ),
    })

    return pd.DataFrame(rows)


def print_drift_table(title, table):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    print(
        table.to_string(
            index=False,
            na_rep="N/A",
            formatters={
                "ks_statistic": lambda x: f"{x:.6f}",
                "ks_pvalue": lambda x: f"{x:.6e}",
                "psi": lambda x: f"{x:.6f}",
            },
        )
    )


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 80)
    print("PART E5 - DATA DRIFT DETECTION")
    print("=" * 80)

    train_hash_before = file_hash(TRAIN_PATH)
    test_hash_before = file_hash(TEST_PATH)

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    original_test = test.copy(deep=True)

    print("\nREFERENCE DATA")
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)

    eta_features = get_model_features(
        "eta_pipeline"
    )

    cancel_features = get_model_features(
        "cancel_pipeline"
    )

    shifted = create_shifted_test(test)

    # Verify that only the intended columns changed.
    unchanged_columns = [
        column
        for column in test.columns
        if column not in [
            "distance_km",
            "weather",
        ]
    ]

    pd.testing.assert_frame_equal(
        shifted[unchanged_columns],
        test[unchanged_columns],
    )

    np.testing.assert_allclose(
        shifted["distance_km"].to_numpy(),
        test["distance_km"].to_numpy() + 4.0,
        equal_nan=True,
    )

    pd.testing.assert_frame_equal(
        test,
        original_test,
    )

    print("\nWEATHER DISTRIBUTION")

    weather_table = pd.DataFrame({
        "train_count": weather_counts(
            train["weather"]
        ),
        "test_count": weather_counts(
            test["weather"]
        ),
        "shifted_count": weather_counts(
            shifted["weather"]
        ),
    })

    print(weather_table.to_string())

    original_results = compare_datasets(
        train,
        test,
        eta_features,
        cancel_features,
    )

    shifted_results = compare_datasets(
        train,
        shifted,
        eta_features,
        cancel_features,
    )

    print_drift_table(
        "EXPERIMENT A - TRAIN VS ORIGINAL TEST",
        original_results,
    )

    print_drift_table(
        "EXPERIMENT B - TRAIN VS SHIFTED TEST",
        shifted_results,
    )

    # --------------------------------------------------
    # Acceptance checks
    # --------------------------------------------------

    print("\nACCEPTANCE CHECKS")

    assert len(original_results) == 7
    assert len(shifted_results) == 7

    print("All seven monitored features: PASS")

    expected_bins = {
        "items": 6,
        "order_value_inr": 10,
        "distance_km": 10,
        "prep_time_min": 10,
        "rider_load": 5,
        "promo_used": 1,
        "weather": 4,
    }

    for table in [
        original_results,
        shifted_results,
    ]:

        indexed = table.set_index("feature")

        for feature, count in expected_bins.items():

            assert indexed.loc[
                feature,
                "bins",
            ] == count

        assert np.isclose(
            indexed.loc["promo_used", "psi"],
            0.0,
        )

        assert np.isfinite(
            table["psi"]
        ).all()

        assert (table["psi"] >= 0).all()

    print("Reference quantile bin counts: PASS")
    print("Single-bin promo_used PSI: PASS")
    print("Finite non-negative PSI values: PASS")

    assert not (
        original_results["psi"] > 0.2
    ).any()

    print(
        "Original test has no significant drift: PASS"
    )

    shifted_distance_psi = float(
        shifted_results.loc[
            shifted_results["feature"] == "distance_km",
            "psi",
        ].iloc[0]
    )

    assert shifted_distance_psi > 0.2

    print(
        "Shifted distance has significant drift: PASS"
    )

    assert int(
        shifted["weather"].eq("heavy_rain").sum()
    ) == 598

    print("Exact 25% heavy rain target: PASS")

    # Unchanged numeric features must produce
    # identical drift measurements.
    unchanged_numeric = [
        feature
        for feature in NUMERIC_FEATURES
        if feature != "distance_km"
    ]

    for feature in unchanged_numeric:

        before = original_results.loc[
            original_results["feature"] == feature,
            "psi",
        ].iloc[0]

        after = shifted_results.loc[
            shifted_results["feature"] == feature,
            "psi",
        ].iloc[0]

        assert np.isclose(before, after)

    print("Unchanged numeric feature PSI: PASS")

    assert file_hash(TRAIN_PATH) == train_hash_before
    assert file_hash(TEST_PATH) == test_hash_before

    print("Original dataset hashes unchanged: PASS")

    print("\nRETRAINING RULE")

    print(
        "If any model input has PSI above 0.20, "
        "investigate the data shift and evaluate model "
        "performance on recent labelled data, initiating "
        "retraining if the shift persists or performance "
        "falls below approved thresholds."
    )

    print(
        "For PSI between 0.10 and 0.20, increase monitoring "
        "frequency, and deploy any retrained model only "
        "after it passes the release gates and responsible "
        "AI checks."
    )

    print("\n" + "=" * 80)
    print("ALL E5 DRIFT ACCEPTANCE CHECKS PASSED")
    print("=" * 80)


if __name__ == "__main__":
    main()
