
"""Reconcile historical and corrected ETA experiment records."""

from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = ROOT / "experiments"

CANONICAL = EXPERIMENTS / "experiment_log.csv"

HISTORICAL = (
    EXPERIMENTS / "eta_experiment_log_historical.csv"
)

HPO = EXPERIMENTS / "eta_hpo_corrected.csv"

FINAL = EXPERIMENTS / "eta_final_corrected.csv"

TRAIN = ROOT / "data" / "train.csv"

METRICS = (
    ROOT / "reports" / "partB_eta_final_metrics.json"
)

EXPECTED_HISTORICAL_HASH = (
    "ca55d5ddbb094902856dc81a2502eed11c"
    "85536fb13b2684e9047f063626c1fb"
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    print("=" * 65)
    print("ETA EXPERIMENT LOG RECONCILIATION")
    print("=" * 65)

    # 1. Preserve original historical records

    if not HISTORICAL.exists():

        assert sha256(CANONICAL) == (
            EXPECTED_HISTORICAL_HASH
        ), "Unexpected original experiment log hash"

        HISTORICAL.write_bytes(
            CANONICAL.read_bytes()
        )

    assert sha256(HISTORICAL) == (
        EXPECTED_HISTORICAL_HASH
    )

    print("Historical backup integrity: PASSED")

    # 2. Load all experiment records

    historical = pd.read_csv(HISTORICAL)
    hpo = pd.read_csv(HPO)
    final = pd.read_csv(FINAL)

    assert len(historical) == 29
    assert len(hpo) == 28
    assert len(final) == 1

    assert historical.columns.tolist() == (
        hpo.columns.tolist()
    )

    assert historical.columns.tolist() == (
        final.columns.tolist()
    )

    print("\nHistorical records:", len(historical))
    print("Corrected HPO records:", len(hpo))
    print("Corrected final records:", len(final))

    # 3. Identify evaluation protocols

    historical["notes"] = (
        "HISTORICAL PROTOCOL; "
        + historical["notes"].fillna("")
    )

    hpo["notes"] = (
        "CORRECTED PROTOCOL; "
        + hpo["notes"].fillna("")
    )

    final["notes"] = (
        "CORRECTED FINAL MODEL; "
        + final["notes"].fillna("")
    )

    # 4. Consolidate records

    combined = pd.concat(
        [historical, hpo, final],
        ignore_index=True
    )

    assert combined.shape == (58, 11)

    assert combined["run_id"].is_unique

    assert combined["run_id"].notna().all()

    # 5. Verify dataset versions

    data_hash = sha256(TRAIN)

    assert combined["data_version"].eq(
        data_hash
    ).all()

    print("\nDataset version verification: PASSED")

    # 6. Verify experiment types

    historical_hpo = historical[
        historical["run_id"] != "FINAL_ETA_01"
    ]

    all_hpo = pd.concat(
        [historical_hpo, hpo],
        ignore_index=True
    )

    assert len(all_hpo) == 56

    test_columns = [
        "test_rmse",
        "test_mae",
        "test_r2"
    ]

    assert all_hpo[
        test_columns
    ].isna().all().all()

    print("HPO test metrics blank: PASSED")

    # 7. Verify final model metrics

    metrics = json.loads(
        METRICS.read_text(encoding="utf-8")
    )

    current = combined.loc[
        combined["run_id"] == "FINAL_ETA_V2"
    ].iloc[0]

    assert current["model"] == "Lasso"

    np.testing.assert_allclose(
        current["val_rmse"],
        metrics["validation"]["rmse"]
    )

    for metric in ["rmse", "mae", "r2"]:

        np.testing.assert_allclose(
            current[f"test_{metric}"],
            metrics["test"][metric]
        )

    print("Final model metrics: PASSED")

    # 8. Save canonical experiment log

    temporary = CANONICAL.with_suffix(".tmp")

    combined.to_csv(
        temporary,
        index=False
    )

    verified = pd.read_csv(temporary)

    assert verified.shape == (58, 11)

    assert verified["run_id"].is_unique

    temporary.replace(CANONICAL)

    # 9. Final verification

    assert sha256(HISTORICAL) == (
        EXPECTED_HISTORICAL_HASH
    )

    print("\n--- EXPERIMENT SUMMARY ---")

    print(
        verified.groupby("model")
        .size()
        .to_string()
    )

    print("\nTotal records:", len(verified))
    print("Total columns:", len(verified.columns))
    print("Unique run IDs: PASSED")

    print("\n--- FINAL MODEL RECORDS ---")

    print(
        verified.loc[
            verified["run_id"].isin([
                "FINAL_ETA_01",
                "FINAL_ETA_V2"
            ]),
            [
                "run_id",
                "model",
                "val_rmse",
                "test_rmse",
                "test_mae",
                "test_r2"
            ]
        ].to_string(index=False)
    )

    print("\nHistorical SHA256:", sha256(HISTORICAL))
    print("Canonical SHA256:", sha256(CANONICAL))

    print("\nHistorical records preserved: PASSED")
    print("Canonical experiment log saved: PASSED")
    print("Model retrained: NO")

    print("\nEXPERIMENT RECONCILIATION COMPLETED")


if __name__ == "__main__":
    main()
