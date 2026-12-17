
from pathlib import Path

import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    """
    Create engineered features for ETA prediction.

    Parameters
    ----------
    df : pandas DataFrame
        Raw order data.

    freq_counts : dict
        Restaurant order counts learned from training data only.

    Returns
    -------
    pandas DataFrame
        Orders with engineered features.
    """

    # Step 1: Copy data to avoid modifying original
    df = df.copy()

    # Step 2: Join restaurant information
    project_root = Path(__file__).resolve().parents[1]
    restaurants = pd.read_csv(
        project_root / "data" / "restaurants.csv"
    )

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one"
    )

    # Step 3: Extract hour from order timestamp
    df["order_ts"] = pd.to_datetime(df["order_ts"])

    df["hour"] = df["order_ts"].dt.hour

    # Step 4: Identify peak hours (7 PM to 9 PM)
    df["is_peak_hour"] = (
        (df["hour"] >= 19) &
        (df["hour"] <= 21)
    ).astype(int)

    # Step 5: Encode hour cyclically
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Step 6: Encode restaurant order frequency
    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    # Step 7: Create weather indicator
    df["is_rain"] = (
        df["weather"].isin(["rain", "heavy_rain"])
    ).astype(int)

    # Step 8: Create interaction feature
    df["distance_rain_interaction"] = (
        df["distance_km"] * df["is_rain"]
    )

    # Step 9: Create distance bands
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 3, 8, np.inf],
        labels=["short", "medium", "long"]
    )

    return df
