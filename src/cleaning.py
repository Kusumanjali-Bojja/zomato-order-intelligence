
import pandas as pd


def missing_count(df):
    """Count missing cells in the four specified columns."""
    columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]
    return int(df[columns].isna().sum().sum())


def write_cleaning_log(step, description, df):
    """Write the row count and missing-value count to the cleaning log."""
    with open("reports/partA_cleaning_log.md", "a", encoding="utf-8") as file:
        file.write(
            f"| {step} | {description} | {len(df)} | "
            f"{missing_count(df)} |\n"
        )


def clean_orders(df):
    """
    Clean the raw orders dataset in four steps.

    Step 1: Remove exact duplicate rows.
    Step 2: Standardise strings and weather missing values.
    Step 3: Correct data types.
    Step 4: Remove impossible values.
    """

    df = df.copy()

    # Create or reset the cleaning-stage log
    with open("reports/partA_cleaning_log.md", "w", encoding="utf-8") as file:
        file.write("# Part A - Data Foundation and Statistical Audit\n\n")
        file.write("## Cleaning step log\n\n")
        file.write(
            "| Step | Description | Rows | Missing cells |\n"
        )
        file.write(
            "|---|---|---:|---:|\n"
        )

    # Record raw dataset counts
    write_cleaning_log("Raw", "Original dataset", df)

    # STEP 1: Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    write_cleaning_log(
        "Step 1",
        "Removed exact duplicate rows",
        df
    )

    # STEP 2: Standardise strings
    string_columns = df.select_dtypes(include=["object"]).columns

    for column in string_columns:
        df[column] = df[column].str.strip()

    # Standardise city names
    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({
        "Bangalore": "Bengaluru"
    })

    # Convert the text NA in weather into a true missing value
    df["weather"] = df["weather"].replace("NA", pd.NA)

    write_cleaning_log(
        "Step 2",
        "Standardised strings, city names and weather",
        df
    )

    # STEP 3: Correct data types

    # Convert order values such as INR 1,240 into numeric values
    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    # Parse the two timestamp formats separately
    timestamp_text = df["order_ts"].astype(str).str.strip()

    year_first = timestamp_text.str.match(r"^\d{4}-\d{2}-\d{2}")
    day_first = ~year_first

    parsed_dates = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns]"
    )

    parsed_dates.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise"
    )

    parsed_dates.loc[day_first] = pd.to_datetime(
        timestamp_text.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise"
    )

    df["order_ts"] = parsed_dates

    write_cleaning_log(
        "Step 3",
        "Converted order values and timestamps",
        df
    )

    # STEP 4: Remove impossible values
    df = df[
        (df["items"] != 0) &
        (df["distance_km"].isna() | (df["distance_km"] >= 0))
    ].copy()

    write_cleaning_log(
        "Step 4",
        "Removed zero-item and negative-distance rows",
        df
    )

    return df

def impute_train_test(train, test):

    # Make copies so the original datasets remain unchanged
    train = train.copy()
    test = test.copy()

    # Identify numeric columns
    numeric_columns = train.select_dtypes(include="number").columns

    # Calculate medians using training data only
    medians = train[numeric_columns].median()

    # Apply training medians to both datasets
    train[numeric_columns] = train[numeric_columns].fillna(medians)
    test[numeric_columns] = test[numeric_columns].fillna(medians)

    # Calculate the most frequent weather category from training data
    weather_mode = train["weather"].mode()[0]

    # Apply the training mode to both datasets
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    # Verify that no missing values remain
    assert train.isnull().sum().sum() == 0
    assert test.isnull().sum().sum() == 0

    return train, test



