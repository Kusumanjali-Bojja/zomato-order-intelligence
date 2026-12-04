# Part A - Exploratory Data Analysis

## 1. Skewness Analysis

| Feature           |   Skewness Before |   Skewness After Log |
|:------------------|------------------:|---------------------:|
| delivery_time_min |            0.7173 |              -0.073  |
| order_value_inr   |           10.5778 |               0.6741 |

## 2. Top Three Correlated Features

| Feature       |   Correlation |
|:--------------|--------------:|
| distance_km   |        0.782  |
| prep_time_min |        0.3703 |
| rider_load    |        0.1915 |

## 3. Data Quality Report

| Dimension    | Finding                                                                                        | Cleaning Step          |
|:-------------|:-----------------------------------------------------------------------------------------------|:-----------------------|
| Accuracy     | 40 rows removed due to zero-item or negative-distance values                                   | Step 4                 |
| Completeness | 1437 missing cells remaining across four monitored columns before imputation                   | Missing-value analysis |
| Consistency  | 400 exact duplicate rows removed; strings, city names and data types standardised              | Steps 1, 2 and 3       |
| Timeliness   | Timestamp formats converted into datetime values; temporal validity not independently assessed | Step 3                 |

## 4. Interpretation

Skewness measures the asymmetry of a distribution. The log transformation may reduce positive skewness. Correlation measures the strength and direction of a linear relationship; it does not prove causation.
