# Part A – Data Foundation and Statistical Audit

## 1. Project Overview

The objective of Part A was to clean, validate and statistically analyse the Zomato order dataset before developing machine-learning models.

The analysis covered data cleaning, missing-value treatment, outlier detection, train-test splitting, data integration, exploratory data analysis and hypothesis testing.

## 2. Data Cleaning and Validation

The original dataset contained 12,400 records.

| Cleaning stage | Rows remaining |
|---|---:|
| Original dataset | 12,400 |
| After duplicate removal | 12,000 |
| After standardisation | 12,000 |
| After timestamp and value parsing | 12,000 |
| After removing impossible records | 11,960 |

The following cleaning operations were performed:

- Removed exact duplicate records.
- Standardised city names and corrected Bangalore to Bengaluru.
- Converted order values into numeric format.
- Parsed timestamps into a consistent datetime format.
- Removed records with zero items or negative delivery distance.
- Validated city names, timestamps, order values and other domain constraints.

Final cleaned dataset: **11,960 records**.

All cleaning assertions passed.

### Cleaning-stage verification

| Step | Description | Rows | Missing cells |
|---|---|---:|---:|
| Raw | Original dataset | 12400 | 1245 |
| Step 1 | Removed exact duplicate rows | 12000 | 1200 |
| Step 2 | Standardised strings, city names and weather | 12000 | 1440 |
| Step 3 | Converted order values and timestamps | 12000 | 1440 |
| Step 4 | Removed zero-item and negative-distance rows | 11960 | 1437 |

All five stages match the reference counts. Missing values increase during standardization because literal NA weather values are converted to actual missing values.

## 3. Train-Test Split

The cleaned dataset was split using an 80:20 ratio.

| Dataset | Records |
|---|---:|
| Training | 9,568 |
| Testing | 2,392 |
| Total | 11,960 |

The split used `random_state=42` and stratification based on the cancellation target.

Cancellation rates:

- Training: 6.54%
- Testing: 6.56%

The similar cancellation rates indicate that stratification preserved the target distribution across the two datasets.

## 4. Outlier Detection

The Interquartile Range (IQR) method was used to identify unusual order values.

| Measure | Value |
|---|---:|
| Q1 | ₹404 |
| Q3 | ₹1,066 |
| IQR | ₹662 |
| Lower fence | -₹589 |
| Upper fence | ₹2,059 |

Outlier counts:

- Training: 124
- Testing: 30

The IQR fences were calculated using the training dataset and applied to both datasets. Outlier records were flagged rather than removed to preserve potentially useful information.

## 5. Missing-Value Treatment

Missing values were identified in:

- Distance
- Preparation time
- Rider load
- Weather

Numeric missing values were imputed using training-set medians. Weather missing values were imputed using the training-set mode.

The same training statistics were applied to the testing dataset.

After imputation:

- Training missing values: 0
- Testing missing values: 0

The original `train.csv` and `test.csv` files retained their missing values. Separate imputed files were saved for analysis.

## 6. Restaurant and Customer Data Integration

The imputed training dataset was merged with restaurant and customer datasets using left joins.

| Merge | Matched records | Unmatched records |
|---|---:|---:|
| Restaurant | 9,568 | 0 |
| Customer | 9,568 | 0 |

Both merge verification checks passed.

The final merged training dataset contained 9,568 records.

## 7. Exploratory Data Analysis

### 7.1 Delivery Time and Weather

Delivery times were analysed by city and weather category.

The mean delivery time was higher under heavy rain than under clear weather in all five cities.

The highest heavy-rain city average was observed in Pune at approximately 67.69 minutes.

#### Complete city-weather grouped statistics

| City      | Weather    |   Mean delivery time (min) |   Order count |   Cancellation rate (%) |
|:----------|:-----------|---------------------------:|--------------:|------------------------:|
| Bengaluru | clear      |                    51.6830 |          1332 |                  5.9309 |
| Bengaluru | heavy_rain |                    65.6164 |           140 |                 16.4286 |
| Bengaluru | rain       |                    57.9879 |           420 |                  5.2381 |
| Delhi     | clear      |                    51.3877 |          1304 |                  5.2147 |
| Delhi     | heavy_rain |                    64.7141 |           149 |                 13.4228 |
| Delhi     | rain       |                    57.2132 |           409 |                  4.6455 |
| Hyderabad | clear      |                    51.4180 |          1249 |                  5.6845 |
| Hyderabad | heavy_rain |                    65.8387 |           119 |                 11.7647 |
| Hyderabad | rain       |                    56.6504 |           365 |                  6.3014 |
| Mumbai    | clear      |                    51.4955 |          1502 |                  7.3236 |
| Mumbai    | heavy_rain |                    64.6113 |           186 |                 13.4409 |
| Mumbai    | rain       |                    58.1499 |           431 |                  7.4246 |
| Pune      | clear      |                    51.6214 |          1372 |                  5.1020 |
| Pune      | heavy_rain |                    67.6938 |           162 |                 16.0494 |
| Pune      | rain       |                    57.2152 |           428 |                  5.6075 |

All 15 groups account for the complete 9,568-row imputed training dataset. Statistics are calculated after validated restaurant and customer joins.

### 7.2 Percentage of Orders Taking More Than 60 Minutes

| City | Percentage |
|---|---:|
| Bengaluru | 30.29% |
| Delhi | 30.72% |
| Hyderabad | 29.20% |
| Mumbai | 30.11% |
| Pune | 30.02% |

NumPy Boolean-mask calculations were independently compared with Pandas results. All five city-level calculations matched.

### 7.3 NumPy City-Weather Mean Delivery-Time Matrix

Rows represent cities and columns represent weather conditions.

| City | Clear | Heavy rain | Rain |
|---|---:|---:|---:|
| Bengaluru | 51.68 | 65.62 | 57.99 |
| Delhi | 51.39 | 64.71 | 57.21 |
| Hyderabad | 51.42 | 65.84 | 56.65 |
| Mumbai | 51.50 | 64.61 | 58.15 |
| Pune | 51.62 | 67.69 | 57.22 |

The NumPy matrix was verified against a Pandas pivot table using `np.allclose()` with a tolerance of 1e-6. Verification passed.

### 7.4 Skewness Analysis

| Feature | Original skewness | Log-transformed skewness |
|---|---:|---:|
| Delivery time | 0.7173 | -0.0730 |
| Order value | 10.5778 | 0.6741 |

The log transformation made delivery time approximately symmetric. Order value remained moderately right-skewed after transformation.

### 7.5 Correlation Analysis

Top three features correlated with delivery time:

| Feature | Pearson correlation |
|---|---:|
| Distance | 0.7820 |
| Preparation time | 0.3703 |
| Rider load | 0.1915 |

Distance had the strongest positive correlation with delivery time.

Correlation indicates association and does not establish causation.

## 8. Hypothesis Testing

A significance level of 0.05 was used for the hypothesis tests.

### 8.1 Shapiro-Wilk Normality Test

Random samples of 500 observations were selected from clear-weather and rainy-weather delivery times.

| Group | Test statistic | P-value |
|---|---:|---:|
| Clear weather | 0.9658 | 2.1747 × 10⁻⁹ |
| Rain | 0.9823 | 9.2317 × 10⁻⁶ |

Both p-values were below 0.05. Therefore, the normality null hypothesis was rejected for both samples.

### 8.2 Mann-Whitney U Test: Clear Weather vs Rain

The Mann-Whitney U test was selected because the normality assumption was not met.

- U statistic: 5,216,525.0
- P-value: 3.2699 × 10⁻⁶⁵

**Conclusion:** There is a statistically significant difference between clear-weather and rainy-weather delivery-time distributions.

This result indicates an association and does not establish that weather causes the difference.

### 8.3 Kruskal-Wallis Test: Delivery Time Across Cities

The Kruskal-Wallis test was used to compare delivery-time distributions across Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

- H statistic: 2.9936
- P-value: 0.5589

**Conclusion:** Since the p-value was greater than 0.05, the null hypothesis was not rejected. There was insufficient statistical evidence of a difference in delivery-time distributions across the five cities.

### 8.4 Chi-Square Test: Payment Mode vs Cancellation

The Chi-square test of independence was used to investigate the association between payment mode and order cancellation.

**Observed Frequencies**

| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Card | 1,841 | 96 |
| COD | 1,574 | 247 |
| UPI | 4,653 | 245 |
| Wallet | 874 | 38 |

**Expected Frequencies**

| Payment mode | Not cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Card | 1,810.27 | 126.73 |
| COD | 1,701.86 | 119.14 |
| UPI | 4,577.54 | 320.46 |
| Wallet | 852.33 | 59.67 |

**Test Results**

- Chi-square statistic: 182.2249
- Degrees of freedom: 3
- P-value: 2.9172 × 10⁻³⁹
- Significance level: 0.05

**Conclusion:** Since the p-value is below 0.05, the null hypothesis of independence is rejected. There is a statistically significant association between payment mode and order cancellation.

COD had 247 observed cancellations compared with 119.14 expected under the independence assumption. This is a descriptive observation and does not establish that COD causes cancellations.

### 8.5 95% Confidence Interval for Mean Delivery Time

| Measure | Value |
|---|---:|
| Sample mean | 53.9166 minutes |
| Sample standard deviation | 14.5575 minutes |
| Sample size | 9,568 |
| Margin of error | 0.2917 minutes |
| Lower limit | 53.6249 minutes |
| Upper limit | 54.2083 minutes |

**Conclusion:** The estimated 95% confidence interval for the population mean delivery time was approximately 53.62 to 54.21 minutes.

### 8.6 Type I and Type II Errors

**Type I Error:** Concluding that clear-weather and rainy-weather delivery-time distributions differ when no actual difference exists. The significance level controls the Type I error probability at 0.05.

**Type II Error:** Failing to identify a real difference between clear-weather and rainy-weather delivery-time distributions.

## 9. Data Quality Assessment

| Dimension | Issue identified | Cleaning action | Final status |
|---|---|---|---|
| Accuracy | Impossible orders and duplicate records | Removed duplicates and impossible orders | Domain checks passed |
| Completeness | Missing distance, preparation time, rider load and weather | Imputed using training statistics | No missing values after imputation |
| Consistency | Inconsistent city names and timestamp formats | Standardised city names and parsed timestamps | Standardised |
| Timeliness | Orders outside the required date range | Validated timestamps against required date range | Date range assertions passed |

## 10. Part A Conclusion

The raw order dataset was cleaned, validated and prepared for subsequent machine-learning tasks.

The project successfully completed:

- Data cleaning and validation.
- Stratified train-test splitting.
- IQR-based outlier flagging.
- Missing-value imputation without test-set leakage.
- Restaurant and customer data integration.
- Pandas and NumPy analysis and verification.
- Skewness and correlation analysis.
- Hypothesis testing and confidence interval estimation.
- Data-quality assessment.

The cleaned, split and imputed datasets are available for the next modelling stage.

**Part A – Data Foundation and Statistical Audit: Analysis completed.**
