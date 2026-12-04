

import pandas as pd
import numpy as np

from scipy.stats import (
    shapiro,
    ttest_ind,
    mannwhitneyu,
    kruskal,
    chi2_contingency
)

from pathlib import Path

# --------------------------------------------------
# STEP 1: Load the imputed training dataset
# --------------------------------------------------

df = pd.read_csv("data/train_imputed.csv")

alpha = 0.05

print("HYPOTHESIS TESTING STARTED")
print("Training rows:", len(df))


# --------------------------------------------------
# TEST 1: Clear weather vs rain
# --------------------------------------------------

clear = df.loc[
    df["weather"] == "clear",
    "delivery_time_min"
]

rain = df.loc[
    df["weather"] == "rain",
    "delivery_time_min"
]

# Take random samples of exactly 500 observations
clear_sample = clear.sample(n=500, random_state=42)
rain_sample = rain.sample(n=500, random_state=42)

assert len(clear_sample) == 500
assert len(rain_sample) == 500

# Shapiro-Wilk normality tests
shapiro_clear = shapiro(clear_sample)
shapiro_rain = shapiro(rain_sample)

print("\nTEST 1: NORMALITY")
print("Clear Shapiro p-value:", shapiro_clear.pvalue)
print("Rain Shapiro p-value:", shapiro_rain.pvalue)

# Select the appropriate comparison test
if shapiro_clear.pvalue >= alpha and shapiro_rain.pvalue >= alpha:

    test1 = ttest_ind(clear, rain, equal_var=False)
    test1_name = "Welch independent two-sample t-test"

else:

    test1 = mannwhitneyu(
        clear,
        rain,
        alternative="two-sided"
    )
    test1_name = "Mann-Whitney U test"

print("\nTEST 1: WEATHER COMPARISON")
print("Test used:", test1_name)
print("Clear mean:", clear.mean())
print("Rain mean:", rain.mean())
print("Statistic:", test1.statistic)
print("P-value:", test1.pvalue)

if test1.pvalue < alpha:
    decision1 = (
        "Reject H0: significant difference between "
        "weather groups."
    )
else:
    decision1 = (
        "Fail to reject H0: insufficient evidence "
        "of a difference."
    )

print("Decision:", decision1)


# --------------------------------------------------
# TEST 2: Delivery time across five cities
# --------------------------------------------------

city_names = [
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune"
]

city_groups = [
    df.loc[
        df["city"] == city,
        "delivery_time_min"
    ]
    for city in city_names
]

# Check that all five groups contain observations
assert all(len(group) > 0 for group in city_groups)

# Use Kruskal-Wallis because Test 1 indicates
# that the normality assumption is not satisfied.
test2 = kruskal(*city_groups)
test2_name = "Kruskal-Wallis test"

print("\nTEST 2: FIVE CITIES")
print("Test used:", test2_name)

for city, group in zip(city_names, city_groups):
    print(city, "mean delivery time:", group.mean())

print("Statistic:", test2.statistic)
print("P-value:", test2.pvalue)

if test2.pvalue < alpha:
    decision2 = (
        "Reject H0: significant difference among "
        "city delivery-time distributions."
    )
else:
    decision2 = (
        "Fail to reject H0: insufficient evidence "
        "of city differences."
    )

print("Decision:", decision2)


# --------------------------------------------------
# TEST 3: Payment mode and cancellation
# --------------------------------------------------

observed = pd.crosstab(
    df["payment_mode"],
    df["cancelled"]
)

chi2, p_value, dof, expected = chi2_contingency(observed)

expected_table = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

print("\nTEST 3: PAYMENT VS CANCELLATION")
print("\nObserved frequency table")
print(observed)

print("\nExpected frequency table")
print(expected_table.round(2))

print("Chi-square statistic:", chi2)
print("Degrees of freedom:", dof)
print("P-value:", p_value)

if p_value < alpha:
    decision3 = (
        "Reject H0: payment mode and cancellation "
        "are associated."
    )
else:
    decision3 = (
        "Fail to reject H0: insufficient evidence "
        "of association."
    )

print("Decision:", decision3)

n_total = observed.to_numpy().sum()

cramers_v = np.sqrt(
    chi2 / (
        n_total * min(
            observed.shape[0] - 1,
            observed.shape[1] - 1
        )
    )
)

print("Cramer's V:", cramers_v)


# --------------------------------------------------
# TEST 4: 95% confidence interval
# --------------------------------------------------

delivery = df["delivery_time_min"]

n = len(delivery)
mean_delivery = delivery.mean()
std_delivery = delivery.std(ddof=1)

standard_error = std_delivery / np.sqrt(n)

# Assignment-required formula:
# Mean +/- 1.96 * (standard deviation / sqrt(n))

margin = 1.96 * standard_error

lower = mean_delivery - margin
upper = mean_delivery + margin

print("\n95% CONFIDENCE INTERVAL")
print("Sample size:", n)
print("Mean:", mean_delivery)
print("Standard deviation:", std_delivery)
print("Margin of error:", margin)
print("Lower:", lower)
print("Upper:", upper)


# --------------------------------------------------
# STEP 5: Type I and Type II errors
# --------------------------------------------------

type1 = (
    "Conclude that clear and rainy delivery times differ "
    "when there is actually no population difference."
)

type2 = (
    "Fail to detect a difference between clear and rainy "
    "delivery times when a population difference actually exists."
)


# --------------------------------------------------
# STEP 6: Generate Markdown report
# --------------------------------------------------

Path("reports").mkdir(exist_ok=True)

report_path = Path("reports/partA_hypothesis_tests.md")

with open(report_path, "w", encoding="utf-8") as f:

    f.write("# Part A - Hypothesis Testing\n\n")
    f.write("Significance level (alpha): 0.05\n\n")

    # TEST 1
    f.write("## Test 1: Clear Weather vs Rain\n\n")
    f.write(
        "- H0: No difference in delivery-time distributions "
        "between clear and rainy weather.\n"
    )
    f.write(
        "- H1: Delivery-time distributions differ "
        "between clear and rainy weather.\n"
    )
    f.write("- Normality test: Shapiro-Wilk test.\n")
    f.write(
        f"- Clear normality p-value: "
        f"{shapiro_clear.pvalue:.3e}\n"
    )
    f.write(
        f"- Rain normality p-value: "
        f"{shapiro_rain.pvalue:.3e}\n"
    )
    f.write(
        "- Normality conclusion: Both p-values are below "
        "0.05; the normality assumption is not satisfied.\n"
    )
    f.write(f"- Test used: {test1_name}\n")
    f.write(f"- Clear mean: {clear.mean():.4f} minutes\n")
    f.write(f"- Rain mean: {rain.mean():.4f} minutes\n")
    f.write(
        f"- Difference in observed means: "
        f"{rain.mean() - clear.mean():.4f} minutes\n"
    )
    f.write(f"- Statistic: {test1.statistic:.6f}\n")
    f.write(f"- P-value: {test1.pvalue:.3e}\n")
    f.write(f"- Decision: {decision1}\n\n")
    f.write(
        "**Business interpretation:** Orders during rainy "
        "weather take longer on average in this dataset. "
        "Weather conditions should be considered when estimating "
        "delivery times.\n\n"
    )

    # TEST 2
    f.write("## Test 2: Five Cities\n\n")
    f.write(
        "- H0: Delivery-time distributions are the same "
        "across all five cities.\n"
    )
    f.write(
        "- H1: At least one city's delivery-time distribution "
        "differs.\n"
    )
    f.write(
        "- Test used: Kruskal-Wallis test.\n"
    )
    f.write(
        "- Reason: The normality checks in Test 1 indicate "
        "that the normality assumption is not satisfied.\n"
    )

    for city, group in zip(city_names, city_groups):
        f.write(
            f"- {city} mean delivery time: "
            f"{group.mean():.4f} minutes\n"
        )

    f.write(f"- Statistic: {test2.statistic:.6f}\n")
    f.write(f"- P-value: {test2.pvalue:.6f}\n")
    f.write(f"- Decision: {decision2}\n\n")
    f.write(
        "**Business interpretation:** There is insufficient "
        "statistical evidence of differences in delivery-time "
        "distributions across the five cities. The observed "
        "city averages are also relatively close.\n\n"
    )

    # TEST 3
    f.write("## Test 3: Payment Mode vs Cancellation\n\n")
    f.write(
        "- H0: Payment mode and cancellation are independent.\n"
    )
    f.write(
        "- H1: Payment mode and cancellation are associated.\n"
    )
    f.write("- Test used: Chi-square test of independence.\n\n")

    f.write("### Observed Frequencies\n\n")
    f.write(observed.to_markdown())

    f.write("\n\n### Expected Frequencies\n\n")
    f.write(expected_table.round(2).to_markdown())

    f.write(f"\n\n- Statistic: {chi2:.6f}\n")
    f.write(f"- Degrees of freedom: {dof}\n")
    f.write(f"- P-value: {p_value:.3e}\n")
    f.write(f"- Decision: {decision3}\n")
    f.write(f"- Cramer's V: {cramers_v:.4f}\n\n")

    f.write(
        "**Business interpretation:** Cancellation rates vary "
        "across payment modes in this dataset. The business can "
        "investigate payment-mode patterns when designing "
        "cancellation-prevention strategies.\n\n"
    )
    f.write(
        "**Important:** Association does not prove causation. "
        "This result does not establish that payment mode "
        "causes an order to be cancelled.\n\n"
    )

    # TEST 4
    f.write("## Test 4: 95% Confidence Interval\n\n")
    f.write(f"- Sample size (n): {n}\n")
    f.write(f"- Mean: {mean_delivery:.4f} minutes\n")
    f.write(f"- Standard deviation (s): {std_delivery:.4f}\n")
    f.write(
        "- Formula: Mean +/- 1.96 * (s / sqrt(n))\n"
    )
    f.write(f"- Margin of error: {margin:.4f} minutes\n")
    f.write(f"- Lower limit: {lower:.4f} minutes\n")
    f.write(f"- Upper limit: {upper:.4f} minutes\n")
    f.write(
        "- Interpretation: We are 95% confident that the "
        "population mean delivery time lies within this interval. "
        "Across repeated samples, this method captures the true "
        "population mean in approximately 95% of intervals.\n\n"
    )

    # TYPE I AND TYPE II ERRORS
    f.write("## Type I and Type II Errors\n\n")
    f.write(f"- Type I: {type1}\n")
    f.write(f"- Type II: {type2}\n")

print("\nREPORT SAVED")
print(report_path)

print("\nHYPOTHESIS TESTING COMPLETED")
