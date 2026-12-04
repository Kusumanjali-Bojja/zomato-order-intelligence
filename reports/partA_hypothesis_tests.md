# Part A - Hypothesis Testing

Significance level (alpha): 0.05

## Test 1: Clear Weather vs Rain

- H0: No difference in delivery-time distributions between clear and rainy weather.
- H1: Delivery-time distributions differ between clear and rainy weather.
- Normality test: Shapiro-Wilk test.
- Clear normality p-value: 2.175e-09
- Rain normality p-value: 9.232e-06
- Normality conclusion: Both p-values are below 0.05; the normality assumption is not satisfied.
- Test used: Mann-Whitney U test
- Clear mean: 51.5229 minutes
- Rain mean: 57.4687 minutes
- Difference in observed means: 5.9458 minutes
- Statistic: 5216525.000000
- P-value: 3.270e-65
- Decision: Reject H0: significant difference between weather groups.

**Business interpretation:** Orders during rainy weather take longer on average in this dataset. Weather conditions should be considered when estimating delivery times.

## Test 2: Five Cities

- H0: Delivery-time distributions are the same across all five cities.
- H1: At least one city's delivery-time distribution differs.
- Test used: Kruskal-Wallis test.
- Reason: The normality checks in Test 1 indicate that the normality assumption is not satisfied.
- Bengaluru mean delivery time: 54.1136 minutes
- Mumbai mean delivery time: 54.0002 minutes
- Delhi mean delivery time: 53.7337 minutes
- Hyderabad mean delivery time: 53.5103 minutes
- Pune mean delivery time: 54.1688 minutes
- Statistic: 2.993592
- P-value: 0.558898
- Decision: Fail to reject H0: insufficient evidence of city differences.

**Business interpretation:** There is insufficient statistical evidence of differences in delivery-time distributions across the five cities. The observed city averages are also relatively close.

## Test 3: Payment Mode vs Cancellation

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.
- Test used: Chi-square test of independence.

### Observed Frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequencies

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

- Statistic: 182.224912
- Degrees of freedom: 3
- P-value: 2.917e-39
- Decision: Reject H0: payment mode and cancellation are associated.
- Cramer's V: 0.1380

**Business interpretation:** Cancellation rates vary across payment modes in this dataset. The business can investigate payment-mode patterns when designing cancellation-prevention strategies.

**Important:** Association does not prove causation. This result does not establish that payment mode causes an order to be cancelled.

## Test 4: 95% Confidence Interval

- Sample size (n): 9568
- Mean: 53.9166 minutes
- Standard deviation (s): 14.5575
- Formula: Mean +/- 1.96 * (s / sqrt(n))
- Margin of error: 0.2917 minutes
- Lower limit: 53.6249 minutes
- Upper limit: 54.2083 minutes
- Interpretation: We are 95% confident that the population mean delivery time lies within this interval. Across repeated samples, this method captures the true population mean in approximately 95% of intervals.

## Type I and Type II Errors

- Type I: Conclude that clear and rainy delivery times differ when there is actually no population difference.
- Type II: Fail to detect a difference between clear and rainy delivery times when a population difference actually exists.
