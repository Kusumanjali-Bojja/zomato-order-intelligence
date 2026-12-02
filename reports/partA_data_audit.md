# Part A - Data Foundation and Statistical Audit

## Cleaning step log

| Step | Description | Rows | Missing cells |
|---|---|---:|---:|
| Raw | Original dataset | 12400 | 1245 |
| Step 1 | Removed exact duplicate rows | 12000 | 1200 |
| Step 2 | Standardised strings, city names and weather | 12000 | 1440 |
| Step 3 | Converted order values and timestamps | 12000 | 1440 |
| Step 4 | Removed zero-item and negative-distance rows | 11960 | 1437 |
