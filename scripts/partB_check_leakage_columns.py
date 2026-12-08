
import pandas as pd

df = pd.read_csv("data/orders.csv")

print("ORIGINAL ORDERS.CSV COLUMNS")
print("=" * 40)

for i, col in enumerate(df.columns, start=1):
    print(f"{i}. {col}")

print("\nTotal original columns:", len(df.columns))
