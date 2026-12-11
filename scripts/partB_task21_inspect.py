
import __main__
import json
import joblib

from partB_cancel_pipeline import build_cancel_features

__main__.build_cancel_features = build_cancel_features

pipeline = joblib.load("models/cancel_pipeline.joblib")

print("\nSAVED PIPELINE MODEL")
print(type(pipeline.named_steps["model"]).__name__)

print("\nSAVED THRESHOLD")
with open("models/cancel_threshold.json", "r") as f:
    threshold_data = json.load(f)

print(threshold_data)

print("\nTHRESHOLD REPORT MODEL")
print("Logistic Regression")

print("\nTASK 21 INSPECTION COMPLETE")
