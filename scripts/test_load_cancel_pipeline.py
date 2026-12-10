import sys
import joblib
import __main__

sys.path.insert(0, ".")

from scripts.partB_cancel_pipeline import build_cancel_features

__main__.build_cancel_features = build_cancel_features

pipeline = joblib.load("models/cancel_pipeline.joblib")

print("PIPELINE LOADED SUCCESSFULLY")
print(pipeline)
print("Pipeline steps:", pipeline.named_steps.keys())
