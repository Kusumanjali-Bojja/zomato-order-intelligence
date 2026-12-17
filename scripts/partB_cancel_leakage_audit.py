"""Compatibility entry point for the corrected Task 10 leakage audit."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.partB_cancel_leakage_demo import main


if __name__ == "__main__":
    main()
