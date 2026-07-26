"""Reproduces the full analysis end-to-end. Run with: python src/run_all.py"""
import subprocess
import sys
from pathlib import Path

STEPS = [
    "data_prep.py",
    "model.py",
    "investment_score.py",
    "make_figures.py",
    "export_dashboard_data.py",
    "build_dashboard.py",
    "generate_memo.py",
]

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    for step in STEPS:
        print(f"\n{'='*60}\nRunning {step}\n{'='*60}")
        result = subprocess.run([sys.executable, str(here / step)], cwd=here)
        if result.returncode != 0:
            print(f"FAILED at {step}")
            sys.exit(1)
    print("\nAll steps completed. See outputs/ and docs/dashboard.html")
