"""
run_pipeline.py
===============
Run the whole Sprint 2 pipeline: models, integration, figures.

ML, DL, CV and NLP do not depend on each other, so they run in parallel.

Author : Muzamil banu
Course : AIML - Anudip Foundation
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = [
    ["feature_engineering.py"],
    ["ml_models.py", "deep_learning.py", "computer_vision.py", "nlp_analysis.py"],
    ["risk_pipeline.py"],
    ["model_visualization.py"],
]


def main() -> int:
    for stage in STAGES:
        running = [(name, subprocess.Popen([sys.executable, str(HERE / name)],
                                           stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True))
                   for name in stage]
        failed = []
        for name, process in running:
            output, _ = process.communicate()
            print(f"\n{'#' * 70}\n# {name}\n{'#' * 70}\n{output}")
            if process.returncode:
                failed.append(name)
        if failed:
            print(f"[run_pipeline] FAILED: {', '.join(failed)}")
            return 1
    print("[run_pipeline] Done. See Results/, Models/, Visualizations/ and "
          "Dataset/scored_transactions.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
