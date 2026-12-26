"""One-command reproduction of ALL development evaluation results from cached data.

Usage (from backend/):
  python -m eval.reproduce

NEVER invokes --final flags or live paid LLM APIs.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]

STEPS: tuple[tuple[str, list[str]], ...] = (
    ("Influencer Intel (train + tuning ONLY)", [sys.executable, "-u", "-m", "eval.run_influencer_intel", "--n-resamples", "1000"]),
    ("Trend Scout (tuning 5 weeks, seen creators ONLY)", [sys.executable, "-u", "-m", "eval.run_trend_scout"]),
    ("Campaign Auditor (dev seeds 1-200, held-out seeds 9001-9020)", [sys.executable, "-u", "-m", "eval.run_campaign_auditor"]),
    ("Spending Plan (tuning first 4 weeks, no LLM)", [sys.executable, "-u", "-m", "eval.run_spending_plan"]),
)


def main() -> None:
    t_all = time.perf_counter()
    for label, cmd in STEPS:
        print(f"\n=== {label} ===", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, cwd=BACKEND_ROOT, check=True)
        print(f"--- Done in {time.perf_counter() - t0:.1f}s ---", flush=True)
    print(f"\nALL development evaluations reproduced in {time.perf_counter() - t_all:.1f}s.")
    print("Results saved under backend/results/ (final test splits untouched).")


if __name__ == "__main__":
    main()
