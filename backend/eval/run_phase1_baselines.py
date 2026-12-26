"""Run Phase 1 offline evaluation: targets, splits, unseen creators, baselines, bootstrap CIs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings
from eval.baselines import MostFollowedBaseline, UsualResultBaseline
from eval.splits import build_evaluation_splits
from eval.targets import compute_usual_and_target


def run_phase1(
    input_parquet: Path,
    unseen_json: Path,
    report_path: Path,
    *,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> dict:
    raw = pd.read_parquet(input_parquet)
    df_targeted = compute_usual_and_target(raw)
    bundle = build_evaluation_splits(
        df_targeted,
        unseen_path=unseen_json,
        unseen_seed=seed,
    )

    usual_bl = UsualResultBaseline().fit(bundle.train)
    most_followed_bl = MostFollowedBaseline(settings=get_settings()).select_portfolio(raw)

    report = {
        "input_parquet": str(input_parquet),
        "unseen_creators_file": str(unseen_json),
        "split_summary": bundle.summary(),
        "usual_result_baseline": {
            "tuning_seen": usual_bl.evaluate(bundle.tuning, n_resamples=n_resamples, seed=seed),
            "test_all": usual_bl.evaluate(bundle.test_all, n_resamples=n_resamples, seed=seed),
            "test_seen": usual_bl.evaluate(bundle.test_seen, n_resamples=n_resamples, seed=seed),
            "test_unseen": usual_bl.evaluate(bundle.test_unseen, n_resamples=n_resamples, seed=seed),
        },
        "most_followed_baseline_summary": {
            k: v for k, v in most_followed_bl.items() if k != "allocations"
        }
        | {"top_5_allocations": most_followed_bl["allocations"][:5]},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 offline splits & baselines.")
    parser.add_argument(
        "--input",
        type=Path,
        default=BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet",
    )
    parser.add_argument(
        "--unseen-json",
        type=Path,
        default=BACKEND_ROOT / "data" / "unseen_creators.json",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=BACKEND_ROOT / "data" / "phase1_baseline_report.json",
    )
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"Input parquet not found: {args.input}. "
            "Set YOUTUBE_API_KEY and run `python data/collect_youtube.py` first."
        )

    report = run_phase1(
        args.input,
        args.unseen_json,
        args.report_out,
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
