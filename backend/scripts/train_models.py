"""Train and register XGBoost + Ridge baseline models on chronological splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.logging import configure_logging
from app.ml.trainer import train_and_save


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Train HISAB SE Influencer Intel ML models.")
    parser.add_argument(
        "--creators-csv",
        type=Path,
        default=BACKEND_ROOT / "data" / "processed" / "synthetic_creators.csv",
    )
    parser.add_argument(
        "--posts-csv",
        type=Path,
        default=BACKEND_ROOT / "data" / "processed" / "synthetic_historical_posts.csv",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=BACKEND_ROOT / "trained_models",
    )
    parser.add_argument("--version", type=str, default=None)
    args = parser.parse_args()

    creators_df = pd.read_csv(args.creators_csv)
    posts_df = pd.read_csv(args.posts_csv)
    metrics = train_and_save(
        creators_df,
        posts_df,
        args.model_dir,
        version=args.version,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
