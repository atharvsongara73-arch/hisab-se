"""Date-based evaluation splits (30-day maturity cutoff, 8w test, 8w tuning, earlier train)
and 10% unseen creator holdout persisted to data/unseen_creators.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MATURITY_CUTOFF_DAYS = 30
TEST_WINDOW_WEEKS = 8
TUNING_WINDOW_WEEKS = 8
UNSEEN_CREATOR_FRACTION = 0.10


@dataclass(frozen=True)
class EvaluationSplitBundle:
    """Immutable container for temporal + unseen-creator evaluation partitions."""

    collected_at_anchor: pd.Timestamp
    maturity_cutoff: pd.Timestamp
    test_start: pd.Timestamp
    tuning_start: pd.Timestamp
    unseen_creator_ids: frozenset[str]
    train: pd.DataFrame
    tuning: pd.DataFrame
    test_all: pd.DataFrame
    test_seen: pd.DataFrame
    test_unseen: pd.DataFrame
    immature_excluded: pd.DataFrame

    def summary(self) -> dict:
        return {
            "collected_at_anchor": self.collected_at_anchor.isoformat(),
            "maturity_cutoff": self.maturity_cutoff.isoformat(),
            "tuning_start": self.tuning_start.isoformat(),
            "test_start": self.test_start.isoformat(),
            "unseen_creator_count": len(self.unseen_creator_ids),
            "rows": {
                "train_seen": int(len(self.train)),
                "tuning_seen": int(len(self.tuning)),
                "test_all": int(len(self.test_all)),
                "test_seen": int(len(self.test_seen)),
                "test_unseen": int(len(self.test_unseen)),
                "immature_excluded": int(len(self.immature_excluded)),
            },
        }


def select_and_save_unseen_creators(
    creator_ids: list[str] | pd.Series,
    output_path: Path,
    *,
    fraction: float = UNSEEN_CREATOR_FRACTION,
    seed: int = 2027,
) -> frozenset[str]:
    """Randomly select 10% of creators with fixed seed and persist to JSON."""
    unique_ids = sorted({str(cid) for cid in creator_ids})
    if len(unique_ids) < 2:
        raise ValueError("Need at least 2 unique creators to hold out unseen creators.")
    count = max(1, int(round(len(unique_ids) * fraction)))
    rng = np.random.default_rng(seed)
    chosen = sorted(str(x) for x in rng.choice(unique_ids, size=count, replace=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "fraction": fraction,
        "total_creators": len(unique_ids),
        "unseen_count": len(chosen),
        "unseen_creator_ids": chosen,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return frozenset(chosen)


def load_unseen_creators(path: Path) -> frozenset[str]:
    """Load persisted unseen creator IDs from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(str(cid) for cid in data["unseen_creator_ids"])


def assert_split_integrity(bundle: EvaluationSplitBundle) -> None:
    """Raise AssertionError on any temporal overlap, immature row leak, or unseen-creator leak."""
    # Temporal ordering assertions
    if not bundle.immature_excluded.empty:
        if not (bundle.immature_excluded["published_at"].min() > bundle.maturity_cutoff):
            raise AssertionError("Immature partition contains mature timestamps.")
    if not bundle.test_all.empty:
        if not (bundle.test_all["published_at"].max() <= bundle.maturity_cutoff):
            raise AssertionError("Test split includes immature videos newer than 30-day cutoff.")
        if not (bundle.test_all["published_at"].min() >= bundle.test_start):
            raise AssertionError("Test split starts before test_start.")
    if not bundle.tuning.empty:
        if not (bundle.tuning["published_at"].max() < bundle.test_start):
            raise AssertionError("Tuning split overlaps final test split.")
        if not (bundle.tuning["published_at"].min() >= bundle.tuning_start):
            raise AssertionError("Tuning split starts before tuning_start.")
    if not bundle.train.empty:
        if not (bundle.train["published_at"].max() < bundle.tuning_start):
            raise AssertionError("Train split overlaps tuning split.")

    # Unseen-creator isolation assertions
    if not bundle.train.empty:
        overlap = set(bundle.train["channel_id"].astype(str)) & bundle.unseen_creator_ids
        if overlap:
            raise AssertionError(f"Unseen creators leaked into train split: {sorted(overlap)[:5]}")
    if not bundle.tuning.empty:
        overlap = set(bundle.tuning["channel_id"].astype(str)) & bundle.unseen_creator_ids
        if overlap:
            raise AssertionError(f"Unseen creators leaked into tuning split: {sorted(overlap)[:5]}")


def build_evaluation_splits(
    df: pd.DataFrame,
    *,
    creator_col: str = "channel_id",
    time_col: str = "published_at",
    collected_col: str = "collected_at",
    unseen_path: Path | None = None,
    unseen_creator_ids: frozenset[str] | None = None,
    unseen_fraction: float = UNSEEN_CREATOR_FRACTION,
    unseen_seed: int = 2027,
    maturity_days: int = MATURITY_CUTOFF_DAYS,
    tuning_weeks: int = TUNING_WINDOW_WEEKS,
    test_weeks: int = TEST_WINDOW_WEEKS,
) -> EvaluationSplitBundle:
    """Create date-based splits anchored 30 days before `collected_at` with 10% unseen holdout."""
    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], utc=True)
    work[collected_col] = pd.to_datetime(work[collected_col], utc=True)
    work[creator_col] = work[creator_col].astype(str)

    # Use minimum collected_at so EVERY retained video has >= 30 full days to mature
    anchor = work[collected_col].min()
    maturity_cutoff = anchor - pd.Timedelta(days=maturity_days)
    test_start = maturity_cutoff - pd.Timedelta(days=test_weeks * 7)
    tuning_start = test_start - pd.Timedelta(days=tuning_weeks * 7)

    if unseen_creator_ids is None:
        if unseen_path is not None and unseen_path.exists():
            unseen_ids = load_unseen_creators(unseen_path)
        elif unseen_path is not None:
            unseen_ids = select_and_save_unseen_creators(
                work[creator_col], unseen_path, fraction=unseen_fraction, seed=unseen_seed
            )
        else:
            unique_ids = sorted(work[creator_col].unique())
            count = max(1, int(round(len(unique_ids) * unseen_fraction)))
            rng = np.random.default_rng(unseen_seed)
            unseen_ids = frozenset(str(x) for x in rng.choice(unique_ids, size=count, replace=False))
    else:
        unseen_ids = frozenset(str(cid) for cid in unseen_creator_ids)

    immature = work[work[time_col] > maturity_cutoff].copy()
    mature = work[work[time_col] <= maturity_cutoff].copy()

    is_unseen = mature[creator_col].isin(unseen_ids)
    train_df = mature[(mature[time_col] < tuning_start) & (~is_unseen)].copy()
    tuning_df = mature[
        (mature[time_col] >= tuning_start) & (mature[time_col] < test_start) & (~is_unseen)
    ].copy()
    test_all = mature[mature[time_col] >= test_start].copy()
    test_seen = test_all[~test_all[creator_col].isin(unseen_ids)].copy()
    test_unseen = test_all[test_all[creator_col].isin(unseen_ids)].copy()

    bundle = EvaluationSplitBundle(
        collected_at_anchor=anchor,
        maturity_cutoff=maturity_cutoff,
        test_start=test_start,
        tuning_start=tuning_start,
        unseen_creator_ids=unseen_ids,
        train=train_df,
        tuning=tuning_df,
        test_all=test_all,
        test_seen=test_seen,
        test_unseen=test_unseen,
        immature_excluded=immature,
    )
    assert_split_integrity(bundle)
    return bundle
