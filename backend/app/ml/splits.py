"""Chronological train/validation/test splitting with strict temporal leakage guards."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    """Strictly time-ordered dataset partitions."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_cutoff: pd.Timestamp
    test_cutoff: pd.Timestamp


def assert_no_temporal_overlap(split: ChronologicalSplit) -> None:
    """Raise AssertionError if any timestamp leaks backward across splits."""
    if split.train.empty or split.val.empty or split.test.empty:
        raise AssertionError("All chronological splits (train, val, test) must be non-empty.")

    max_train = split.train["published_at"].max()
    min_val = split.val["published_at"].min()
    max_val = split.val["published_at"].max()
    min_test = split.test["published_at"].min()

    if not (max_train < min_val):
        raise AssertionError(
            f"Temporal leakage detected between train ({max_train}) and val ({min_val})."
        )
    if not (max_val < min_test):
        raise AssertionError(
            f"Temporal leakage detected between val ({max_val}) and test ({min_test})."
        )


def chronological_split(
    df: pd.DataFrame,
    *,
    train_frac: float = 8.0 / 12.0,
    val_frac: float = 2.0 / 12.0,
    time_col: str = "published_at",
) -> ChronologicalSplit:
    """Split a time-stamped DataFrame chronologically (default: 8m train / 2m val / 2m test)."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("Invalid split fractions; must satisfy train_frac + val_frac < 1.0.")

    ordered = df.copy()
    ordered[time_col] = pd.to_datetime(ordered[time_col], utc=True)
    ordered = ordered.sort_values(time_col, kind="mergesort").reset_index(drop=True)

    t_min = ordered[time_col].min()
    t_max = ordered[time_col].max()
    span = t_max - t_min
    val_cutoff = t_min + span * train_frac
    test_cutoff = t_min + span * (train_frac + val_frac)

    train_df = ordered[ordered[time_col] < val_cutoff].copy()
    val_df = ordered[(ordered[time_col] >= val_cutoff) & (ordered[time_col] < test_cutoff)].copy()
    test_df = ordered[ordered[time_col] >= test_cutoff].copy()

    split = ChronologicalSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        val_cutoff=val_cutoff,
        test_cutoff=test_cutoff,
    )
    assert_no_temporal_overlap(split)
    return split
