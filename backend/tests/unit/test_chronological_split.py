"""Unit tests for strict chronological splitting and overlap guards."""

import pandas as pd
import pytest

from app.ml.splits import ChronologicalSplit, assert_no_temporal_overlap, chronological_split


@pytest.mark.unit
def test_chronological_split_strict_ordering(synthetic_csv_dfs):
    _, posts_df, _ = synthetic_csv_dfs
    sample = posts_df.sample(n=1500, random_state=7).copy()  # intentionally shuffled input
    split = chronological_split(sample)

    assert len(split.train) + len(split.val) + len(split.test) == len(sample)
    assert split.train["published_at"].max() < split.val["published_at"].min()
    assert split.val["published_at"].max() < split.test["published_at"].min()


@pytest.mark.unit
def test_overlap_guard_detects_leakage():
    t1 = pd.DataFrame({"published_at": pd.to_datetime(["2026-01-01", "2026-03-01"], utc=True)})
    t2 = pd.DataFrame({"published_at": pd.to_datetime(["2026-02-15", "2026-04-01"], utc=True)})
    t3 = pd.DataFrame({"published_at": pd.to_datetime(["2026-05-01"], utc=True)})
    bad_split = ChronologicalSplit(
        train=t1,
        val=t2,
        test=t3,
        val_cutoff=pd.Timestamp("2026-02-15", tz="UTC"),
        test_cutoff=pd.Timestamp("2026-05-01", tz="UTC"),
    )
    with pytest.raises(AssertionError, match="Temporal leakage detected"):
        assert_no_temporal_overlap(bad_split)
