"""Deterministic tampering generator for Campaign Auditor training and evaluation.

Each draw picks `n_creators` (default 50) random creators using each one's full
history and tampers exactly `10`:
- 3 `sudden_spike`: multiply every post's views by 5 in a random 2-week period
  containing at least 2 posts.
- 3 `missing_history`: delete all posts in one continuous interior stretch covering
  a third of the creator's history (post count).
- 4 `content_drift`: replace the creator's last 5 posts' content & engagement stats
  with posts from an unrelated creator (low TF-IDF title similarity).

Development seeds (1-200) MUST remain strictly disjoint from held-out evaluation
seeds (9001-9020).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TamperType = Literal["sudden_spike", "missing_history", "content_drift"]

DEV_SEEDS: tuple[int, ...] = tuple(range(1, 201))
EVAL_SEEDS: tuple[int, ...] = tuple(range(9001, 9021))

N_CREATORS_PER_DRAW = 50
N_SPIKE = 3
N_MISSING = 3
N_DRIFT = 4


@dataclass
class TamperDraw:
    seed: int
    creator_ids: list[str]
    histories: dict[str, pd.DataFrame]
    labels: dict[str, TamperType | None]
    details: dict[str, dict]


class TamperIndex:
    """Precomputed creator histories and creator-to-creator title TF-IDF similarities."""

    def __init__(self, df: pd.DataFrame, *, min_posts: int = 15) -> None:
        work = df.copy()
        work["channel_id"] = work["channel_id"].astype(str)
        work["published_at"] = pd.to_datetime(work["published_at"], utc=True)
        sort_cols = ["channel_id", "published_at"]
        if "video_id" in work.columns:
            sort_cols.append("video_id")
        work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        self.histories: dict[str, pd.DataFrame] = {}
        self.spike_eligible: set[str] = set()
        self.donor_candidates: dict[str, list[str]] = {}

        for cid, grp in work.groupby("channel_id", sort=True):
            if len(grp) < min_posts:
                continue
            g = grp.reset_index(drop=True)
            self.histories[cid] = g
            if _find_two_week_windows(g["published_at"]):
                self.spike_eligible.add(cid)

        self.creator_ids: list[str] = sorted(self.histories.keys())
        self._build_dissimilar_donor_map()

    def _build_dissimilar_donor_map(self) -> None:
        if len(self.creator_ids) < 2:
            return
        docs: list[str] = []
        for cid in self.creator_ids:
            g = self.histories[cid]
            titles = g["title"].fillna("").astype(str).tolist() if "title" in g.columns else []
            docs.append(" ".join(titles))

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=5000,
            stop_words="english",
            sublinear_tf=True,
        )
        mat = vec.fit_transform(docs)
        sim = cosine_similarity(mat)
        np.fill_diagonal(sim, 1.0)

        n = len(self.creator_ids)
        # Bottom 20% most dissimilar creators (at least 3 options where available)
        low_k = max(3, min(n - 1, int(round(0.20 * n))))
        for i, cid in enumerate(self.creator_ids):
            order = np.argsort(sim[i])
            picks = [self.creator_ids[j] for j in order[:low_k] if j != i]
            self.donor_candidates[cid] = picks


def _find_two_week_windows(published_at: pd.Series) -> list[tuple[int, int]]:
    """Return (start_idx, end_idx_exclusive) slices spanning <=14 days with >=2 posts."""
    ts_ns = pd.to_datetime(published_at, utc=True).astype("int64").to_numpy()
    span_14d = 14 * 86400 * 1_000_000_000
    n = len(ts_ns)
    windows: list[tuple[int, int]] = []
    for i in range(n - 1):
        end = i + 1
        while end < n and (ts_ns[end] - ts_ns[i]) <= span_14d:
            end += 1
        if end - i >= 2:
            windows.append((i, end))
    return windows


def _apply_sudden_spike(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    out = df.copy()
    windows = _find_two_week_windows(out["published_at"])
    if not windows:
        raise ValueError("Creator has no 2-week window with >=2 posts for sudden_spike tampering.")
    start, end = windows[int(rng.integers(0, len(windows)))]
    out.loc[start : end - 1, "views"] = out.loc[start : end - 1, "views"].astype(float) * 5.0
    if "likes" in out.columns:
        out.loc[start : end - 1, "likes"] = out.loc[start : end - 1, "likes"].astype(float) * 5.0
    if "comments" in out.columns:
        out.loc[start : end - 1, "comments"] = out.loc[start : end - 1, "comments"].astype(float) * 5.0
    return out, {
        "window_start_idx": int(start),
        "window_end_exclusive": int(end),
        "n_posts_spiked": int(end - start),
        "multiplier": 5.0,
        "window_start_ts": str(out["published_at"].iloc[start]),
        "window_end_ts": str(out["published_at"].iloc[end - 1]),
    }


def _apply_missing_history(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    n = len(df)
    del_len = max(2, int(round(n / 3.0)))
    del_len = min(del_len, n - 4)
    # Keep at least 2 posts before and 2 posts after so it is a continuous deleted stretch
    max_start = n - del_len - 2
    min_start = 2
    start = int(rng.integers(min_start, max_start + 1)) if max_start >= min_start else 1
    end = start + del_len

    deleted_slice = df.iloc[start:end]
    gap_days = float(
        (df["published_at"].iloc[end] - df["published_at"].iloc[start - 1]).total_seconds() / 86400.0
    ) if end < n else 0.0

    out = pd.concat([df.iloc[:start], df.iloc[end:]], ignore_index=True)
    return out, {
        "deleted_start_idx": int(start),
        "deleted_end_exclusive": int(end),
        "deleted_post_count": int(len(deleted_slice)),
        "original_post_count": int(n),
        "fraction_deleted": round(len(deleted_slice) / max(n, 1), 4),
        "created_gap_days": round(gap_days, 2),
    }


def _apply_content_drift(
    target_df: pd.DataFrame,
    donor_df: pd.DataFrame,
    donor_id: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict]:
    out = target_df.copy()
    k = min(5, len(out), len(donor_df))
    start_d = int(rng.integers(0, len(donor_df) - k + 1)) if len(donor_df) > k else 0
    donor_slice = donor_df.iloc[start_d : start_d + k].reset_index(drop=True)

    # Replace last k posts' content & outcome metrics, preserving target timestamps & channel_id
    replace_cols = [
        c
        for c in ("title", "tags", "hashtags", "views", "likes", "comments", "duration_seconds")
        if c in out.columns and c in donor_slice.columns
    ]
    target_start = len(out) - k
    for col in replace_cols:
        if out[col].dtype == object:
            vals = list(donor_slice[col].tolist())
            for offset in range(k):
                out.iat[target_start + offset, out.columns.get_loc(col)] = vals[offset]
        else:
            out.loc[target_start : len(out) - 1, col] = donor_slice[col].to_numpy()

    return out, {
        "donor_channel_id": donor_id,
        "replaced_last_k": int(k),
        "donor_slice_start": int(start_d),
    }


def generate_tamper_draw(
    index: TamperIndex,
    seed: int,
    *,
    n_creators: int = N_CREATORS_PER_DRAW,
    n_spike: int = N_SPIKE,
    n_missing: int = N_MISSING,
    n_drift: int = N_DRIFT,
) -> TamperDraw:
    """Deterministically sample 50 creators and tamper 10 (3 spike, 3 missing, 4 drift)."""
    rng = np.random.default_rng(seed)
    pool = index.creator_ids
    if len(pool) < n_creators:
        raise ValueError(f"Need at least {n_creators} creators, found {len(pool)}.")

    chosen = [str(c) for c in rng.choice(pool, size=n_creators, replace=False)]
    # Pick spike targets from spike-eligible creators within the draw
    spike_pool = [c for c in chosen if c in index.spike_eligible]
    if len(spike_pool) < n_spike:
        raise ValueError(f"Draw seed={seed} has only {len(spike_pool)} spike-eligible creators (< {n_spike}).")
    spike_ids = [str(c) for c in rng.choice(spike_pool, size=n_spike, replace=False)]
    remaining = [c for c in chosen if c not in spike_ids]

    missing_ids = [str(c) for c in rng.choice(remaining, size=n_missing, replace=False)]
    remaining2 = [c for c in remaining if c not in missing_ids]

    drift_ids = [str(c) for c in rng.choice(remaining2, size=n_drift, replace=False)]

    histories: dict[str, pd.DataFrame] = {}
    labels: dict[str, TamperType | None] = {}
    details: dict[str, dict] = {}

    spike_set = set(spike_ids)
    missing_set = set(missing_ids)
    drift_set = set(drift_ids)

    for cid in chosen:
        orig_df = index.histories[cid]
        if cid in spike_set:
            t_df, meta = _apply_sudden_spike(orig_df, rng)
            histories[cid] = t_df
            labels[cid] = "sudden_spike"
            details[cid] = meta
        elif cid in missing_set:
            t_df, meta = _apply_missing_history(orig_df, rng)
            histories[cid] = t_df
            labels[cid] = "missing_history"
            details[cid] = meta
        elif cid in drift_set:
            donors = index.donor_candidates.get(cid) or [x for x in pool if x != cid]
            donor_id = str(donors[int(rng.integers(0, len(donors)))])
            t_df, meta = _apply_content_drift(orig_df, index.histories[donor_id], donor_id, rng)
            histories[cid] = t_df
            labels[cid] = "content_drift"
            details[cid] = meta
        else:
            histories[cid] = orig_df
            labels[cid] = None
            details[cid] = {}

    return TamperDraw(
        seed=int(seed),
        creator_ids=chosen,
        histories=histories,
        labels=labels,
        details=details,
    )
