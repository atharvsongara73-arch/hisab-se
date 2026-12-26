"""Shared strict no-leakage feature pipeline for Influencer Intel POST and PLAN models.

Rules enforced:
- Target = log((views + 1) / (usual + 1)), usual = median of latest 10 allowed earlier posts.
- Allowed earlier views: ONLY posts by the same creator with published_at <= pred_date - 7 days.
- Posting-cadence timestamps (days_since_last_post, median_gap, posts_in_28d/90d): ONLY
  timestamps strictly before pred_date (`< pred_date`), never reading views of `< 7d` posts.
- Forbidden features: channel_id, creator names, subscriber_count, follower_count,
  follower_tier, views, likes, comments, collected_at, usual_views, target_log_ratio.
- POST mode adds caption features (length, digits, caps ratio, TF-IDF + SVD) and duration.
- PLAN mode omits caption/future-only text and adds brief-fit TF-IDF similarity against
  the creator's latest 10 allowed earlier titles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from eval.targets import FORBIDDEN_FEATURE_COLS, MIN_MATURITY_LAG_DAYS, USUAL_WINDOW_POSTS

EXTRA_FORBIDDEN: frozenset[str] = frozenset(
    {
        "channel_id",
        "creator_id",
        "creator_name",
        "display_name",
        "handle",
        "video_id",
        "title",
        "tags",
        "hashtags",
        "query_niche",
        "published_at",
    }
)
BANNED_MODEL_COLS: frozenset[str] = FORBIDDEN_FEATURE_COLS | EXTRA_FORBIDDEN

HISTORY_WINDOWS: tuple[int, ...] = (3, 5, 10, 20)

HISTORY_FEATURE_COLS: list[str] = [
    "prior_allowed_count",
    "hist_log_views_med_3",
    "hist_log_views_mean_3",
    "hist_log_views_std_3",
    "hist_log_views_min_3",
    "hist_log_views_max_3",
    "hist_log_views_med_5",
    "hist_log_views_mean_5",
    "hist_log_views_std_5",
    "hist_log_views_min_5",
    "hist_log_views_max_5",
    "hist_log_views_med_10",
    "hist_log_views_mean_10",
    "hist_log_views_std_10",
    "hist_log_views_min_10",
    "hist_log_views_max_10",
    "hist_log_views_med_20",
    "hist_log_views_mean_20",
    "hist_log_views_std_20",
    "hist_log_views_min_20",
    "hist_log_views_max_20",
    "hist_med3_minus_med10",
    "hist_med5_minus_med20",
    "hist_med10_iqr_proxy",
    "hist_trend_slope_10",
    "hist_last_allowed_diff_med10",
    "days_since_last_post",
    "median_posting_gap_days",
    "posts_in_last_28d",
    "posts_in_last_90d",
    "days_since_last_allowed_post",
]

CALENDAR_FEATURE_COLS: list[str] = [
    "post_dow",
    "post_month",
    "post_hour",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]

CAPTION_SCALAR_COLS: list[str] = [
    "caption_len",
    "caption_word_count",
    "caption_digit_count",
    "caption_caps_ratio",
    "caption_has_question",
    "caption_has_excl",
    "hashtag_count",
]

DURATION_FEATURE_COLS: list[str] = [
    "duration_seconds",
    "log_duration_seconds",
]

BRIEF_FIT_COLS: list[str] = [
    "brief_title_tfidf_sim",
    "brief_title_max_sim",
]

# Fixed canonical niche briefs used ONLY for leak-free PLAN-mode training simulation
# (zero words read from future video titles).
CANONICAL_NICHE_BRIEFS: dict[str, str] = {
    "tech_reviews": (
        "smartphone unboxing review laptop camera battery earbuds audio "
        "gadgets benchmark performance india tech price specs"
    ),
    "gaming": (
        "gaming gameplay walkthrough bgmi valorant minecraft gta esports "
        "stream tournament pc mobile fps highlights india"
    ),
}


def assert_intel_features_clean(cols: list[str]) -> None:
    bad = sorted(set(cols) & BANNED_MODEL_COLS)
    if bad:
        raise ValueError(f"Influencer Intel leakage guard triggered! Banned columns: {bad}")


def _extract_caption_text(row_title: str | None, row_hashtags) -> str:
    title = str(row_title or "").strip()
    if isinstance(row_hashtags, (list, tuple, np.ndarray)):
        ht = " ".join(str(x) for x in row_hashtags)
    else:
        ht = ""
    return f"{title} {ht}".strip()


def _linear_slope(x_days: np.ndarray, y_vals: np.ndarray) -> float:
    n = len(y_vals)
    if n < 2:
        return 0.0
    x_c = x_days - np.mean(x_days)
    denom = float(np.dot(x_c, x_c))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(x_c, y_vals - np.mean(y_vals)) / denom)


def _compute_history_stats_for_slice(
    win_log_views: np.ndarray,
    win_days: np.ndarray,
    all_ts_before_pred_ns: np.ndarray,
    pred_ts_ns: int,
    last_allowed_ts_ns: int | None,
    allowed_count: int,
) -> dict[str, float]:
    """Build all leak-free history + cadence features for a single prediction point."""
    rec: dict[str, float] = {
        "prior_allowed_count": float(allowed_count),
    }

    for w in HISTORY_WINDOWS:
        sub = win_log_views[-w:] if len(win_log_views) else np.array([], dtype=float)
        if len(sub) == 0:
            rec[f"hist_log_views_med_{w}"] = np.nan
            rec[f"hist_log_views_mean_{w}"] = np.nan
            rec[f"hist_log_views_std_{w}"] = np.nan
            rec[f"hist_log_views_min_{w}"] = np.nan
            rec[f"hist_log_views_max_{w}"] = np.nan
        else:
            rec[f"hist_log_views_med_{w}"] = float(np.median(sub))
            rec[f"hist_log_views_mean_{w}"] = float(np.mean(sub))
            rec[f"hist_log_views_std_{w}"] = float(np.std(sub, ddof=0)) if len(sub) >= 2 else 0.0
            rec[f"hist_log_views_min_{w}"] = float(np.min(sub))
            rec[f"hist_log_views_max_{w}"] = float(np.max(sub))

    if len(win_log_views) > 0:
        m3 = rec["hist_log_views_med_3"]
        m5 = rec["hist_log_views_med_5"]
        m10 = rec["hist_log_views_med_10"]
        m20 = rec["hist_log_views_med_20"]
        rec["hist_med3_minus_med10"] = m3 - m10
        rec["hist_med5_minus_med20"] = m5 - m20
        sub10 = win_log_views[-10:]
        rec["hist_med10_iqr_proxy"] = float(np.quantile(sub10, 0.75) - np.quantile(sub10, 0.25))
        rec["hist_trend_slope_10"] = _linear_slope(win_days[-10:], sub10)
        rec["hist_last_allowed_diff_med10"] = float(sub10[-1] - m10)
        rec["days_since_last_allowed_post"] = float((pred_ts_ns - last_allowed_ts_ns) / (86400.0 * 1e9))
    else:
        rec["hist_med3_minus_med10"] = np.nan
        rec["hist_med5_minus_med20"] = np.nan
        rec["hist_med10_iqr_proxy"] = np.nan
        rec["hist_trend_slope_10"] = np.nan
        rec["hist_last_allowed_diff_med10"] = np.nan
        rec["days_since_last_allowed_post"] = np.nan

    # Posting cadence strictly uses timestamps < pred_ts_ns (NO view info from <7d posts!)
    if len(all_ts_before_pred_ns) > 0:
        rec["days_since_last_post"] = float(
            (pred_ts_ns - all_ts_before_pred_ns[-1]) / (86400.0 * 1e9)
        )
        if len(all_ts_before_pred_ns) >= 2:
            gaps_days = np.diff(all_ts_before_pred_ns[-21:]) / (86400.0 * 1e9)
            rec["median_posting_gap_days"] = float(np.median(gaps_days))
        else:
            rec["median_posting_gap_days"] = np.nan
        age_days = (pred_ts_ns - all_ts_before_pred_ns) / (86400.0 * 1e9)
        rec["posts_in_last_28d"] = float(np.sum(age_days <= 28.0))
        rec["posts_in_last_90d"] = float(np.sum(age_days <= 90.0))
    else:
        rec["days_since_last_post"] = np.nan
        rec["median_posting_gap_days"] = np.nan
        rec["posts_in_last_28d"] = 0.0
        rec["posts_in_last_90d"] = 0.0

    return rec


def _caption_scalar_features(caption: str) -> dict[str, float]:
    length = len(caption)
    words = caption.split()
    alpha = [ch for ch in caption if ch.isalpha()]
    upper = [ch for ch in alpha if ch.isupper()]
    digits = sum(1 for ch in caption if ch.isdigit())
    hashtags = sum(1 for tok in words if tok.startswith("#"))
    return {
        "caption_len": float(length),
        "caption_word_count": float(len(words)),
        "caption_digit_count": float(digits),
        "caption_caps_ratio": float(len(upper) / max(len(alpha), 1)),
        "caption_has_question": float("?" in caption),
        "caption_has_excl": float("!" in caption),
        "hashtag_count": float(hashtags),
    }


def _calendar_features(ts: pd.Timestamp) -> dict[str, float]:
    dow = float(ts.dayofweek)
    month = float(ts.month)
    hour = float(ts.hour)
    return {
        "post_dow": dow,
        "post_month": month,
        "post_hour": hour,
        "is_weekend": float(dow >= 5.0),
        "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
        "month_sin": math.sin(2.0 * math.pi * (month - 1.0) / 12.0),
        "month_cos": math.cos(2.0 * math.pi * (month - 1.0) / 12.0),
    }


def build_base_feature_frame(
    df: pd.DataFrame,
    *,
    creator_col: str = "channel_id",
    time_col: str = "published_at",
    views_col: str = "views",
    lag_days: int = MIN_MATURITY_LAG_DAYS,
    usual_window: int = USUAL_WINDOW_POSTS,
    max_history_cap: int | None = None,
) -> pd.DataFrame:
    """Compute leak-free history, cadence, calendar, duration, and caption-text base columns.

    `max_history_cap`: optional cap (e.g., 3) used strictly for reporting the
    "unseen creators with only their latest 3 earlier posts" benchmark slice.
    When `max_history_cap` is set, the model's history window sees at most the
    latest `max_history_cap` allowed earlier posts, while `target_log_ratio_10`
    remains anchored to the standard 10-post `usual_views` for fair MAE comparison.
    """
    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], utc=True)
    work["_orig_idx"] = np.arange(len(work))
    sort_cols = [creator_col, time_col]
    if "video_id" in work.columns:
        sort_cols.append("video_id")
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    lag_ns = int(lag_days * 86400 * 1_000_000_000)
    ts_all = work[time_col].astype("int64").to_numpy()
    views_all = work[views_col].astype(float).clip(lower=0.0).to_numpy()
    log_views_all = np.log1p(views_all)
    titles_all = (
        work["title"].fillna("").astype(str).to_numpy()
        if "title" in work.columns
        else np.full(len(work), "", dtype=object)
    )
    hashtags_all = (
        work["hashtags"].to_numpy() if "hashtags" in work.columns else np.full(len(work), None, dtype=object)
    )
    durations_all = (
        work["duration_seconds"].astype(float).clip(lower=0.0).to_numpy()
        if "duration_seconds" in work.columns
        else np.full(len(work), np.nan, dtype=float)
    )

    records: list[dict] = [{} for _ in range(len(work))]
    for _cid, idx_series in work.groupby(creator_col, sort=False).groups.items():
        idxs = np.asarray(idx_series, dtype=np.int64)
        c_ts = ts_all[idxs]
        c_views = views_all[idxs]
        c_log_v = log_views_all[idxs]
        c_titles = titles_all[idxs]

        right = 0
        strict_prev = 0
        for i in range(len(idxs)):
            pred_ts = int(c_ts[i])
            cutoff_ts = pred_ts - lag_ns
            while right < i and c_ts[right] <= cutoff_ts:
                right += 1
            while strict_prev < i and c_ts[strict_prev] < pred_ts:
                strict_prev += 1

            pos = int(idxs[i])
            # Ground-truth usual views (10 allowed earlier posts, exact Phase 1 definition)
            if right > 0:
                u_start = max(0, right - usual_window)
                usual_10 = float(np.median(c_views[u_start:right]))
                target_y = float(np.log((c_views[i] + 1.0) / (usual_10 + 1.0)))
            else:
                usual_10 = np.nan
                target_y = np.nan

            # Feature history window (optionally capped at latest 3 posts for cold-start report)
            feat_win_max = 20 if max_history_cap is None else min(20, max_history_cap)
            f_start = max(0, right - feat_win_max)
            win_lv = c_log_v[f_start:right]
            win_days = (c_ts[f_start:right] - pred_ts) / (86400.0 * 1e9)
            last_allowed_ts = int(c_ts[right - 1]) if right > 0 else None

            cadence_start = max(0, strict_prev - 100)
            ts_before = c_ts[cadence_start:strict_prev]
            if max_history_cap is not None and len(ts_before) > max_history_cap:
                ts_before = ts_before[-max_history_cap:]

            hist_feats = _compute_history_stats_for_slice(
                win_log_views=win_lv,
                win_days=win_days,
                all_ts_before_pred_ns=ts_before,
                pred_ts_ns=pred_ts,
                last_allowed_ts_ns=last_allowed_ts,
                allowed_count=right if max_history_cap is None else min(right, max_history_cap),
            )

            # Recent allowed titles strictly for PLAN brief-fit simulation
            t_cap = 10 if max_history_cap is None else min(10, max_history_cap)
            t_start = max(0, right - t_cap)
            recent_titles = [str(t) for t in c_titles[t_start:right] if str(t).strip()]

            cap_text = _extract_caption_text(titles_all[pos], hashtags_all[pos])
            cap_feats = _caption_scalar_features(cap_text)
            cal_feats = _calendar_features(work[time_col].iloc[pos])

            dur = float(durations_all[pos])
            dur_feats = {
                "duration_seconds": dur if math.isfinite(dur) else np.nan,
                "log_duration_seconds": float(np.log1p(dur)) if math.isfinite(dur) and dur >= 0 else np.nan,
            }

            row_rec: dict = {
                "usual_views": usual_10,
                "target_log_ratio": target_y,
                "raw_prior_allowed_count": right,
                "_caption_text": cap_text,
                "_recent_titles": recent_titles,
            }
            row_rec.update(hist_feats)
            row_rec.update(cal_feats)
            row_rec.update(cap_feats)
            row_rec.update(dur_feats)
            records[pos] = row_rec

    feat_df = pd.DataFrame(records, index=work.index)
    overlap_cols = [c for c in feat_df.columns if c in work.columns]
    if overlap_cols:
        work = work.drop(columns=overlap_cols)
    combined = pd.concat([work, feat_df], axis=1)
    if not combined.columns.is_unique:
        dups = combined.columns[combined.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns generated in build_base_feature_frame: {dups}")
    combined = (
        combined.sort_values("_orig_idx", kind="mergesort")
        .drop(columns=["_orig_idx"])
        .reset_index(drop=True)
    )
    return combined


@dataclass
class CaptionTextEncoder:
    """Train-fitted TF-IDF + TruncatedSVD encoder for POST-mode caption text."""

    n_components: int = 16
    max_features: int = 4000
    vectorizer: TfidfVectorizer | None = None
    svd: TruncatedSVD | None = None
    col_names: list[str] | None = None

    def fit_transform(self, texts: pd.Series) -> pd.DataFrame:
        clean = texts.fillna("").astype(str).tolist()
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=self.max_features,
            stop_words="english",
            sublinear_tf=True,
        )
        tfidf = self.vectorizer.fit_transform(clean)
        actual_k = max(1, min(self.n_components, tfidf.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=actual_k, random_state=2027)
        mat = self.svd.fit_transform(tfidf)
        self.col_names = [f"caption_svd_{i}" for i in range(actual_k)]
        return pd.DataFrame(mat, columns=self.col_names, index=texts.index)

    def transform(self, texts: pd.Series) -> pd.DataFrame:
        if self.vectorizer is None or self.svd is None or self.col_names is None:
            raise RuntimeError("CaptionTextEncoder must be fitted before transform().")
        clean = texts.fillna("").astype(str).tolist()
        tfidf = self.vectorizer.transform(clean)
        mat = self.svd.transform(tfidf)
        return pd.DataFrame(mat, columns=self.col_names, index=texts.index)


@dataclass
class BriefFitEncoder:
    """Train-fitted TF-IDF vectorizer measuring brief similarity to creator's last 10 allowed titles."""

    max_features: int = 4000
    vectorizer: TfidfVectorizer | None = None

    def fit(self, title_lists: pd.Series) -> BriefFitEncoder:
        docs = [" ".join(tl) if isinstance(tl, list) else "" for tl in title_lists]
        docs.extend(CANONICAL_NICHE_BRIEFS.values())
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=self.max_features,
            stop_words="english",
            sublinear_tf=True,
        )
        self.vectorizer.fit(docs)
        return self

    def transform_pairs(
        self,
        title_lists: list[list[str]],
        brief_texts: list[str],
        index: pd.Index,
    ) -> pd.DataFrame:
        if self.vectorizer is None:
            raise RuntimeError("BriefFitEncoder must be fitted before transform_pairs().")
        n = len(title_lists)
        sims = np.zeros(n, dtype=float)
        max_sims = np.zeros(n, dtype=float)
        if n == 0:
            return pd.DataFrame(
                {"brief_title_tfidf_sim": sims, "brief_title_max_sim": max_sims},
                index=index,
            )

        # Deduplicate briefs so canonical niche briefs are transformed only once
        unique_briefs: list[str] = []
        brief_idx_map: dict[str, int] = {}
        row_brief_idx = np.full(n, -1, dtype=np.int64)
        for i, b in enumerate(brief_texts):
            if not b:
                continue
            if b not in brief_idx_map:
                brief_idx_map[b] = len(unique_briefs)
                unique_briefs.append(b)
            row_brief_idx[i] = brief_idx_map[b]

        if not unique_briefs:
            return pd.DataFrame(
                {"brief_title_tfidf_sim": sims, "brief_title_max_sim": max_sims},
                index=index,
            )

        b_mat = self.vectorizer.transform(unique_briefs)  # L2-normalized rows
        joined_docs = [" ".join(tl) if tl else "" for tl in title_lists]
        j_mat = self.vectorizer.transform(joined_docs)    # L2-normalized rows

        # Joined similarity via fast sparse row-dot against matching brief row
        for bi in range(len(unique_briefs)):
            rows = np.where(row_brief_idx == bi)[0]
            if len(rows) == 0:
                continue
            sims[rows] = np.asarray(j_mat[rows].multiply(b_mat[bi]).sum(axis=1)).ravel()

        # Max per-title similarity via single batched transform of all recent titles
        flat_titles: list[str] = []
        flat_b_idx: list[int] = []
        slices: list[tuple[int, int, int]] = []
        cursor = 0
        for i, tl in enumerate(title_lists):
            bi = int(row_brief_idx[i])
            if bi < 0 or not tl:
                continue
            slices.append((i, cursor, cursor + len(tl)))
            flat_titles.extend(tl)
            flat_b_idx.extend([bi] * len(tl))
            cursor += len(tl)

        if flat_titles:
            t_mat = self.vectorizer.transform(flat_titles)
            flat_b_arr = np.asarray(flat_b_idx, dtype=np.int64)
            dots = np.zeros(len(flat_titles), dtype=float)
            for bi in range(len(unique_briefs)):
                pos = np.where(flat_b_arr == bi)[0]
                if len(pos) == 0:
                    continue
                dots[pos] = np.asarray(t_mat[pos].multiply(b_mat[bi]).sum(axis=1)).ravel()
            for row_i, s, e in slices:
                max_sims[row_i] = float(np.max(dots[s:e]))

        return pd.DataFrame(
            {"brief_title_tfidf_sim": sims, "brief_title_max_sim": max_sims},
            index=index,
        )


def simulate_plan_briefs(df: pd.DataFrame, *, seed: int = 2027) -> list[str]:
    """Generate leak-free training/eval brief strings strictly from static niche labels.

    Pairs ~70% of rows with their channel's canonical niche brief and ~30% with the
    cross-niche brief so brief-fit features have real signal without leaking target titles.
    """
    rng = np.random.default_rng(seed)
    niches = (
        df["query_niche"].fillna("tech_reviews").astype(str).tolist()
        if "query_niche" in df.columns
        else ["tech_reviews"] * len(df)
    )
    out: list[str] = []
    keys = list(CANONICAL_NICHE_BRIEFS.keys())
    for niche in niches:
        matched = niche if niche in CANONICAL_NICHE_BRIEFS else keys[0]
        other = [k for k in keys if k != matched][0]
        chosen = matched if rng.random() < 0.70 else other
        out.append(CANONICAL_NICHE_BRIEFS[chosen])
    return out


def assemble_model_matrix(
    base_df: pd.DataFrame,
    *,
    mode: Literal["post", "plan"],
    caption_encoder: CaptionTextEncoder | None = None,
    brief_encoder: BriefFitEncoder | None = None,
    brief_texts: list[str] | None = None,
    fit_encoders: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Assemble final POST or PLAN feature matrix and assert zero banned columns."""
    if mode == "post":
        base_cols = HISTORY_FEATURE_COLS + CALENDAR_FEATURE_COLS + CAPTION_SCALAR_COLS + DURATION_FEATURE_COLS
        parts = [base_df[base_cols].astype(float)]
        if caption_encoder is not None:
            svd_df = (
                caption_encoder.fit_transform(base_df["_caption_text"])
                if fit_encoders
                else caption_encoder.transform(base_df["_caption_text"])
            )
            parts.append(svd_df)
        X = pd.concat(parts, axis=1)
    elif mode == "plan":
        # PLAN mode excludes caption text & caption scalars; adds brief-fit TF-IDF similarity
        base_cols = HISTORY_FEATURE_COLS + CALENDAR_FEATURE_COLS
        parts = [base_df[base_cols].astype(float)]
        if brief_encoder is not None:
            if fit_encoders:
                brief_encoder.fit(base_df["_recent_titles"])
            briefs = brief_texts if brief_texts is not None else simulate_plan_briefs(base_df)
            bf_df = brief_encoder.transform_pairs(
                base_df["_recent_titles"].tolist(), briefs, base_df.index
            )
            parts.append(bf_df)
        X = pd.concat(parts, axis=1)
    else:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'post' or 'plan'.")

    cols = list(X.columns)
    assert_intel_features_clean(cols)
    return X, cols
