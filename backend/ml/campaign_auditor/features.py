"""Creator-agnostic anomaly feature extractor for Campaign Auditor.

Captures signals for all three tampering modes without using channel_id, creator name,
or follower/subscriber counts:
1. sudden_spike: robust z-scores of log views, 2-week window median/min lift over
   outside-window baseline, consecutive-pair jump measure.
2. missing_history: longest posting gap vs typical gap, span fraction, gap robust z,
   ratio of largest gap to second-largest gap.
3. content_drift: word + char TF-IDF cosine drift between last 5 titles and earlier
   titles, self-calibrated block-drift z-score against earlier 5-post windows, tag
   Jaccard drift, script shift, and last-5 view/duration shift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

AUDITOR_FEATURE_COLS: list[str] = [
    # Spike / engagement anomalies
    "max_robust_z_log_views",
    "p95_robust_z_log_views",
    "max_2wk_median_log_ratio",
    "max_2wk_min_log_ratio",
    "max_2wk_all_above_3x_count",
    "jump_measure",
    "jump_measure_log",
    "max_3post_median_log_ratio",
    "max_pair_min_robust_z",
    # Missing history / cadence gap anomalies
    "longest_gap_days",
    "median_gap_days",
    "longest_gap_vs_typical",
    "longest_gap_vs_p90",
    "longest_gap_robust_z",
    "longest_gap_span_fraction",
    "top1_to_top2_gap_ratio",
    "top1_to_next5_gap_ratio",
    "gap_cv",
    # Content drift (last 5 posts vs earlier history)
    "topic_drift_word_cosine",
    "topic_drift_char_cosine",
    "topic_drift_self_excess",
    "topic_drift_self_z",
    "topic_drift_prev5_cosine",
    "topic_drift_last5_internal_minus_cross",
    "topic_drift_tag_jaccard",
    "topic_drift_script_diff",
    "topic_drift_title_len_z",
    "last5_vs_earlier_log_views_z",
    "last5_vs_earlier_dur_z",
    "post_count",
]


def _mad(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def _non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    return float(sum(1 for ch in text if ord(ch) > 127) / len(text))


def _token_set_from_rows(df_slice: pd.DataFrame) -> set[str]:
    tokens: set[str] = set()
    for col in ("hashtags", "tags"):
        if col not in df_slice.columns:
            continue
        for val in df_slice[col]:
            if isinstance(val, np.ndarray) and val.ndim == 0:
                val = val.item()
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            if isinstance(val, (list, tuple, np.ndarray)):
                for item in val:
                    s = str(item).strip().lower().lstrip("#")
                    if s:
                        tokens.add(s)
            elif isinstance(val, str) and val.strip():
                for item in val.replace(",", " ").split():
                    s = item.strip().lower().lstrip("#")
                    if s:
                        tokens.add(s)
    return tokens


@dataclass
class AuditorTextEncoder:
    """Word + character TF-IDF vectorizers fitted strictly on seen dev creator titles."""

    word_vec: TfidfVectorizer | None = None
    char_vec: TfidfVectorizer | None = None

    def fit(self, titles: Iterable[str]) -> AuditorTextEncoder:
        docs = [str(t or "") for t in titles]
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=8000,
            stop_words="english",
            sublinear_tf=True,
        )
        self.word_vec.fit(docs)
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_features=8000,
            sublinear_tf=True,
        )
        self.char_vec.fit(docs)
        return self

    def transform_word(self, docs: list[str]):
        if self.word_vec is None:
            raise RuntimeError("AuditorTextEncoder must be fitted first.")
        return self.word_vec.transform(docs)

    def transform_char(self, docs: list[str]):
        if self.char_vec is None:
            raise RuntimeError("AuditorTextEncoder must be fitted first.")
        return self.char_vec.transform(docs)


def _compute_jump_measure(views: np.ndarray) -> tuple[float, float]:
    """Prompt baseline jump measure: max over consecutive pairs of min(v_i, v_{i+1}) / usual."""
    n = len(views)
    if n < 3:
        return 1.0, 0.0
    overall_med = float(np.median(views))
    best_ratio = 0.0
    # Compute ratio against leave-pair-out median (robust when 2 consecutive posts spike!)
    for i in range(n - 1):
        pair_min = min(float(views[i]), float(views[i + 1]))
        if n > 4:
            if i == 0:
                rest = views[2:]
            elif i == n - 2:
                rest = views[:i]
            else:
                rest = np.concatenate([views[:i], views[i + 2 :]])
            usual = float(np.median(rest))
        else:
            usual = overall_med
        ratio = (pair_min + 1.0) / (usual + 1.0)
        if ratio > best_ratio:
            best_ratio = ratio
    return best_ratio, float(math.log(max(best_ratio, 1e-6)))


def extract_creator_audit_features(
    history_df: pd.DataFrame,
    text_encoder: AuditorTextEncoder,
) -> dict[str, float]:
    """Compute creator-agnostic anomaly features from a creator's ordered history."""
    if history_df.empty:
        return {k: 0.0 for k in AUDITOR_FEATURE_COLS}

    work = history_df.copy()
    work["published_at"] = pd.to_datetime(work["published_at"], utc=True)
    sort_cols = ["published_at"]
    if "video_id" in work.columns:
        sort_cols.append("video_id")
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    n = len(work)
    views = work["views"].astype(float).clip(lower=0.0).to_numpy()
    log_v = np.log1p(views)
    med_lv = float(np.median(log_v))
    mad_lv = _mad(log_v)
    scale_lv = max(1.4826 * mad_lv, 0.10)
    z_lv = (log_v - med_lv) / scale_lv

    max_rz = float(np.max(z_lv))
    p95_rz = float(np.quantile(z_lv, 0.95))

    jump_ratio, jump_log = _compute_jump_measure(views)

    max_pair_min_z = 0.0
    if n >= 2:
        pair_mins_z = np.minimum(z_lv[:-1], z_lv[1:])
        max_pair_min_z = float(np.max(pair_mins_z))

    # 2-week sliding window spike stats (exact structure of sudden_spike!)
    ts_ns = work["published_at"].astype("int64").to_numpy()
    span_14d_ns = 14 * 86400 * 1_000_000_000
    max_2wk_med_lr = 0.0
    max_2wk_min_lr = 0.0
    max_2wk_3x_cnt = 0.0
    for i in range(n - 1):
        end = i + 1
        while end < n and (ts_ns[end] - ts_ns[i]) <= span_14d_ns:
            end += 1
        if end - i < 2:
            continue
        win_v = views[i:end]
        if i == 0:
            out_v = views[end:]
        elif end == n:
            out_v = views[:i]
        else:
            out_v = np.concatenate([views[:i], views[end:]])
        if len(out_v) == 0:
            continue
        out_med = float(np.median(out_v))
        w_med_lr = math.log((float(np.median(win_v)) + 1.0) / (out_med + 1.0))
        w_min_lr = math.log((float(np.min(win_v)) + 1.0) / (out_med + 1.0))
        if w_med_lr > max_2wk_med_lr:
            max_2wk_med_lr = w_med_lr
        if w_min_lr > max_2wk_min_lr:
            max_2wk_min_lr = w_min_lr
        if float(np.min(win_v)) >= 3.0 * (out_med + 1.0):
            max_2wk_3x_cnt = max(max_2wk_3x_cnt, float(end - i))

    max_3post_lr = 0.0
    if n >= 5:
        for i in range(n - 2):
            win_v = views[i : i + 3]
            out_v = np.concatenate([views[:i], views[i + 3 :]])
            lr = math.log((float(np.median(win_v)) + 1.0) / (float(np.median(out_v)) + 1.0))
            if lr > max_3post_lr:
                max_3post_lr = lr

    # Gap / missing-history features
    if n >= 2:
        gaps = np.diff(ts_ns) / (86400.0 * 1e9)
        total_span = max(float((ts_ns[-1] - ts_ns[0]) / (86400.0 * 1e9)), 1.0)
        sorted_gaps = np.sort(gaps)[::-1]
        longest_gap = float(sorted_gaps[0])
        second_gap = float(sorted_gaps[1]) if len(sorted_gaps) >= 2 else 1.0
        next5 = sorted_gaps[1:6] if len(sorted_gaps) >= 2 else np.array([1.0])
        median_gap = float(np.median(gaps))
        p90_gap = float(np.quantile(gaps, 0.90))
        mad_gap = _mad(gaps)
        longest_vs_typ = longest_gap / max(median_gap, 1.0)
        longest_vs_p90 = longest_gap / max(p90_gap, 1.0)
        longest_gap_rz = (longest_gap - median_gap) / max(1.4826 * mad_gap, 1.0)
        span_frac = longest_gap / total_span
        top1_top2 = longest_gap / max(second_gap, 1.0)
        top1_next5 = longest_gap / max(float(np.mean(next5)), 1.0)
        gap_cv = float(np.std(gaps) / max(float(np.mean(gaps)), 1e-6))
    else:
        longest_gap = median_gap = longest_vs_typ = longest_vs_p90 = 0.0
        longest_gap_rz = span_frac = top1_top2 = top1_next5 = gap_cv = 0.0

    # Content drift features (last 5 titles vs earlier history)
    k = min(5, max(1, n // 4)) if n >= 6 else 0
    if k >= 2 and "title" in work.columns:
        titles = work["title"].fillna("").astype(str).tolist()
        last_titles = titles[-k:]
        earlier_titles = titles[:-k]
        last_doc = " ".join(last_titles)
        earlier_doc = " ".join(earlier_titles)

        w_last = text_encoder.transform_word([last_doc])
        w_early = text_encoder.transform_word([earlier_doc])
        drift_word = 1.0 - float(cosine_similarity(w_last, w_early)[0, 0])

        c_last = text_encoder.transform_char([last_doc])
        c_early = text_encoder.transform_char([earlier_doc])
        drift_char = 1.0 - float(cosine_similarity(c_last, c_early)[0, 0])

        # Previous 5 vs last 5 local drift
        prev_start = max(0, n - 2 * k)
        prev_doc = " ".join(titles[prev_start:-k])
        w_prev = text_encoder.transform_word([prev_doc])
        drift_prev5 = 1.0 - float(cosine_similarity(w_last, w_prev)[0, 0])

        # Internal cohesion of last 5 vs cross-similarity to earlier titles
        w_last_each = text_encoder.transform_word(last_titles)
        sim_last_to_early = float(np.mean(cosine_similarity(w_last_each, w_early)))
        intra_mat = cosine_similarity(w_last_each)
        if k >= 2:
            tri = intra_mat[np.triu_indices(k, k=1)]
            sim_intra = float(np.mean(tri)) if len(tri) else 0.0
        else:
            sim_intra = 0.0
        internal_minus_cross = sim_intra - sim_last_to_early

        # Self-calibrated block drift against earlier 5-post blocks (uses char TF-IDF for Hindi/English stability)
        earlier_vecs = text_encoder.transform_char(earlier_titles)
        early_drifts: list[float] = []
        n_e = len(earlier_titles)
        step = max(1, (n_e - k) // 8) if n_e > k else 1
        if n_e >= 2 * k:
            total_sum = np.asarray(earlier_vecs.sum(axis=0))
            for s in range(0, n_e - k + 1, step):
                blk = np.asarray(earlier_vecs[s : s + k].sum(axis=0))
                rest = total_sum - blk
                num = float(np.dot(blk.ravel(), rest.ravel()))
                den = float(np.linalg.norm(blk) * np.linalg.norm(rest))
                c_sim = num / den if den > 1e-12 else 0.0
                early_drifts.append(1.0 - c_sim)
        if early_drifts:
            ed_arr = np.asarray(early_drifts, dtype=float)
            ed_med = float(np.median(ed_arr))
            ed_std = max(float(np.std(ed_arr)), 0.05)
            self_excess = drift_char - ed_med
            self_z = (drift_char - ed_med) / ed_std
        else:
            self_excess = 0.0
            self_z = 0.0

        # Tag/hashtag Jaccard drift
        last_tags = _token_set_from_rows(work.iloc[-k:])
        early_tags = _token_set_from_rows(work.iloc[:-k])
        if last_tags or early_tags:
            union_sz = len(last_tags | early_tags)
            tag_drift = 1.0 - (len(last_tags & early_tags) / max(union_sz, 1))
        else:
            tag_drift = 0.0

        # Script / title length shift
        script_diff = abs(_non_ascii_ratio(last_doc) - _non_ascii_ratio(earlier_doc))
        e_lens = np.array([len(t) for t in earlier_titles], dtype=float)
        l_lens = np.array([len(t) for t in last_titles], dtype=float)
        len_z = abs(float(np.median(l_lens)) - float(np.median(e_lens))) / max(1.4826 * _mad(e_lens), 5.0)

        # Outcome (views) & duration shift between last 5 and earlier posts
        e_lv = log_v[:-k]
        l_lv = log_v[-k:]
        lv_z = abs(float(np.median(l_lv)) - float(np.median(e_lv))) / max(1.4826 * _mad(e_lv), 0.15)

        if "duration_seconds" in work.columns:
            dur = np.log1p(work["duration_seconds"].fillna(0.0).astype(float).clip(lower=0.0).to_numpy())
            e_d, l_d = dur[:-k], dur[-k:]
            dur_z = abs(float(np.median(l_d)) - float(np.median(e_d))) / max(1.4826 * _mad(e_d), 0.15)
        else:
            dur_z = 0.0
    else:
        drift_word = drift_char = self_excess = self_z = drift_prev5 = 0.0
        internal_minus_cross = tag_drift = script_diff = len_z = lv_z = dur_z = 0.0

    return {
        "max_robust_z_log_views": float(max_rz),
        "p95_robust_z_log_views": float(p95_rz),
        "max_2wk_median_log_ratio": float(max_2wk_med_lr),
        "max_2wk_min_log_ratio": float(max_2wk_min_lr),
        "max_2wk_all_above_3x_count": float(max_2wk_3x_cnt),
        "jump_measure": float(jump_ratio),
        "jump_measure_log": float(jump_log),
        "max_3post_median_log_ratio": float(max_3post_lr),
        "max_pair_min_robust_z": float(max_pair_min_z),
        "longest_gap_days": float(longest_gap),
        "median_gap_days": float(median_gap),
        "longest_gap_vs_typical": float(longest_vs_typ),
        "longest_gap_vs_p90": float(longest_vs_p90),
        "longest_gap_robust_z": float(longest_gap_rz),
        "longest_gap_span_fraction": float(span_frac),
        "top1_to_top2_gap_ratio": float(top1_top2),
        "top1_to_next5_gap_ratio": float(top1_next5),
        "gap_cv": float(gap_cv),
        "topic_drift_word_cosine": float(drift_word),
        "topic_drift_char_cosine": float(drift_char),
        "topic_drift_self_excess": float(self_excess),
        "topic_drift_self_z": float(self_z),
        "topic_drift_prev5_cosine": float(drift_prev5),
        "topic_drift_last5_internal_minus_cross": float(internal_minus_cross),
        "topic_drift_tag_jaccard": float(tag_drift),
        "topic_drift_script_diff": float(script_diff),
        "topic_drift_title_len_z": float(len_z),
        "last5_vs_earlier_log_views_z": float(lv_z),
        "last5_vs_earlier_dur_z": float(dur_z),
        "post_count": float(n),
    }
