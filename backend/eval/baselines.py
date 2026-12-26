"""Phase 1 benchmark baselines: Usual-Result Baseline and Most-Followed Baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.config import Settings, get_settings
from app.core.pricing import get_cost_per_post_inr, is_mega_creator
from eval.metrics import bootstrap_creator_ci, interval_coverage, interval_width, mae


@dataclass(frozen=True)
class UsualResultInterval:
    """Empirical 10th-90th percentile interval around 0 fitted strictly on train targets."""

    low: float
    mid: float
    high: float


class UsualResultBaseline:
    """Usual-result baseline predicting 0 in log((views+1)/(usual+1)) space (i.e., `usual` views).

    Its 80% uncertainty baseline uses the empirical 10th and 90th percentiles of `train`
    log-ratio targets — no tuning or test information is ever touched.
    """

    def __init__(self, low_q: float = 0.10, high_q: float = 0.90) -> None:
        self.low_q = low_q
        self.high_q = high_q
        self.interval: UsualResultInterval | None = None

    def fit(self, train_df: pd.DataFrame, target_col: str = "target_log_ratio") -> UsualResultBaseline:
        y_train = train_df[target_col].to_numpy(dtype=float)
        valid = y_train[np.isfinite(y_train)]
        if len(valid) == 0:
            raise ValueError("Cannot fit UsualResultBaseline with zero valid train targets.")
        self.interval = UsualResultInterval(
            low=float(np.quantile(valid, self.low_q)),
            mid=0.0,
            high=float(np.quantile(valid, self.high_q)),
        )
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.interval is None:
            raise RuntimeError("Call fit(train_df) before predict().")
        n = len(df)
        out = pd.DataFrame(
            {
                "y_pred_mid": np.zeros(n, dtype=float),
                "y_pred_low": np.full(n, self.interval.low, dtype=float),
                "y_pred_high": np.full(n, self.interval.high, dtype=float),
            },
            index=df.index,
        )
        if "usual_views" in df.columns:
            usual = df["usual_views"].to_numpy(dtype=float)
            out["views_pred_mid"] = np.maximum(0.0, usual)
            out["views_pred_low"] = np.maximum(0.0, np.exp(self.interval.low) * (usual + 1.0) - 1.0)
            out["views_pred_high"] = np.maximum(0.0, np.exp(self.interval.high) * (usual + 1.0) - 1.0)
        return out

    def evaluate(
        self,
        df: pd.DataFrame,
        *,
        target_col: str = "target_log_ratio",
        creator_col: str = "channel_id",
        n_resamples: int = 1000,
        seed: int = 2027,
    ) -> dict:
        valid_df = df[np.isfinite(df[target_col].to_numpy(dtype=float))].copy()
        if valid_df.empty:
            return {"n_rows": 0, "n_creators": 0, "error": "no_valid_target_rows"}
        preds = self.predict(valid_df)
        eval_df = valid_df[[creator_col, target_col]].copy()
        eval_df["y_pred_mid"] = preds["y_pred_mid"].to_numpy()
        eval_df["y_pred_low"] = preds["y_pred_low"].to_numpy()
        eval_df["y_pred_high"] = preds["y_pred_high"].to_numpy()

        mae_ci = bootstrap_creator_ci(
            eval_df,
            lambda sub: mae(sub[target_col], sub["y_pred_mid"]),
            creator_col=creator_col,
            n_resamples=n_resamples,
            seed=seed,
        )
        cov_ci = bootstrap_creator_ci(
            eval_df,
            lambda sub: interval_coverage(sub[target_col], sub["y_pred_low"], sub["y_pred_high"]),
            creator_col=creator_col,
            n_resamples=n_resamples,
            seed=seed + 1,
        )
        widths = interval_width(eval_df["y_pred_low"], eval_df["y_pred_high"])
        return {
            "n_rows": int(len(eval_df)),
            "n_creators": int(eval_df[creator_col].nunique()),
            "mae_log_ratio": mae_ci.to_dict(),
            "coverage_80_p10_p90": cov_ci.to_dict(),
            "width_log_ratio": {
                "mean_width": round(widths["mean_width"], 5),
                "median_width": round(widths["median_width"], 5),
            },
            "interval_bounds_log_ratio": {
                "low_q10": round(self.interval.low, 5),
                "mid": 0.0,
                "high_q90": round(self.interval.high, 5),
            },
        }


class MostFollowedBaseline:
    """Offline heuristic benchmark: greedily picks highest-subscriber creators under config limits.

    NOTE: Uses snapshot `subscriber_count` ONLY as a naive campaign-selection baseline for
    benchmarking against Influencer Intel + OR-Tools. It is NEVER used as an ML feature.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def select_portfolio(
        self,
        creators_df: pd.DataFrame,
        *,
        creator_col: str = "channel_id",
        follower_col: str = "subscriber_count",
    ) -> dict:
        s = self.settings
        budget = s.fixed_budget_inr
        max_per_creator = s.max_spend_per_creator_inr
        max_posts = s.max_posts_per_creator
        max_mega = s.max_mega_creators
        min_creators = s.min_creators
        mega_thresh = s.mega_creator_threshold

        unique_creators = (
            creators_df[[creator_col, follower_col]]
            .drop_duplicates(subset=[creator_col])
            .sort_values([follower_col, creator_col], ascending=[False, True])
        )

        # First reserve enough non-mega capacity to stay feasible for min_creators
        allocations: list[dict] = []
        remaining = budget
        mega_used = 0

        for row in unique_creators.to_dict(orient="records"):
            cid = str(row[creator_col])
            subs = int(row[follower_col])
            cost = get_cost_per_post_inr(subs)
            is_mega = is_mega_creator(subs, mega_thresh)

            if cost > max_per_creator or cost > remaining:
                continue
            if is_mega and mega_used >= max_mega:
                continue

            # Assign up to max_posts while respecting 35% cap and remaining budget
            max_by_cap = max_per_creator // cost
            max_by_rem = remaining // cost
            posts = min(max_posts, max_by_cap, max_by_rem)
            if posts <= 0:
                continue

            # If fewer than min_creators selected and assigning >1 post blocks reaching min_creators,
            # take 1 post first on greedy pass
            if len(allocations) + 1 < min_creators and posts > 1:
                posts = 1

            spend = posts * cost
            allocations.append(
                {
                    "creator_id": cid,
                    "subscriber_count_snapshot": subs,
                    "unit_cost_inr": cost,
                    "posts": int(posts),
                    "total_cost_inr": int(spend),
                    "is_mega": is_mega,
                }
            )
            remaining -= spend
            if is_mega:
                mega_used += 1

        total_spend = budget - remaining
        return {
            "strategy": "most_followed_greedy_baseline",
            "budget_inr": budget,
            "total_spend_inr": total_spend,
            "remaining_budget_inr": remaining,
            "selected_creator_count": len(allocations),
            "mega_creator_count": mega_used,
            "meets_min_creators": len(allocations) >= min_creators,
            "allocations": allocations,
        }
