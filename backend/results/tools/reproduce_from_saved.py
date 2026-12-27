"""Recompute headline final metrics solely from backend/results/saved_predictions/*.csv.

NOTE: This helper script is NOT part of the frozen evaluation or production code.
It was added post-freeze to let anyone verify headline final numbers directly from
the saved prediction CSVs without re-downloading YouTube data or loading ML bundles.

Usage (from repo root OR backend/):
  python backend/results/tools/reproduce_from_saved.py
  python results/tools/reproduce_from_saved.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SAVED_DIR = SCRIPT_DIR.parent / "saved_predictions"


def _bootstrap_creator_ci(
    diff: np.ndarray,
    creator_ids: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> tuple[float, float, float]:
    uniq = np.array(sorted(set(creator_ids)))
    idx_by_c = {c: np.where(creator_ids == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    pt = float(np.mean(diff))
    stats = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idxs = np.concatenate([idx_by_c[c] for c in picked])
        stats[b] = float(np.mean(diff[idxs]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return pt, float(lo), float(hi)


def _eval_ii(csv_path: Path, label: str) -> None:
    df = pd.read_csv(csv_path)
    print(f"\n=== Influencer Intel: {label} ({csv_path.name}) ===")
    print(f"{'split':<8} {'n_rows':>6} {'n_cr':>5} {'mae':>8} {'base_mae':>9} {'imp (95% CI, 1000 resamp)':>31} {'cov80':>7} {'width':>7} {'base_w':>7}")
    for split in ("seen", "unseen"):
        sub = df[df["split"] == split]
        yt = sub["y_true"].to_numpy(dtype=float)
        lo = sub["low"].to_numpy(dtype=float)
        mid = sub["mid"].to_numpy(dtype=float)
        hi = sub["high"].to_numpy(dtype=float)
        bl = sub["baseline_low"].to_numpy(dtype=float)
        bh = sub["baseline_high"].to_numpy(dtype=float)
        cids = sub["channel_id"].astype(str).to_numpy()

        ae_m = np.abs(yt - mid)
        ae_b = np.abs(yt)
        pt, ci_lo, ci_hi = _bootstrap_creator_ci(ae_b - ae_m, cids, n_resamples=1000, seed=2027)
        cov = 100.0 * float(np.mean((yt >= lo) & (yt <= hi)))
        width = float(np.mean(hi - lo))
        base_w = float(np.mean(bh - bl))
        print(
            f"{split:<8} {len(sub):>6} {sub['channel_id'].nunique():>5} "
            f"{np.mean(ae_m):>8.5f} {np.mean(ae_b):>9.5f} "
            f"{pt:>+8.5f} [{ci_lo:>+8.5f}, {ci_hi:>+8.5f}] "
            f"{cov:>6.2f}% {width:>7.4f} {base_w:>7.4f}"
        )


def _eval_spending_plan(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    print(f"\n=== Spending Plan Final (5 weeks x 2 briefs = 10 scenarios) ===")
    order = [
        "full",
        "baseline_most_followed",
        "baseline_usual",
        "no_trend_scout",
        "no_influencer_intel",
        "no_auditor",
    ]
    print(f"{'method':<24} {'total_views':>14} {'cost_inr':>12} {'views/1k':>10} {'pub/bought':>11}")
    for m in order:
        sub = df[df["method"] == m]
        if sub.empty:
            continue
        tv = float(sub["realized_views"].sum())
        cost = int(sub["cost_inr"].sum())
        pb = int(sub["posts_bought"].sum())
        pp = int(sub["posts_published"].sum())
        vpk = 1000.0 * tv / max(cost, 1)
        print(f"{m:<24} {tv:>14,.0f} {cost:>12,} {vpk:>10,.2f} {pp:>5}/{pb:<5}")

    # Creator-level bootstrap CIs for (full - comparator)
    full_c = df[df["method"] == "full"].groupby("creator_id")["realized_views"].sum()
    print("\nBootstrap 95% CIs (full - comparator, 1000 resamples over creators):")
    for m in order[1:]:
        comp_c = df[df["method"] == m].groupby("creator_id")["realized_views"].sum()
        all_c = sorted(set(full_c.index) | set(comp_c.index))
        diffs = np.array([float(full_c.get(c, 0.0) - comp_c.get(c, 0.0)) for c in all_c], dtype=float)
        pt_sum = float(np.sum(diffs))
        rng = np.random.default_rng(2027)
        boot = np.array([float(np.sum(rng.choice(diffs, size=len(diffs), replace=True))) for _ in range(1000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  vs {m:<24}: {pt_sum:>+13,.0f} (95% CI [{lo:>+13,.0f}, {hi:>+13,.0f}])")


def _eval_trend_scout(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    print(f"\n=== Trend Scout Final (5 weekly dates, top-10 topics) ===")
    for m in ("ridge", "holt_winters_ets", "lightgbm", "baseline_last_month_fastest"):
        sub = df[df["method"] == m]
        if sub.empty:
            continue
        weekly = sub.groupby("plan_date", sort=True)["is_hit"].sum().astype(int).tolist()
        avg_hits = float(np.mean(weekly))
        print(f"  {m:<28}: avg_hits@10 = {avg_hits:.3f}/10 | weekly = {weekly}")


def _eval_auditor(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    print(f"\n=== Campaign Auditor Held-Out Seeds 9001-9020 (307 creators) ===")
    for m in ("agent", "baseline_largest_jump"):
        sub = df[df["method"] == m]
        if sub.empty:
            continue
        print(
            f"  {m:<24}: total={sub['total_caught'].mean():.3f}/10 | "
            f"sudden_spike={sub['sudden_spike_caught'].mean():.3f}/3 | "
            f"missing_history={sub['missing_history_caught'].mean():.3f}/3 | "
            f"content_drift={sub['content_drift_caught'].mean():.3f}/4"
        )


def main() -> None:
    if not SAVED_DIR.exists():
        print(f"ERROR: saved predictions directory not found: {SAVED_DIR}", file=sys.stderr)
        raise SystemExit(1)

    print("Reproducing HISAB SE final headline metrics from saved_predictions/ ONLY")
    print(f"Directory: {SAVED_DIR}")
    _eval_ii(SAVED_DIR / "influencer_intel_post_final.csv", "POST")
    _eval_ii(SAVED_DIR / "influencer_intel_plan_final.csv", "PLAN")
    _eval_spending_plan(SAVED_DIR / "spending_plan_final_allocations.csv")
    _eval_trend_scout(SAVED_DIR / "trend_scout_final_topk.csv")
    _eval_auditor(SAVED_DIR / "campaign_auditor_heldout_seeds.csv")


if __name__ == "__main__":
    main()
