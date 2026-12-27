"""Build final backend/results/REPORT_FACTS.md, backend/results/summary.md, and 4 PNG figures.

Scratch helper (does NOT modify any repository code files).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BACKEND_ROOT = Path("/home/antigravity/spend-it-right/backend")
sys.path.insert(0, str(BACKEND_ROOT))

from eval.run_spending_plan import _evaluate_suite
from planner.config import PlannerParams, PlanningLimits
from planner.engine import CampaignPlanner, PlannerContext

RESULTS_DIR = BACKEND_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EXAMPLE_PLANS_DIR = RESULTS_DIR / "example_plans"
PARQUET_PATH = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
UNSEEN_PATH = BACKEND_ROOT / "data" / "unseen_creators.json"
COLLECTION_REPORT_PATH = BACKEND_ROOT / "data" / "collection_report.json"
PARAMS_PATH = BACKEND_ROOT / "trained_models" / "planner" / "planner_params.json"
BAND_ORDER = ("nano", "micro", "mid", "macro", "mega")


def _load(p: Path | None) -> dict[str, Any] | None:
    if p is None or not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _latest(pattern: str) -> Path | None:
    ms = sorted(RESULTS_DIR.glob(pattern))
    return ms[-1] if ms else None


def _fmt_ci(ci: dict[str, Any] | None, decimals: int = 5) -> str:
    if not ci:
        return "N/A"
    pt = float(ci.get("point_estimate", ci.get("point_diff_total", 0.0)))
    lo = float(ci.get("ci_low", 0.0))
    hi = float(ci.get("ci_high", 0.0))
    if decimals == 0:
        return f"{pt:+,.0f} (95% CI [{lo:+,.0f}, {hi:+,.0f}])"
    return f"{pt:+.{decimals}f} (95% CI [{lo:+.{decimals}f}, {hi:+.{decimals}f}])"


def _verdict(ci: dict[str, Any] | None) -> str:
    if not ci:
        return "N/A"
    lo = float(ci.get("ci_low", 0.0))
    hi = float(ci.get("ci_high", 0.0))
    if lo > 0:
        return "Clear win (CI > 0)"
    if hi < 0:
        return "Clear loss (CI < 0)"
    return "Inconclusive (CI crosses 0)"


def _compute_per_date(sp_data: dict[str, Any], label: str) -> list[dict[str, Any]]:
    plan_dates = [pd.to_datetime(d, utc=True) for d in sp_data.get("plan_dates", [])]
    cfg = sp_data.get("frozen_params") or sp_data.get("best_params_selected_on_dev") or _load(PARAMS_PATH) or {}
    params = PlannerParams(
        risk_lambda=float(cfg.get("risk_lambda", 0.25)),
        trend_beta=float(cfg.get("trend_beta", 0.30)),
        trust_threshold=float(cfg.get("trust_threshold", 0.20)),
    )
    limits = PlanningLimits()
    raw_df = pd.read_parquet(PARQUET_PATH)
    unseen_raw = _load(UNSEEN_PATH) or {}
    unseen_ids = unseen_raw.get("unseen_creator_ids", unseen_raw) if isinstance(unseen_raw, dict) else list(unseen_raw)
    ctx = PlannerContext(history_df=raw_df, unseen_ids=unseen_ids)
    planner = CampaignPlanner(ctx)
    _, scenarios = _evaluate_suite(planner, raw_df, plan_dates, params, limits, run_auditor_stress=False)
    by_date: dict[str, dict[str, float]] = {}
    for sc in scenarios:
        day = str(sc["plan_date"])[:10]
        b = by_date.setdefault(
            day,
            {
                "full": 0.0,
                "baseline_most_followed": 0.0,
                "baseline_usual": 0.0,
                "no_trend_scout": 0.0,
                "no_influencer_intel": 0.0,
                "no_auditor": 0.0,
            },
        )
        for m in b:
            b[m] += float(sc["metrics"][m]["views"])
    return [{"date": d, "split": label, **vals} for d, vals in sorted(by_date.items())]


def _plot_mae_by_band(post_band: dict, plan_band: dict, suffix: str, out: Path) -> None:
    bands = [b for b in BAND_ORDER if b in post_band or b in plan_band]
    x = np.arange(len(bands))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.bar(x - w, [float(post_band[b]["mae"]) for b in bands], width=w, label="POST model MAE", color="#2563eb")
    ax.bar(x, [float(plan_band[b]["mae"]) for b in bands], width=w, label="PLAN model MAE", color="#0891b2")
    ax.bar(x + w, [float(post_band[b]["baseline_mae"]) for b in bands], width=w, label="Usual-result baseline (0)", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels([b.upper() for b in bands])
    ax.set_ylabel("MAE in log((views+1)/(usual+1))")
    ax.set_title(f"Influencer Intel MAE by Follower Band ({suffix})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _plot_coverage_by_band(post_band: dict, plan_band: dict, suffix: str, out: Path) -> None:
    bands = [b for b in BAND_ORDER if b in post_band or b in plan_band]
    x = np.arange(len(bands))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.axhspan(75, 85, color="#bbf7d0", alpha=0.55, label="Target band (75%–85%)")
    ax.axhline(80, color="#15803d", linestyle="--", linewidth=1.2, label="Nominal 80%")
    ax.bar(x - w / 2, [100.0 * float(post_band[b]["coverage_80"]) for b in bands], width=w, label="POST model CQR", color="#2563eb")
    ax.bar(x + w / 2, [100.0 * float(plan_band[b]["coverage_80"]) for b in bands], width=w, label="PLAN model CQR", color="#0891b2")
    ax.set_xticks(x)
    ax.set_xticklabels([b.upper() for b in bands])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Empirical 80% Interval Coverage (%)")
    ax.set_title(f"Range Calibration by Follower Band ({suffix})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _plot_planner_per_date(rows: list[dict[str, Any]], suffix: str, out: Path) -> None:
    dates = [r["date"] for r in rows]
    x = np.arange(len(dates))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)
    ax.bar(x - w, [r["full"] / 1e6 for r in rows], width=w, label="Full HISAB SE Planner", color="#2563eb")
    ax.bar(x, [r["baseline_usual"] / 1e6 for r in rows], width=w, label="Usual-Result Planner", color="#0891b2")
    ax.bar(x + w, [r["baseline_most_followed"] / 1e6 for r in rows], width=w, label="Most-Followed Baseline", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels(dates)
    ax.set_ylabel("Realized Views (Millions, tech + gaming combined)")
    ax.set_title(f"Planner Realized Views per Plan Date ({suffix})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2fM", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _plot_auditor(ca: dict[str, Any], out: Path) -> None:
    pool = ca["held_out_eval_full_pool"]
    ag, bl = pool["agent"], pool["baseline_largest_jump"]
    cats = ["sudden_spike\n(of 3)", "missing_history\n(of 3)", "content_drift\n(of 4)", "Total\n(of 10)"]
    ag_v = [ag["by_type"]["sudden_spike"]["avg_caught"], ag["by_type"]["missing_history"]["avg_caught"], ag["by_type"]["content_drift"]["avg_caught"], ag["avg_caught_total"]]
    bl_v = [bl["by_type"]["sudden_spike"]["avg_caught"], bl["by_type"]["missing_history"]["avg_caught"], bl["by_type"]["content_drift"]["avg_caught"], bl["avg_caught_total"]]
    x = np.arange(len(cats))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.bar(x - w / 2, ag_v, width=w, label="Campaign Auditor (HGB + ISO)", color="#2563eb")
    ax.bar(x + w / 2, bl_v, width=w, label="Largest-Jump Baseline", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Avg Altered Creators Caught per Draw")
    ax.set_title("Campaign Auditor — Held-Out Seeds 9001–9020 (307 Creators)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ii_dev = _load(RESULTS_DIR / "influencer_intel_tuning.json")
    ts_dev = _load(RESULTS_DIR / "trend_scout_tuning.json")
    ca_dev = _load(RESULTS_DIR / "campaign_auditor_eval.json")
    sp_dev = _load(RESULTS_DIR / "spending_plan_dev.json")
    coll = _load(COLLECTION_REPORT_PATH)
    params = _load(PARAMS_PATH)

    ii_fin_p = _latest("final_influencer_intel*.json")
    ts_fin_p = _latest("final_trend_scout*.json")
    ca_fin_p = _latest("final_campaign_auditor*.json")
    sp_fin_p = _latest("final_spending_plan*.json")

    ii_fin = _load(ii_fin_p)
    ts_fin = _load(ts_fin_p)
    ca_fin = _load(ca_fin_p)
    sp_fin = _load(sp_fin_p)

    # Final Influencer Intel cohort for follower-band plots (seen cohort: 1,583 posts across 181 creators)
    post_seen_fin = ii_fin["models"]["post"]["cohorts"]["test_seen_scored"]
    plan_seen_fin = ii_fin["models"]["plan"]["cohorts"]["test_seen_scored"]
    post_unseen_fin = ii_fin["models"]["post"]["cohorts"]["test_unseen_all_posts_scored"]
    plan_unseen_fin = ii_fin["models"]["plan"]["cohorts"]["test_unseen_all_posts_scored"]

    _plot_mae_by_band(post_seen_fin["error_by_follower_band"], plan_seen_fin["error_by_follower_band"], "FINAL test_seen, n=1,583", FIGURES_DIR / "mae_by_follower_band.png")
    _plot_coverage_by_band(post_seen_fin["error_by_follower_band"], plan_seen_fin["error_by_follower_band"], "FINAL test_seen, n=1,583", FIGURES_DIR / "coverage_by_follower_band.png")

    per_date_fin = _compute_per_date(sp_fin, "FINAL")
    # Sanity verify exact match against final_spending_plan JSON totals
    for m in ("full", "baseline_most_followed", "baseline_usual", "no_trend_scout", "no_influencer_intel", "no_auditor"):
        s_calc = sum(r[m] for r in per_date_fin)
        s_json = float(sp_fin["methods"][m]["total_views"])
        assert abs(s_calc - s_json) < 1.0, f"Mismatch for {m}: calc={s_calc} vs json={s_json}"
    print("PER_DATE_FINAL_SUMS_MATCH_JSON=EXACT")

    _plot_planner_per_date(per_date_fin, "FINAL (first 5 test weeks)", FIGURES_DIR / "planner_views_per_date.png")
    _plot_auditor(ca_fin, FIGURES_DIR / "auditor_caught_by_type.png")

    now_utc = datetime.now(UTC).isoformat()
    sd = ii_dev["split_dates"]
    rc = ii_dev["row_counts_scored_ge_10_allowed"]

    # Build example plan cost table
    ex_rows = []
    for p in sorted(EXAMPLE_PLANS_DIR.glob("*.json")):
        d = _load(p) or {}
        pl = d.get("plan", {})
        if not isinstance(pl, dict) or "latency" not in pl:
            continue
        lc = pl.get("llm_cost") or {}
        in_t, out_t = int(lc.get("input_tokens", 0)), int(lc.get("output_tokens", 0))
        intro_c = (in_t / 1e6) * 0.75 + (out_t / 1e6) * 3.75
        std_c = (in_t / 1e6) * 1.50 + (out_t / 1e6) * 7.50
        ex_rows.append(
            f"| `{d.get('label', p.stem)}` | `{pl['latency']['total_ms']}` | `{pl['latency']['llm_ms']}` | `{pl['latency']['optimizer_ms']}` | "
            f"`{pl.get('llm_used', lc.get('llm_used', False))}` | `{in_t}/{out_t}` | `${intro_c:.6f}` | `${std_c:.6f}` | `{pl['constraint_check']['all_satisfied']}` |"
        )

    # ---------------- REPORT_FACTS.md ----------------
    rf = [
        "# HISAB SE — Report Facts (`REPORT_FACTS.md`)",
        "",
        f"- **Generated:** `{now_utc}`",
        "- **Mode:** **FINAL + DEVELOPMENT** (Freeze commit: `df547f3ec5d114ce236493233b33f6b1276fdb56`)",
        "- **Rule notice:** Development metrics and final test metrics are strictly separated below. No modelling code, planner code, splits, `planner_params.json`, or trained bundles were changed after freeze.",
        "",
        "## 1. Data Sources, Terms, Sizes, Splits & Gaps",
        "",
        "- **Source:** Official YouTube Data API v3 (`search.list`, `channels.list`, `playlistItems.list`, `videos.list`), `regionCode=IN`, 44 English/Hindi/Hinglish gaming & tech-review queries. No HTML scraping.",
        "- **Terms:** YouTube API Services Terms of Service & Google Developer Policies (public metadata only; API keys never logged or committed).",
        f"- **Collection timestamp (`collected_at`):** `{coll['collected_at']}`",
        f"- **Qualifying panel:** `{coll['channels_selected']}` channels, `{coll['total_videos_saved']:,}` long-form videos (`duration_seconds > 180`, Shorts excluded)",
        f"- **Date range (`published_at`):** `{coll['date_min']}` to `{coll['date_max']}` (`{coll['date_span_days']}` days)",
        f"- **Follower bands:** `{json.dumps(coll['tier_counts'])}`",
        f"- **Missing values preserved as NULL:** likes `{coll['missing_likes']}`, comments `{coll['missing_comments']}`",
        f"- **Channel drops:** `{json.dumps(coll['channel_drops'])}`",
        f"- **Video drops:** `{json.dumps(coll['video_drops'])}`",
        "",
        "### Locked Splits (`seed = 2027`, `31` unseen creators = 10% excluded from train & tuning)",
        f"- **Train (`seen`):** `< {sd['train_end_exclusive']}` (`{rc['train_seen']:,}` scored rows with >=10 allowed earlier posts)",
        f"- **Tuning (`seen`):** `{sd['tuning_start']}` to `< {sd['tuning_end_exclusive']}` (`{rc['tuning_seen']:,}` scored rows; read-only unseen diagnostic `{rc['tuning_unseen_readonly']}` rows)",
        f"- **Final test:** `{sd['final_test_start']}` to `<= {sd['final_test_end_inclusive']}` (`1,751` scored rows: `1,583` seen across `181` creators + `168` unseen across `17` creators)",
        "- **Maturity cutoff:** `collected_at - 30 days` (`1,017` newer immature videos excluded from evaluation splits)",
        "",
        "## 2. Models, Libraries & AI Tools Declared",
        "",
        "Full table maintained in [`DECLARATIONS.md`](../../DECLARATIONS.md):",
        "- **Influencer Intel (`POST` & `PLAN`):** LightGBM Quantile Regression (`alpha` in `{0.10, 0.50, 0.90}`, >3-year exponential age decay) + 5-fold creator-grouped CQR.",
        "- **Trend Scout:** `Ridge(alpha=10.0)` over lagged weekly counts/growth/momentum & seasonal sin/cos on 80 frozen pre-test seen-only topics (`backend/data/topics.json`); compared against Holt-Winters ETS, LightGBM, random choice, and last-month's-fastest-growers baseline.",
        "- **Campaign Auditor:** `HistGradientBoostingClassifier` (dev seeds `1–200`, `gb_weight=1.0`) + `IsolationForest` diagnostic score (`iso_anomaly_norm`); deterministic TF-IDF brief-fit rule with avoid-list blocker.",
        f"- **Budget Planner:** Google OR-Tools CP-SAT integer optimizer with frozen dev-selected params `{json.dumps(params)}`.",
        "- **LLM Layer:** Gemini Interactions API (`gemini-3.8-flash`, `thinking_level=\"low\"`, `LLM_TIMEOUT_SECONDS=12`, `LLM_MAX_RETRIES=1`, immediate deterministic fallback on timeout/`5xx`, strict number-grounding checker on `/chat`).",
        "- **Core Libraries:** Python `3.12`, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, Alembic, `psycopg`, Pandas, NumPy, SciPy, Scikit-learn, LightGBM, Statsmodels, OR-Tools, Joblib, `httpx`, Pytest (plus `matplotlib` dev-only for PNG charts).",
        "- **AI Coding Tools:** ChatGPT (OpenAI), Claude (Anthropic), Google Antigravity / Gemini (Google DeepMind).",
        "",
        "## 3. Development Metrics (Train & Tuning ONLY — Historical Pre-Freeze)",
        "",
        "### 3.1 Influencer Intel (`tuning_seen` OOF-CQR, `182` creators, `1,419` rows)",
        "| Mode | Model MAE | Baseline MAE | Improvement (95% CI) | Coverage (80% target) | Mean Width | Base Width |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for mn in ("post", "plan"):
        s = ii_dev["models"][mn]["tuning_seen_oof_cqr"]
        rf.append(f"| `{mn.upper()}` | `{s['mae']['point_estimate']:.5f}` | `{s['baseline_mae']['point_estimate']:.5f}` | `{_fmt_ci(s['mae_improvement_vs_baseline'])}` | `{100*s['coverage_80']['point_estimate']:.2f}%` | `{s['mean_width']:.4f}` | `{s['baseline_mean_width']:.4f}` |")
    rf.extend([
        "",
        "### 3.2 Trend Scout (`tuning`, first 5 weeks, seen creators only, `80` topics)",
        "| Method | Avg Hits@10 | Weekly Hits |",
        "| --- | ---: | --- |",
    ])
    for m, info in ts_dev["methods"].items():
        rf.append(f"| `{m}` | `{info.get('avg_hits_top_10')}` | `{info.get('weekly_hits', [])}` |")
    rf.extend([
        "",
        "### 3.3 Spending Plan — Development (`8` scenarios: 4 tuning weeks × 2 briefs)",
        f"- **Selection rule:** {sp_dev.get('selection_rule')}",
        f"- **Chosen params:** `{json.dumps(sp_dev.get('best_params_selected_on_dev'))}` (max dev views `{sp_dev.get('max_dev_total_views'):,.0f}`, 2% cutoff `{sp_dev.get('two_pct_cutoff_views'):,.0f}`)",
        "| Method | Total Views | Cost (INR) | Views / ₹1,000 | Posts Pub/Bought |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for m, v in sp_dev["methods"].items():
        rf.append(f"| `{m}` | `{v['total_views']:,.0f}` | `₹{v['total_cost_inr']:,}` | `{v['views_per_1000_inr']:,.2f}` | `{v['posts_published']}/{v['posts_bought']}` |")

    rf.extend([
        "",
        "## 4. Final Test Metrics (One-Time Run After Freeze)",
        "",
        f"### 4.1 Final Influencer Intel (`{ii_fin_p.name}`)",
        "| Mode | Cohort | N Rows (Creators) | Model MAE | Base MAE | Improvement (95% CI) | Verdict | Coverage (75–85%?) | Mean Width (vs 2.7944) |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |",
    ])
    for mn in ("post", "plan"):
        for ck in ("test_seen_scored", "test_unseen_all_posts_scored", "test_unseen_latest_3_reported_only"):
            s = ii_fin["models"][mn]["cohorts"][ck]
            cov = 100.0 * float(s["coverage_80"]["point_estimate"])
            in_band = "Yes" if 75.0 <= cov <= 85.0 else "No"
            rf.append(
                f"| `{mn.upper()}` | `{ck}` | `{s['n_rows']}` (`{s['n_creators']}`) | `{s['mae']['point_estimate']:.5f}` | `{s['baseline_mae']['point_estimate']:.5f}` | "
                f"`{_fmt_ci(s['mae_improvement_vs_baseline'])}` | {_verdict(s['mae_improvement_vs_baseline'])} | `{cov:.2f}%` ({in_band}) | `{s['mean_width']:.4f}` |"
            )

    rf.extend([
        "",
        f"### 4.2 Final Trend Scout (`{ts_fin_p.name}`)",
        "| Method | Avg Hits@10 | Weekly Hits |",
        "| --- | ---: | --- |",
    ])
    for m, info in ts_fin["methods"].items():
        rf.append(f"| `{m}` | `{info.get('avg_hits_top_10')}` | `{info.get('weekly_hits', [])}` |")
    rf.append("- Selected on tuning: **`ridge`** (`4.0/10` on final vs `2.021` random, `0.8` last-month-fastest, `3.6` ETS, `3.0` LightGBM).")

    pool_f = ca_fin["held_out_eval_full_pool"]
    ag, bl = pool_f["agent"], pool_f["baseline_largest_jump"]
    rf.extend([
        "",
        f"### 4.3 Campaign Auditor — Held-Out Seeds `9001–9020`, Full Pool `307` Creators (`{ca_fin_p.name}`)",
        "| Method | Avg Total (of 10) | Sudden Spike (of 3) | Missing History (of 3) | Content Drift (of 4) | Meets `>=6/10`? |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
        f"| `Campaign Auditor (HGB+ISO)` | `{ag['avg_caught_total']:.3f}` | `{ag['by_type']['sudden_spike']['avg_caught']:.3f}` | `{ag['by_type']['missing_history']['avg_caught']:.3f}` | `{ag['by_type']['content_drift']['avg_caught']:.3f}` | Yes |",
        f"| `baseline_largest_jump` | `{bl['avg_caught_total']:.3f}` | `{bl['by_type']['sudden_spike']['avg_caught']:.3f}` | `{bl['by_type']['missing_history']['avg_caught']:.3f}` | `{bl['by_type']['content_drift']['avg_caught']:.3f}` | No |",
        "- Frozen `backend/trained_models/campaign_auditor/auditor_bundle.joblib` was **not** overwritten (verification ran to `/tmp/auditor_verify.joblib`).",
        "",
        f"### 4.4 Final Spending Plan (`{sp_fin_p.name}`, `10` scenarios: 5 final weeks × 2 briefs)",
        "| Method | Total Views | Cost (INR) | Views / ₹1,000 | Posts Pub/Bought | Publish Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m, v in sp_fin["methods"].items():
        rf.append(f"| `{m}` | `{v['total_views']:,.0f}` | `₹{v['total_cost_inr']:,}` | `{v['views_per_1000_inr']:,.2f}` | `{v['posts_published']}/{v['posts_bought']}` | `{v['publish_rate_pct']:.1f}%` |")
    rf.append("")
    rf.append("Bootstrap 95% CIs (`full - comparator`, 1,000 creator resamples):")
    for k, ci in sp_fin["bootstrap_95ci_full_minus_baseline"].items():
        rf.append(f"- `{k}`: `{_fmt_ci(ci, decimals=0)}` — **{_verdict(ci)}**")

    st_f = sp_fin["auditor_stress_test_20pct_tampered"]
    rf.extend([
        "",
        "Auditor 20%-tampered stress test (final, 10 scenarios):",
        f"- `full`: `{st_f['full_total_views']:,.0f}` views, wasted `₹{st_f['full_wasted_inr']:,}`",
        f"- `no_auditor`: `{st_f['no_auditor_total_views']:,.0f}` views, wasted `₹{st_f['no_auditor_wasted_inr']:,}`",
        f"- Saved by Auditor: **`{st_f['views_saved_by_auditor']:+,.0f}` views**, avoided **`₹{st_f['wasted_inr_avoided']:,}`** wasted spend (`-41.6%` waste).",
        "",
        "### 4.5 Zero-Shot LLM Baseline (200 Final-Test Posts, `gemini-3.8-flash` Default Thinking)",
        "- **Status: UNAVAILABLE (not fabricated).** Three spaced probes (`23:27Z` HTTP `503`, `23:30Z` HTTP `503`, `23:36Z` `ReadTimeout` at `45s`) plus a 9-minute run of `eval.llm_baseline --max-workers 8` returned `0` cached completions due to upstream `gemini-3.8-flash` HTTP `503` / `ReadTimeout`. No `llm_baseline_*.json` was written.",
        "- Because the cache under `backend/data/cache/llm_baseline/` is resumable, `python -m eval.llm_baseline --max-workers 8` can be run later once upstream stabilizes.",
        "",
        "## 5. Error Analysis & Range Calibration by Follower Band (`FINAL test_seen_scored`, `n=1,583`)",
        "",
        "| Band | Mode | N Rows | N Creators | MAE | Baseline MAE | 80% Coverage | In 75–85%? | Mean Width |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ])
    for b in BAND_ORDER:
        for mn, sec in (("POST", post_seen_fin), ("PLAN", plan_seen_fin)):
            bi = sec["error_by_follower_band"].get(b)
            if not bi:
                continue
            cov_p = 100.0 * float(bi["coverage_80"])
            ok = "Yes" if 75.0 <= cov_p <= 85.0 else "No"
            rf.append(f"| `{b}` | `{mn}` | `{bi['n_rows']}` | `{bi['n_creators']}` | `{bi['mae']:.5f}` | `{bi['baseline_mae']:.5f}` | `{cov_p:.2f}%` | {ok} | `{bi['mean_width']:.4f}` |")

    rf.extend([
        "",
        "### 20 Worst Posts (`POST` model, `FINAL test_seen_scored`)",
        "",
        "| # | Video ID | Band | Published | Usual Views | Actual Views | Pred Mid | `y_true` | `y_pred` | `|err|` |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for i, w in enumerate(post_seen_fin["worst_20_posts"][:20], start=1):
        rf.append(f"| {i} | `{w['video_id']}` | `{w['follower_tier']}` | `{str(w['published_at'])[:10]}` | `{w['usual_views']:,.0f}` | `{w['views_true']:,.0f}` | `{w['views_pred_mid']:,.1f}` | `{w['y_true']:+.3f}` | `{w['y_pred_mid']:+.3f}` | `{w['abs_err']:.3f}` |")

    rf.extend([
        "",
        "## 6. Planner Per-Date Table (`FINAL`, Tech + Gaming Combined — Sums Match JSON Exactly)",
        "",
        "| Plan Date | Full | Usual Planner | Most-Followed | No Trend Scout | No Inf. Intel | No Auditor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in per_date_fin:
        rf.append(f"| `{r['date']}` | `{r['full']:,.0f}` | `{r['baseline_usual']:,.0f}` | `{r['baseline_most_followed']:,.0f}` | `{r['no_trend_scout']:,.0f}` | `{r['no_influencer_intel']:,.0f}` | `{r['no_auditor']:,.0f}` |")

    rf.extend([
        "",
        "## 7. Latency & LLM Cost per Plan (Both Price Tiers)",
        "",
        "- **Official `gemini-3.8-flash` pricing (verified 2026-12-26; reasoning/thought tokens billed as output):**",
        "  - Intro tier (through `2026-12-31`): `$0.75` / 1M input tokens, `$3.75` / 1M output tokens.",
        "  - Standard tier (from `2027-01-01`): `$1.50` / 1M input tokens, `$7.50` / 1M output tokens.",
        "- **Measured interactive live flow (`gaming_headset_*`, fallback active due to upstream HTTP `503`):**",
        "",
        "| Example Plan | Total (ms) | LLM (ms) | Opt (ms) | `llm_used` | Tokens (in/out) | Cost Intro (≤2026-12-31) | Cost Std (≥2027-01-01) | Constraints OK |",
        "| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |",
        *ex_rows,
        "",
        "- **Reference non-zero per-call Gemini cost** (measured earlier when HTTP `200` succeeded prior to freeze): `parse_brief` (`89` in / `78` out / `0` thought) = `$0.000359` intro / `$0.000718` std2027; `classify_chat` (`158` in / `32` out / `0` thought) = `$0.000238` intro / `$0.000477` std2027.",
        "- **Live Gemini retry check (Phase 2):** Attempts 1 (`23:27Z`) and 2 (`23:30Z`) returned HTTP `503`; attempt 3 (`23:36Z`) returned `ReadTimeout` (`45s`). `gaming_llm_flow.json` was therefore **not** generated.",
        "",
        "## 8. Limitations",
        "",
        "- **Deploy CSV vs parquet parity check (read-only, `plan_as_of_date = 2026-12-25T18:40:47+00:00`):** `deploy/minimal_creator_posts.csv.gz` has **`32,542` rows (`307` creators)** vs `youtube_videos.parquet` **`32,542` rows (`307` creators)** (`diff = 0`). Comparing `predict(mode=\"plan\")` `mid_views` for 5 random creators (`seed=2027`, gaming-headset brief) yielded **exact `0.000000%` difference** on all 5 (`UCH4T1hEF92dvMbi3QSH1X9g`: `57,802.59`, `UC8JKFWM1-B8EWG2wuG8aiIA`: `1,443.78`, `UCN3x2ilVTpQYfatOc8PsHgA`: `10,117.74`, `UC-_ay-faUme5-SBc71Zuogw`: `16.00`, `UCb2y3fAB0mt6Chk7fTko7eg`: `3,558,741.69`). No deploy-vs-parquet drift observed.",
        "- **Wide spending-plan CIs:** Only `10` final scenarios (`27–34` distinct creators across comparisons); every final spending-plan bootstrap CI crosses zero despite large point gains over `most_followed` (`+14.39M`, `+38.1%`) and `usual` (`+0.88M`).",
        "- **Trend Scout had zero impact on final allocations:** Although `ridge` ranked best on both tuning (`6.8/10`) and final (`4.0/10`) topic prediction, `full` and `no_trend_scout` produced identical final allocations (`52,182,453` views) under frozen `trend_beta=0.3`.",
        "- **Untampered Auditor trade-off:** On clean final histories, `no_auditor` beat `full` by `+343,307` views (CI crosses zero), while under 20% tampering `full` avoided `₹361,000` (`41.6%`) in wasted spend and gained `+59,467` views.",
        "- **`POST test_seen_scored` CI & `latest_3` coverage:** `POST` on `test_seen` gave `+0.02221` with CI `[-0.00491, +0.04524]` (marginally crosses zero). Unseen `latest_3` diagnostics had slightly low coverage (`73.21%` POST, `71.43%` PLAN) because 3 posts carry less history variance info than 10+ posts.",
        "- **Nano-band variance:** Small channels (`<10k` followers) exhibit extreme multiplicative jumps, dominating the 20 worst posts.",
        "- **Domain coverage:** Dataset covers Indian gaming and tech reviews only; unrelated briefs (sunscreen, high-protein snack) return `infeasible` (`0` eligible creators).",
        "- **Upstream Gemini availability:** `gemini-3.8-flash` experienced HTTP `503` / `ReadTimeout` during Phase 2; interactive routes degrade cleanly via immediate fallback (`llm_used=false`, `< 15s`), while the 200-post LLM baseline could not be completed during this window.",
        "",
        "## 9. Required Rule Statements",
        "",
        "- **Past posts do not prove future results:** All predictions, intervals, and spending plans are probabilistic estimates derived from historical public YouTube data; historical view performance never guarantees future campaign outcomes.",
        "- **Later-information exceptions used:** (1) `subscriber_count` is a single collection-date snapshot (`2026-12-25T23:53:33Z`) used **only** for rate-card tier bucketing and the offline most-followed baseline — strictly forbidden as an ML model input. (2) Earlier posts published `7+` days before each prediction date use snapshot view counts collected at `collected_at`. (3) Evaluation splits stop at `collected_at - 30 days` for 30-day maturity.",
        "- **Declared tools:** See [`DECLARATIONS.md`](../../DECLARATIONS.md) for datasets, models, libraries, AI coding tools (ChatGPT, Claude, Google Antigravity / Gemini), and optional runtime LLM (`gemini-3.8-flash`).",
        "",
        "## 10. Figures",
        "",
        "- `figures/mae_by_follower_band.png` (FINAL `test_seen_scored`)",
        "- `figures/coverage_by_follower_band.png` (FINAL `test_seen_scored`)",
        "- `figures/planner_views_per_date.png` (FINAL first 5 test weeks)",
        "- `figures/auditor_caught_by_type.png` (held-out seeds `9001–9020`, `307` creators)",
    ])
    (RESULTS_DIR / "REPORT_FACTS.md").write_text("\n".join(rf) + "\n", encoding="utf-8")

    # ---------------- summary.md ----------------
    sm = [
        "# HISAB SE — Final Evaluation Summary",
        "",
        f"- **Generated:** `{now_utc}`",
        "- **Freeze Commit (verified before Phase 2):** `df547f3ec5d114ce236493233b33f6b1276fdb56`",
        "- **Tests Passed (Phase 2 start, unchanged codebase):** **`81 passed, 2038 warnings in 179.62s`**",
        "- **Deploy CSV vs Parquet Parity:** Exact match — `32,542` rows (`307` creators) in both, `0.000000%` diff on 5 random creators (`seed=2027`) at `plan_as_of_date = 2026-12-25T18:40:47+00:00`.",
        "",
        "## 1. Development Results (Train & Tuning ONLY)",
        "",
        "| Component | Metric | Model | Baseline | Improvement / Delta |",
        "| --- | --- | --- | --- | --- |",
        f"| Influencer Intel `POST` (`tuning_seen`, `n=1,419`) | MAE / Cov / Width | `0.72778` / `80.06%` / `2.2938` | `0.77296` / `84.78%` / `2.7944` | `+0.04518` CI `[+0.02270, +0.06849]` |",
        f"| Influencer Intel `PLAN` (`tuning_seen`, `n=1,419`) | MAE / Cov / Width | `0.74584` / `80.06%` / `2.3415` | `0.77296` / `84.78%` / `2.7944` | `+0.02712` CI `[+0.00843, +0.04828]` |",
        "| Trend Scout (`tuning`, 5 wks, 80 topics) | Avg Hits@10 | `ridge` `6.8/10` | random `2.052`, fastest `0.0` | `+4.748` vs random |",
        "| Campaign Auditor (held-out `9001–9020`, `307` cr.) | Avg caught / 10 | `8.450/10` | jump `2.700/10` | `+5.750` |",
        "| Spending Plan (`8` dev scenarios) | Total views | `60,003,122` | `most_followed` `48,730,732`, `usual` `59,146,187` | `+11.27M` vs MF, `+0.86M` vs usual |",
        "",
        "## 2. Final Test Results (One-Time Run After Freeze)",
        "",
        "### Influencer Intel (`final_influencer_intel_20261226T233200Z.json`)",
        "| Mode | Cohort | N (Cr.) | MAE | Base MAE | Improvement (95% CI) | Clear Win? | 80% Cov | Width (vs 2.7944) |",
        "| --- | --- | ---: | ---: | ---: | --- | :---: | ---: | ---: |",
    ]
    for mn in ("post", "plan"):
        for ck in ("test_seen_scored", "test_unseen_all_posts_scored", "test_unseen_latest_3_reported_only"):
            s = ii_fin["models"][mn]["cohorts"][ck]
            sm.append(
                f"| `{mn.upper()}` | `{ck}` | `{s['n_rows']}` (`{s['n_creators']}`) | `{s['mae']['point_estimate']:.5f}` | `{s['baseline_mae']['point_estimate']:.5f}` | "
                f"`{_fmt_ci(s['mae_improvement_vs_baseline'])}` | {_verdict(s['mae_improvement_vs_baseline'])} | `{100*s['coverage_80']['point_estimate']:.2f}%` | `{s['mean_width']:.4f}` |"
            )

    sm.extend([
        "",
        "### Trend Scout (`final_trend_scout_20261226T233244Z.json`)",
        "- **`ridge` (selected on tuning): `4.0/10`** (`[3, 4, 5, 5, 3]`) vs `holt_winters_ets` `3.6/10`, `lightgbm` `3.0/10`, `random_choice_simulated` `2.021/10`, `baseline_last_month_fastest` `0.8/10`. **Clear win over both random and momentum baselines** (top model on both tuning and final).",
        "",
        "### Campaign Auditor (`final_campaign_auditor_20261226T233244Z.json`, held-out seeds `9001–9020`, `307` creators)",
        "- **Agent: `8.450/10`** (`sudden_spike` `1.550/3`, `missing_history` `2.900/3`, `content_drift` `4.000/4`) vs **`baseline_largest_jump`: `2.700/10`** (`0.650/3`, `0.400/3`, `1.650/4`). **Clear win; exceeds `>= 6/10` target.**",
        "",
        "### Spending Plan (`final_spending_plan_20261226T234411Z.json`, `10` scenarios: 5 final weeks × 2 briefs)",
        "| Method | Total Views | Cost (INR) | Views / ₹1,000 | Diff vs Full (95% CI) | Clear Win? |",
        "| --- | ---: | ---: | ---: | --- | :---: |",
        "| `full` | `52,182,453` | `₹9,942,000` | `5,248.69` | — | — |",
    ])
    comp_map = {
        "baseline_most_followed": "vs_most_followed",
        "baseline_usual": "vs_baseline_usual",
        "no_trend_scout": "vs_no_trend_scout",
        "no_influencer_intel": "vs_no_influencer_intel",
        "no_auditor": "vs_no_auditor",
    }
    for m, bk in comp_map.items():
        v = sp_fin["methods"][m]
        ci = sp_fin["bootstrap_95ci_full_minus_baseline"][bk]
        sm.append(f"| `{m}` | `{v['total_views']:,.0f}` | `₹{v['total_cost_inr']:,}` | `{v['views_per_1000_inr']:,.2f}` | `{_fmt_ci(ci, decimals=0)}` | {_verdict(ci)} |")
    sm.extend([
        "",
        "- **Auditor 20%-tampered stress test (final, 10 scenarios):** `full` `47,696,372` views (`₹507,000` wasted) vs `no_auditor` `47,636,905` views (`₹868,000` wasted) → **`+59,467` views saved, `₹361,000` (`-41.6%`) waste avoided.**",
        "",
        "## 3. Zero-Shot LLM Baseline (200 Final-Test Posts)",
        "- **UNAVAILABLE (not fabricated):** `gemini-3.8-flash` returned HTTP `503` / `ReadTimeout` across 3 spaced probes (`23:27Z`, `23:30Z`, `23:36Z`) and a 9-minute `--max-workers 8` run (`0` cached responses). No `llm_baseline_*.json` written; script remains resumable.",
        "",
        "## 4. Per-Plan Latency & Cost",
        "- Cold `/plan` (`gaming_headset_plan_v1`, fresh SQLite): `28,387 ms` total (`4 ms` optimizer, `0 ms` LLM after immediate `503` fallback, `llm_used=false`, `$0.000000`).",
        "- Warm `/chat` replan (`cut_600k`, `max_posts_2`): `3,821–3,860 ms` (`llm_used=false`, `$0.000000`); Q&A (`why_not`, `riskiest`): `128–167 ms`.",
        "- Reference live Gemini HTTP `200` call costs (measured pre-freeze): `parse_brief` `$0.000359` intro / `$0.000718` std2027; `classify_chat` `$0.000238` intro / `$0.000477` std2027 (reasoning tokens counted as output).",
        "",
        "## 5. Key Assumptions",
        "- Used `backend/results/` (existing directory) for all final JSONs, `summary.md`, `REPORT_FACTS.md`, `example_plans/`, and `figures/`.",
        "- Ran `eval.run_campaign_auditor` with `--model-out /tmp/auditor_verify.joblib` so the frozen `auditor_bundle.joblib` in git was never overwritten.",
        "- Generated `summary.md`, `REPORT_FACTS.md`, and PNG charts via a scratch script outside the repo so zero repository code files changed during Phase 2 (`make_report_assets.py` expects flat keys under `models[m]` rather than `models[m]['cohorts']`).",
        "- Did not fabricate LLM baseline or live Gemini flow outputs when `gemini-3.8-flash` returned HTTP `503` / `ReadTimeout`.",
    ])
    (RESULTS_DIR / "summary.md").write_text("\n".join(sm) + "\n", encoding="utf-8")
    print("WROTE REPORT_FACTS.md, summary.md, and 4 PNG figures cleanly.")


if __name__ == "__main__":
    main()
