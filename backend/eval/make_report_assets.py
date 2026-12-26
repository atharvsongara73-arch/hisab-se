"""Generate report-ready facts (results/REPORT_FACTS.md) and 4 PNG figures (results/figures/).

Reads:
- backend/results/influencer_intel_tuning.json (and optional final_influencer_intel_*.json)
- backend/results/trend_scout_tuning.json (and optional final_trend_scout_*.json)
- backend/results/campaign_auditor_eval.json (and optional final_campaign_auditor_*.json)
- backend/results/spending_plan_dev.json (and optional final_spending_plan_*.json)
- backend/results/llm_baseline_*.json (optional)
- backend/results/example_plans/*.json (optional)
- backend/data/collection_report.json, backend/data/DATA_NOTE.md, DECLARATIONS.md
- backend/trained_models/planner/planner_params.json

NEVER modifies modelling code, trained bundles, splits, or triggers --final evaluations.
"""

from __future__ import annotations

import argparse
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

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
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


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _latest(results_dir: Path, pattern: str) -> Path | None:
    matches = sorted(results_dir.glob(pattern))
    return matches[-1] if matches else None


def _fmt_ci(ci_obj: dict[str, Any] | None, decimals: int = 5) -> str:
    if not ci_obj:
        return "N/A"
    pt = float(ci_obj.get("point_estimate", ci_obj.get("point_diff_total", 0.0)))
    lo = float(ci_obj.get("ci_low", 0.0))
    hi = float(ci_obj.get("ci_high", 0.0))
    return f"{pt:+.{decimals}f} (95% CI [{lo:+.{decimals}f}, {hi:+.{decimals}f}])"


def _fmt_num(val: Any, decimals: int = 5) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, (int, float)):
        return f"{val:,.{decimals}f}" if decimals > 0 else f"{int(round(val)):,}"
    return str(val)


def _compute_per_date_table(
    sp_data: dict[str, Any] | None,
    *,
    label: str,
    skip_per_date: bool = False,
) -> list[dict[str, Any]]:
    if skip_per_date or not sp_data or not PARQUET_PATH.exists():
        return []
    plan_dates = [pd.to_datetime(d, utc=True) for d in sp_data.get("plan_dates", [])]
    if not plan_dates:
        return []
    cfg = sp_data.get("best_params_selected_on_dev") or sp_data.get("params") or _load_json(PARAMS_PATH) or {}
    params = PlannerParams(
        risk_lambda=float(cfg.get("risk_lambda", 0.25)),
        trend_beta=float(cfg.get("trend_beta", 0.30)),
        trust_threshold=float(cfg.get("trust_threshold", 0.20)),
    )
    limits = PlanningLimits()
    raw_df = pd.read_parquet(PARQUET_PATH)
    unseen_raw = _load_json(UNSEEN_PATH) or {}
    unseen_ids = unseen_raw.get("unseen_creator_ids", unseen_raw) if isinstance(unseen_raw, dict) else list(unseen_raw)
    ctx = PlannerContext(history_df=raw_df, unseen_ids=unseen_ids)
    planner = CampaignPlanner(ctx)
    _, scenarios = _evaluate_suite(planner, raw_df, plan_dates, params, limits, run_auditor_stress=False)

    # Group by plan_date (summing tech_reviews + gaming briefs per date)
    by_date: dict[str, dict[str, float]] = {}
    for sc in scenarios:
        day = str(sc["plan_date"])[:10]
        bucket = by_date.setdefault(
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
        for m in bucket:
            bucket[m] += float(sc["metrics"][m]["views"])

    rows = [{"date": d, "split": label, **vals} for d, vals in sorted(by_date.items())]
    return rows


def _plot_mae_by_band(
    post_band: dict[str, dict[str, Any]],
    plan_band: dict[str, dict[str, Any]],
    *,
    title_suffix: str,
    out_path: Path,
) -> None:
    bands = [b for b in BAND_ORDER if b in post_band or b in plan_band]
    x = np.arange(len(bands))
    w = 0.26
    post_vals = [float(post_band.get(b, {}).get("mae", 0.0)) for b in bands]
    plan_vals = [float(plan_band.get(b, {}).get("mae", 0.0)) for b in bands]
    base_vals = [float(post_band.get(b, plan_band.get(b, {})).get("baseline_mae", 0.0)) for b in bands]

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.bar(x - w, post_vals, width=w, label="POST model MAE", color="#2563eb")
    ax.bar(x, plan_vals, width=w, label="PLAN model MAE", color="#0891b2")
    ax.bar(x + w, base_vals, width=w, label="Usual-result baseline (0)", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels([b.upper() for b in bands])
    ax.set_ylabel("MAE in log((views+1)/(usual+1))")
    ax.set_title(f"Influencer Intel MAE by Follower Band ({title_suffix})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_coverage_by_band(
    post_band: dict[str, dict[str, Any]],
    plan_band: dict[str, dict[str, Any]],
    *,
    title_suffix: str,
    out_path: Path,
) -> None:
    bands = [b for b in BAND_ORDER if b in post_band or b in plan_band]
    x = np.arange(len(bands))
    w = 0.34
    post_cov = [100.0 * float(post_band.get(b, {}).get("coverage_80", 0.0)) for b in bands]
    plan_cov = [100.0 * float(plan_band.get(b, {}).get("coverage_80", 0.0)) for b in bands]

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.axhspan(75, 85, color="#bbf7d0", alpha=0.55, label="Target band (75%–85%)")
    ax.axhline(80, color="#15803d", linestyle="--", linewidth=1.2, label="Nominal 80%")
    ax.bar(x - w / 2, post_cov, width=w, label="POST model CQR", color="#2563eb")
    ax.bar(x + w / 2, plan_cov, width=w, label="PLAN model CQR", color="#0891b2")
    ax.set_xticks(x)
    ax.set_xticklabels([b.upper() for b in bands])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Empirical 80% Interval Coverage (%)")
    ax.set_title(f"Range Calibration by Follower Band ({title_suffix})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", fontsize=7.5, padding=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_planner_per_date(rows: list[dict[str, Any]], *, title_suffix: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=160)
    if not rows:
        ax.text(0.5, 0.5, "Per-date planner data unavailable", ha="center", va="center")
    else:
        dates = [r["date"] for r in rows]
        x = np.arange(len(dates))
        w = 0.26
        full_v = [r["full"] / 1e6 for r in rows]
        mf_v = [r["baseline_most_followed"] / 1e6 for r in rows]
        us_v = [r["baseline_usual"] / 1e6 for r in rows]
        ax.bar(x - w, full_v, width=w, label="Full HISAB SE Planner", color="#2563eb")
        ax.bar(x, us_v, width=w, label="Usual-Result Planner", color="#0891b2")
        ax.bar(x + w, mf_v, width=w, label="Most-Followed Baseline", color="#94a3b8")
        ax.set_xticks(x)
        ax.set_xticklabels(dates)
        ax.set_ylabel("Realized Views (Millions, tech + gaming combined)")
        ax.set_title(f"Planner Realized Views per Plan Date ({title_suffix})")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2fM", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_auditor_caught(ca_data: dict[str, Any], *, out_path: Path) -> None:
    pool = ca_data["held_out_eval_full_pool"]
    ag = pool["agent"]
    bl = pool["baseline_largest_jump"]
    cats = ["sudden_spike\n(of 3)", "missing_history\n(of 3)", "content_drift\n(of 4)", "Total\n(of 10)"]
    ag_vals = [
        float(ag["by_type"]["sudden_spike"]["avg_caught"]),
        float(ag["by_type"]["missing_history"]["avg_caught"]),
        float(ag["by_type"]["content_drift"]["avg_caught"]),
        float(ag["avg_caught_total"]),
    ]
    bl_vals = [
        float(bl["by_type"]["sudden_spike"]["avg_caught"]),
        float(bl["by_type"]["missing_history"]["avg_caught"]),
        float(bl["by_type"]["content_drift"]["avg_caught"]),
        float(bl["avg_caught_total"]),
    ]
    x = np.arange(len(cats))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    ax.bar(x - w / 2, ag_vals, width=w, label="Campaign Auditor (HGB + ISO)", color="#2563eb")
    ax.bar(x + w / 2, bl_vals, width=w, label="Largest-Jump Baseline", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Avg Altered Creators Caught per Draw")
    ax.set_title("Campaign Auditor — Held-Out Seeds 9001–9020 (307 Creators)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper left")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _extract_example_plan_costs() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not EXAMPLE_PLANS_DIR.exists():
        return items
    for p in sorted(EXAMPLE_PLANS_DIR.glob("*.json")):
        d = _load_json(p) or {}
        plan = d.get("plan", d)
        if not isinstance(plan, dict) or "latency" not in plan:
            continue
        lc = plan.get("llm_cost") or {}
        in_t = int(lc.get("input_tokens", 0))
        out_t = int(lc.get("output_tokens", 0))
        intro_usd = (in_t / 1e6) * 0.75 + (out_t / 1e6) * 3.75
        std_usd = (in_t / 1e6) * 1.50 + (out_t / 1e6) * 7.50
        items.append(
            {
                "file": p.name,
                "brief_label": d.get("label", p.stem),
                "total_ms": int((plan.get("latency") or {}).get("total_ms", 0)),
                "llm_ms": int((plan.get("latency") or {}).get("llm_ms", 0)),
                "optimizer_ms": int((plan.get("latency") or {}).get("optimizer_ms", 0)),
                "llm_used": bool(plan.get("llm_used", lc.get("llm_used", False))),
                "input_tokens": in_t,
                "output_tokens": out_t,
                "intro_usd": intro_usd,
                "std_usd": std_usd,
                "constraints_ok": bool((plan.get("constraint_check") or {}).get("all_satisfied", False)),
            }
        )
    return items


def build_report(results_dir: Path, figures_dir: Path, *, skip_per_date: bool = False) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    ii_dev = _load_json(results_dir / "influencer_intel_tuning.json")
    ts_dev = _load_json(results_dir / "trend_scout_tuning.json")
    ca_dev = _load_json(results_dir / "campaign_auditor_eval.json")
    sp_dev = _load_json(results_dir / "spending_plan_dev.json")
    params = _load_json(PARAMS_PATH)
    coll = _load_json(COLLECTION_REPORT_PATH)

    ii_fin_path = _latest(results_dir, "final_influencer_intel*.json")
    ts_fin_path = _latest(results_dir, "final_trend_scout*.json")
    ca_fin_path = _latest(results_dir, "final_campaign_auditor*.json")
    sp_fin_path = _latest(results_dir, "final_spending_plan*.json")
    llm_base_path = _latest(results_dir, "llm_baseline*.json")

    ii_fin = _load_json(ii_fin_path)
    ts_fin = _load_json(ts_fin_path)
    ca_fin = _load_json(ca_fin_path)
    sp_fin = _load_json(sp_fin_path)
    llm_base = _load_json(llm_base_path)

    # Choose active source for figures (final if available, else dev)
    fig_ii = ii_fin if ii_fin else ii_dev
    if ii_fin and "models" in ii_fin:
        post_sec = ii_fin["models"]["post"].get("test_all") or ii_fin["models"]["post"].get("test_seen")
        plan_sec = ii_fin["models"]["plan"].get("test_all") or ii_fin["models"]["plan"].get("test_seen")
        ii_fig_label = "FINAL test"
    else:
        post_sec = fig_ii["models"]["post"]["tuning_seen_oof_cqr"]
        plan_sec = fig_ii["models"]["plan"]["tuning_seen_oof_cqr"]
        ii_fig_label = "DEV tuning_seen"

    _plot_mae_by_band(
        post_sec.get("error_by_follower_band", {}),
        plan_sec.get("error_by_follower_band", {}),
        title_suffix=ii_fig_label,
        out_path=figures_dir / "mae_by_follower_band.png",
    )
    _plot_coverage_by_band(
        post_sec.get("error_by_follower_band", {}),
        plan_sec.get("error_by_follower_band", {}),
        title_suffix=ii_fig_label,
        out_path=figures_dir / "coverage_by_follower_band.png",
    )

    per_date_dev = _compute_per_date_table(sp_dev, label="DEV", skip_per_date=skip_per_date)
    per_date_fin = _compute_per_date_table(sp_fin, label="FINAL", skip_per_date=skip_per_date) if sp_fin else []
    _plot_planner_per_date(
        per_date_fin if per_date_fin else per_date_dev,
        title_suffix="FINAL (first 5 weeks)" if per_date_fin else "DEV (first 4 tuning weeks)",
        out_path=figures_dir / "planner_views_per_date.png",
    )

    fig_ca = ca_fin if ca_fin else ca_dev
    if fig_ca:
        _plot_auditor_caught(fig_ca, out_path=figures_dir / "auditor_caught_by_type.png")

    now_utc = datetime.now(UTC).isoformat()
    mode_label = "FINAL + DEV" if (ii_fin or ts_fin or sp_fin) else "DEVELOPMENT ONLY (final runs PENDING)"
    lines: list[str] = [
        "# HISAB SE — Report Facts (`REPORT_FACTS.md`)",
        "",
        f"- **Generated:** `{now_utc}`",
        f"- **Mode:** **{mode_label}**",
        "- **Rule notice:** Development metrics and final test metrics are strictly separated below. All figures live in `backend/results/figures/`.",
        "",
        "## 1. Data Sources, Terms, Sizes, Splits & Gaps",
        "",
        "- **Source:** Official YouTube Data API v3 (`search.list`, `channels.list`, `playlistItems.list`, `videos.list`), `regionCode=IN`, 44 English/Hindi/Hinglish gaming & tech-review queries. No HTML scraping.",
        "- **Terms:** YouTube API Services Terms of Service & Google Developer Policies (public metadata only; API keys never logged or committed).",
    ]
    if coll:
        lines.extend(
            [
                f"- **Collection timestamp (`collected_at`):** `{coll.get('collected_at')}`",
                f"- **Qualifying panel:** `{coll.get('channels_selected')}` channels, `{coll.get('total_videos_saved'):,}` long-form videos (`duration_seconds > 180`, Shorts excluded)",
                f"- **Date range (`published_at`):** `{coll.get('date_min')}` to `{coll.get('date_max')}` (`{coll.get('date_span_days')}` days)",
                f"- **Follower bands:** `{json.dumps(coll.get('tier_counts', {}))}`",
                f"- **Missing values preserved as NULL:** likes `{coll.get('missing_likes')}`, comments `{coll.get('missing_comments')}`",
                f"- **Channel drops:** `{json.dumps(coll.get('channel_drops', {}))}`",
                f"- **Video drops:** `{json.dumps(coll.get('video_drops', {}))}`",
            ]
        )
    if ii_dev:
        sd = ii_dev["split_dates"]
        rc = ii_dev["row_counts_scored_ge_10_allowed"]
        lines.extend(
            [
                "",
                "### Locked Splits (`seed = 2027`, `31` unseen creators = 10% excluded from train & tuning)",
                f"- **Train (`seen`):** `< {sd['train_end_exclusive']}` (`{rc['train_seen']:,}` scored rows with >=10 allowed earlier posts)",
                f"- **Tuning (`seen`):** `{sd['tuning_start']}` to `< {sd['tuning_end_exclusive']}` (`{rc['tuning_seen']:,}` scored rows; read-only unseen diagnostic `{rc['tuning_unseen_readonly']}` rows)",
                f"- **Final test (`test_all`):** `{sd['final_test_start']}` to `<= {sd['final_test_end_inclusive']}` (`1,751` total rows: `1,583` seen + `168` unseen)",
                f"- **Maturity cutoff:** `collected_at - 30 days` (`1,017` newer immature videos excluded from evaluation splits)",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Models, Libraries & AI Tools Declared",
            "",
            "Full table maintained in [`DECLARATIONS.md`](../../DECLARATIONS.md):",
            "- **Influencer Intel (`POST` & `PLAN`):** LightGBM Quantile Regression (`alpha` in `{0.10, 0.50, 0.90}`, >3-year exponential age decay) + 5-fold creator-grouped split-conformal calibration (CQR).",
            "- **Trend Scout:** `Ridge(alpha=10.0)` over lagged weekly counts/growth/momentum & seasonal sin/cos on 80 frozen pre-test seen-only topics (`backend/data/topics.json`); compared against Holt-Winters ETS, LightGBM, random choice, and last-month's-fastest-growers baseline.",
            "- **Campaign Auditor:** `HistGradientBoostingClassifier` (dev seeds `1–200`, `gb_weight=1.0`) + `IsolationForest` diagnostic score (`iso_anomaly_norm`); deterministic TF-IDF brief-fit rule with avoid-list blocker.",
            "- **Budget Planner:** Google OR-Tools CP-SAT integer optimizer with frozen dev-selected params "
            + (f"`{json.dumps(params)}`" if params else "`N/A`")
            + ".",
            "- **LLM Layer:** Gemini Interactions API (`gemini-3.8-flash`, `thinking_level=\"low\"`, `LLM_TIMEOUT_SECONDS=12`, `LLM_MAX_RETRIES=1`, immediate deterministic fallback on timeout/5xx, strict number-grounding checker on `/chat`).",
            "- **Core Libraries:** Python `3.12`, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy, Alembic, `psycopg`, Pandas, NumPy, SciPy, Scikit-learn, LightGBM, Statsmodels, OR-Tools, Joblib, `httpx`, Pytest (plus `matplotlib` dev-only for PNG charts).",
            "- **AI Coding Tools:** ChatGPT (OpenAI), Claude (Anthropic), Google Antigravity / Gemini (Google DeepMind).",
            "",
            "## 3. Development Metrics (Train & Tuning ONLY)",
            "",
        ]
    )

    if ii_dev:
        lines.append("### 3.1 Influencer Intel (`tuning_seen` OOF-CQR, `182` creators, `1,419` rows)")
        lines.append("| Mode | Model MAE | Baseline MAE | Improvement (95% CI) | Coverage (80% target) | Mean Width | Base Width |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
        for mname in ("post", "plan"):
            s = ii_dev["models"][mname]["tuning_seen_oof_cqr"]
            lines.append(
                f"| `{mname.upper()}` | `{s['mae']['point_estimate']:.5f}` | `{s['baseline_mae']['point_estimate']:.5f}` | "
                f"`{_fmt_ci(s['mae_improvement_vs_baseline'])}` | `{100*s['coverage_80']['point_estimate']:.2f}%` | "
                f"`{s['mean_width']:.4f}` | `{s['baseline_mean_width']:.4f}` |"
            )
        lines.append("")
        lines.append("Read-only `tuning_unseen` diagnostic (`18` creators, `139` rows; NOT used for tuning):")
        lines.append("| Mode | Setting | MAE | Base MAE | Coverage | Mean Width |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for mname in ("post", "plan"):
            for key, lbl in (("tuning_unseen_readonly_all_posts", "all allowed"), ("tuning_unseen_readonly_latest_3", "latest 3")):
                s = ii_dev["models"][mname][key]
                lines.append(
                    f"| `{mname.upper()}` | {lbl} | `{s['mae']['point_estimate']:.5f}` | `{s['baseline_mae']['point_estimate']:.5f}` | "
                    f"`{100*s['coverage_80']['point_estimate']:.2f}%` | `{s['mean_width']:.4f}` |"
                )
        lines.append("")

    if ts_dev:
        lines.append("### 3.2 Trend Scout (`tuning`, first 5 weeks, seen creators only, `80` topics)")
        lines.append("| Method | Avg Hits@10 | Weekly Hits |")
        lines.append("| --- | ---: | --- |")
        for m, info in ts_dev["methods"].items():
            lines.append(f"| `{m}` | `{info.get('avg_hits_top_10')}` | `{info.get('weekly_hits', [])}` |")
        lines.append("")

    if ca_dev:
        pool = ca_dev["held_out_eval_full_pool"]
        ag, bl = pool["agent"], pool["baseline_largest_jump"]
        lines.extend(
            [
                "### 3.3 Campaign Auditor (Held-Out Seeds `9001–9020`, Full Pool `307` Creators)",
                "| Method | Avg Total (of 10) | Sudden Spike (of 3) | Missing History (of 3) | Content Drift (of 4) |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| `Campaign Auditor (HGB+ISO)` | `{ag['avg_caught_total']:.3f}` | `{ag['by_type']['sudden_spike']['avg_caught']:.3f}` | `{ag['by_type']['missing_history']['avg_caught']:.3f}` | `{ag['by_type']['content_drift']['avg_caught']:.3f}` |",
                f"| `baseline_largest_jump` | `{bl['avg_caught_total']:.3f}` | `{bl['by_type']['sudden_spike']['avg_caught']:.3f}` | `{bl['by_type']['missing_history']['avg_caught']:.3f}` | `{bl['by_type']['content_drift']['avg_caught']:.3f}` |",
                "",
            ]
        )

    if sp_dev:
        lines.extend(
            [
                "### 3.4 Spending Plan — Development (`8` scenarios: 4 tuning weeks × 2 briefs)",
                f"- **Selection rule:** {sp_dev.get('selection_rule')}",
                f"- **Chosen params:** `{json.dumps(sp_dev.get('best_params_selected_on_dev'))}` (max dev views `{sp_dev.get('max_dev_total_views'):,.0f}`, 2% cutoff `{sp_dev.get('two_pct_cutoff_views'):,.0f}`)",
                "",
                "| Method | Total Views | Cost (INR) | Views / ₹1,000 | Posts Pub/Bought |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m, v in sp_dev["methods"].items():
            lines.append(
                f"| `{m}` | `{v['total_views']:,.0f}` | `₹{v['total_cost_inr']:,}` | `{v['views_per_1000_inr']:,.2f}` | `{v['posts_published']}/{v['posts_bought']}` |"
            )
        lines.append("")
        lines.append("Bootstrap 95% CIs (`full - comparator`, 1,000 creator resamples):")
        for k, ci in sp_dev.get("bootstrap_95ci_full_minus_baseline", {}).items():
            lines.append(f"- `{k}`: `{_fmt_ci(ci, decimals=0)}`")
        st = sp_dev.get("auditor_stress_test_20pct_tampered", {})
        if st:
            lines.extend(
                [
                    "",
                    "Auditor 20%-tampered stress test (dev):",
                    f"- `full`: `{st['full_total_views']:,.0f}` views, wasted `₹{st['full_wasted_inr']:,}`",
                    f"- `no_auditor`: `{st['no_auditor_total_views']:,.0f}` views, wasted `₹{st['no_auditor_wasted_inr']:,}`",
                    f"- Saved by Auditor: `{st['views_saved_by_auditor']:+,.0f}` views, avoided `₹{st['wasted_inr_avoided']:,}` wasted spend",
                ]
            )
        rw = sp_dev.get("risk_width_example")
        if rw:
            lines.extend(["", f"Risk-width example: {rw.get('why')}"])
        lines.append("")

    # Final Metrics section
    lines.extend(["## 4. Final Test Metrics", ""])
    if not (ii_fin or ts_fin or sp_fin or llm_base):
        lines.append("**PENDING** — No `final_*.json` or `llm_baseline_*.json` files exist yet. Final evaluation runs only after code freeze.")
    else:
        if ii_fin:
            lines.append(f"### 4.1 Final Influencer Intel (`{ii_fin_path.name}`)")
            for mname in ("post", "plan"):
                lines.append(f"#### `{mname.upper()}`")
                lines.append("| Split | N Rows | MAE | Base MAE | Improvement (95% CI) | Coverage | Mean Width | Base Width |")
                lines.append("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
                for sk in ("test_all", "test_seen", "test_unseen_all_posts", "test_unseen_latest_3"):
                    s = ii_fin["models"][mname].get(sk)
                    if not s:
                        continue
                    lines.append(
                        f"| `{sk}` | `{s.get('n_rows')}` | `{s['mae']['point_estimate']:.5f}` | `{s['baseline_mae']['point_estimate']:.5f}` | "
                        f"`{_fmt_ci(s['mae_improvement_vs_baseline'])}` | `{100*s['coverage_80']['point_estimate']:.2f}%` | "
                        f"`{s['mean_width']:.4f}` | `{s.get('baseline_mean_width', 0):.4f}` |"
                    )
            lines.append("")
        if ts_fin:
            lines.append(f"### 4.2 Final Trend Scout (`{ts_fin_path.name}`)")
            lines.append("| Method | Avg Hits@10 | Weekly Hits |")
            lines.append("| --- | ---: | --- |")
            for m, info in ts_fin.get("methods", {}).items():
                lines.append(f"| `{m}` | `{info.get('avg_hits_top_10')}` | `{info.get('weekly_hits', [])}` |")
            lines.append("")
        if sp_fin:
            lines.append(f"### 4.3 Final Spending Plan (`{sp_fin_path.name}`)")
            lines.append("| Method | Total Views | Cost (INR) | Views / ₹1,000 | Posts Pub/Bought |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for m, v in sp_fin.get("methods", {}).items():
                lines.append(
                    f"| `{m}` | `{v['total_views']:,.0f}` | `₹{v['total_cost_inr']:,}` | `{v['views_per_1000_inr']:,.2f}` | `{v['posts_published']}/{v['posts_bought']}` |"
                )
            lines.append("")
            for k, ci in sp_fin.get("bootstrap_95ci_full_minus_baseline", {}).items():
                lines.append(f"- `{k}`: `{_fmt_ci(ci, decimals=0)}`")
            lines.append("")
        if llm_base:
            u = llm_base.get("usage", {})
            lines.extend(
                [
                    f"### 4.4 LLM Zero-Shot Baseline (`{llm_base_path.name}`)",
                    f"- **Model:** `{llm_base.get('model')}` | **Thinking level:** `{llm_base.get('thinking_level')}` | **Evaluated:** `{llm_base.get('n_total_evaluated')}`",
                    f"- **Metrics (`all`):** `{json.dumps(llm_base.get('metrics', {}).get('all'))}`",
                    f"- **Metrics (`seen`):** `{json.dumps(llm_base.get('metrics', {}).get('seen'))}`",
                    f"- **Metrics (`unseen`):** `{json.dumps(llm_base.get('metrics', {}).get('unseen'))}`",
                    f"- **Usage & dual cost:** in=`{u.get('total_input_tokens')}`, out_raw=`{u.get('total_output_tokens_raw')}`, thought=`{u.get('total_thought_tokens')}`, billed_out=`{u.get('total_billed_output_tokens')}`, intro=`${u.get('estimated_cost_intro_usd_through_2026_12_31')}`, std2027=`${u.get('estimated_cost_std_usd_from_2027_01_01')}`",
                    "",
                ]
            )

    # Section 5: Error Analysis & Range Calibration by Follower Band + 20 Worst Posts
    lines.extend(
        [
            "",
            f"## 5. Error Analysis & Range Calibration by Follower Band ({ii_fig_label})",
            "",
            "| Band | Mode | N Rows | N Creators | MAE | Baseline MAE | 80% Coverage | In 75–85%? | Mean Width |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        ]
    )
    for b in BAND_ORDER:
        for mname, sec in (("POST", post_sec), ("PLAN", plan_sec)):
            bi = (sec.get("error_by_follower_band") or {}).get(b)
            if not bi:
                continue
            cov_pct = 100.0 * float(bi["coverage_80"])
            ok = "Yes" if 75.0 <= cov_pct <= 85.0 else "No"
            lines.append(
                f"| `{b}` | `{mname}` | `{bi['n_rows']}` | `{bi['n_creators']}` | `{bi['mae']:.5f}` | `{bi['baseline_mae']:.5f}` | `{cov_pct:.2f}%` | {ok} | `{bi['mean_width']:.4f}` |"
            )

    worst_posts = post_sec.get("worst_20_posts", [])[:20]
    if worst_posts:
        lines.extend(
            [
                "",
                f"### 20 Worst Posts (`POST` model, {ii_fig_label})",
                "",
                "| # | Video ID | Band | Published | Usual Views | Actual Views | Pred Mid | `y_true` | `y_pred` | `|err|` |",
                "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for i, w in enumerate(worst_posts, start=1):
            lines.append(
                f"| {i} | `{w['video_id']}` | `{w['follower_tier']}` | `{str(w['published_at'])[:10]}` | "
                f"`{w['usual_views']:,.0f}` | `{w['views_true']:,.0f}` | `{w['views_pred_mid']:,.1f}` | "
                f"`{w['y_true']:+.3f}` | `{w['y_pred_mid']:+.3f}` | `{w['abs_err']:.3f}` |"
            )

    # Section 6: Per-date planner table
    active_per_date = per_date_fin if per_date_fin else per_date_dev
    if active_per_date:
        lines.extend(
            [
                "",
                f"## 6. Planner Per-Date Table ({'FINAL' if per_date_fin else 'DEV'}, Tech + Gaming Combined)",
                "",
                "| Plan Date | Full | Usual Planner | Most-Followed | No Trend Scout | No Inf. Intel | No Auditor |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in active_per_date:
            lines.append(
                f"| `{r['date']}` | `{r['full']:,.0f}` | `{r['baseline_usual']:,.0f}` | `{r['baseline_most_followed']:,.0f}` | "
                f"`{r['no_trend_scout']:,.0f}` | `{r['no_influencer_intel']:,.0f}` | `{r['no_auditor']:,.0f}` |"
            )

    # Section 7: Latency & LLM Cost per plan
    ex_costs = _extract_example_plan_costs()
    lines.extend(
        [
            "",
            "## 7. Latency & LLM Cost per Plan (Both Price Tiers)",
            "",
            "- **Official `gemini-3.8-flash` pricing (verified 2026-12-26; reasoning/thought tokens billed as output):**",
            "  - Intro tier (through `2026-12-31`): `$0.75` / 1M input tokens, `$3.75` / 1M output tokens.",
            "  - Standard tier (from `2027-01-01`): `$1.50` / 1M input tokens, `$7.50` / 1M output tokens.",
        ]
    )
    if ex_costs:
        lines.extend(
            [
                "",
                "| Example Plan | Total (ms) | LLM (ms) | Opt (ms) | `llm_used` | Tokens (in/out) | Cost Intro (≤2026-12-31) | Cost Std (≥2027-01-01) | Constraints OK |",
                "| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |",
            ]
        )
        for ec in ex_costs:
            lines.append(
                f"| `{ec['brief_label']}` | `{ec['total_ms']}` | `{ec['llm_ms']}` | `{ec['optimizer_ms']}` | "
                f"`{ec['llm_used']}` | `{ec['input_tokens']}/{ec['output_tokens']}` | "
                f"`${ec['intro_usd']:.6f}` | `${ec['std_usd']:.6f}` | `{ec['constraints_ok']}` |"
            )
    else:
        lines.append("- No saved `backend/results/example_plans/*.json` measured yet.")

    # Section 8: Limitations & Required Rule Statements
    lines.extend(
        [
            "",
            "## 8. Limitations",
            "",
            "- **Small dev/eval scenario count:** Spending-plan evaluation uses 8 development scenarios (4 dates × 2 briefs) and 10 final scenarios; wide creator-bootstrap CIs mean point gains over strong baselines can overlap zero.",
            "- **Nano-band under-coverage:** Very small channels (`<10k` followers) exhibit extreme multiplicative variance (e.g. `18` usual views jumping to `9,012`), causing lower empirical coverage than mid/macro/mega bands.",
            "- **Dataset domain coverage:** Collected channels target Indian gaming and tech reviews only; unrelated verticals (e.g. sunscreen/skincare or high-protein snacks) have few or zero genuinely relevant creators.",
            "- **Snapshot bias & survivorship:** Deleted/private/unlisted videos are invisible; Shorts (`<= 3 min`) are excluded; `search.list` favors discoverable active channels.",
            "- **LLM latency variance:** `gemini-3.8-flash` occasionally exceeded `60s` or returned HTTP `503` in live checks; interactive API routes cap wait at `LLM_TIMEOUT_SECONDS=12` and fall back immediately to deterministic parsing/templates (`llm_used=false`).",
            "",
            "## 9. Required Rule Statements",
            "",
            "- **Past posts do not prove future results:** All predictions, intervals, and spending plans are probabilistic estimates derived from historical public YouTube data; historical view performance never guarantees future campaign outcomes.",
            "- **Later-information exceptions used:** (1) `subscriber_count` is a single collection-date snapshot (`2026-12-25T23:53:33Z`) and is used **only** for rate-card tier bucketing and the offline most-followed baseline — it is strictly forbidden as an ML model input. (2) Historical views of earlier posts published `7+` days before each prediction date come from the single snapshot collection (`collected_at`). (3) Evaluation splits stop at `collected_at - 30 days` so every scored video had at least 30 days to mature; evergreen videos older than 30 days may still accumulate views over time.",
            "- **Declared tools:** See [`DECLARATIONS.md`](../../DECLARATIONS.md) for the complete list of datasets, ML/statistical models, open-source libraries, AI coding tools (ChatGPT, Claude, Google Antigravity / Gemini), and optional runtime LLM (`gemini-3.8-flash`).",
            "",
            "## 10. Figures",
            "",
            "- `figures/mae_by_follower_band.png`",
            "- `figures/coverage_by_follower_band.png`",
            "- `figures/planner_views_per_date.png`",
            "- `figures/auditor_caught_by_type.png`",
        ]
    )

    out_md = results_dir / "REPORT_FACTS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Build REPORT_FACTS.md and PNG figures from results/*.json.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--skip-per-date", action="store_true")
    args = parser.parse_args()
    out_md = build_report(args.results_dir, args.figures_dir, skip_per_date=args.skip_per_date)
    print(f"Wrote {out_md} and figures under {args.figures_dir}")


if __name__ == "__main__":
    main()
