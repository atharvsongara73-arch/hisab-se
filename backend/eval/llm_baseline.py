"""LLM zero-shot baseline evaluation script (WRITE ONLY — do NOT run during development).

Samples 200 final-test posts (100 seen, 100 unseen; caps cleanly if fewer unseen posts
have 10+ allowed earlier posts) with a fixed seed, builds anonymized prompts containing
ONLY caption, publish date, and the same 10 allowed earlier post view results (NO creator
name, NO channel_id, NO follower count), queries an OpenAI-compatible endpoint using
LLM_API_KEY / LLM_BASE_URL / LLM_MODEL from the environment (never printing the key),
and saves prompts, answers, parsed predictions, metrics, and cost to results/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from eval.metrics import interval_coverage, interval_width, mae
from eval.splits import build_evaluation_splits

DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_RESULTS_DIR = BACKEND_ROOT / "results"
MIN_LAG_DAYS = 7
HISTORY_K = 10


def _build_anonymized_prompt(caption: str, published_at: str, earlier_10_views: list[int]) -> str:
    hist_lines = "\n".join(f"  - Post -{idx + 1}: {v:,} views" for idx, v in enumerate(earlier_10_views))
    return (
        "You are forecasting YouTube long-form video performance.\n"
        "You are given ONLY the video caption/title, publish date, and the creator's "
        "10 latest mature earlier posts (published 7+ days earlier). Do NOT assume identity.\n\n"
        f"Publish date (UTC): {published_at}\n"
        f"Caption/Title: {caption}\n"
        "10 earlier results (views, oldest to newest):\n"
        f"{hist_lines}\n\n"
        "Return strict JSON ONLY with keys:\n"
        '{"y_low": float, "y_mid": float, "y_high": float}\n'
        "where y = ln((views + 1) / (median_of_10 + 1)), and [y_low, y_high] is an 80% interval."
    )


def _sample_final_test_posts(
    df: pd.DataFrame,
    unseen_ids: frozenset[str],
    test_start: pd.Timestamp,
    maturity_cutoff: pd.Timestamp,
    *,
    n_seen: int = 100,
    n_unseen: int = 100,
    seed: int = 2027,
) -> list[dict]:
    work = df.copy()
    work["published_at"] = pd.to_datetime(work["published_at"], utc=True)
    work = work[work["published_at"] <= maturity_cutoff].sort_values(["channel_id", "published_at"])

    candidates: list[dict] = []
    for cid, grp in work.groupby("channel_id"):
        grp = grp.reset_index(drop=True)
        ts = grp["published_at"].astype("int64").to_numpy()
        views = grp["views"].astype(int).to_numpy()
        lag_ns = MIN_LAG_DAYS * 86400 * 1_000_000_000
        right = 0
        for i in range(len(grp)):
            while right < i and ts[right] <= ts[i] - lag_ns:
                right += 1
            if grp.loc[i, "published_at"] < test_start or right < HISTORY_K:
                continue
            hist_views = [int(v) for v in views[right - HISTORY_K : right]]
            usual = float(np.median(hist_views))
            actual_views = int(views[i])
            candidates.append(
                {
                    "is_unseen": str(cid) in unseen_ids,
                    "video_id": str(grp.loc[i, "video_id"]),
                    "published_at": grp.loc[i, "published_at"].isoformat(),
                    "caption": str(grp.loc[i, "title"] or ""),
                    "earlier_10_views": hist_views,
                    "usual_views": usual,
                    "actual_views": actual_views,
                    "y_true": float(np.log((actual_views + 1.0) / (usual + 1.0))),
                }
            )

    rng = np.random.default_rng(seed)
    seen_pool = [c for c in candidates if not c["is_unseen"]]
    unseen_pool = [c for c in candidates if c["is_unseen"]]

    pick_seen = [seen_pool[i] for i in rng.choice(len(seen_pool), size=min(n_seen, len(seen_pool)), replace=False)]
    pick_unseen = [
        unseen_pool[i] for i in rng.choice(len(unseen_pool), size=min(n_unseen, len(unseen_pool)), replace=False)
    ]
    return pick_seen + pick_unseen


def _parse_json_answer(text: str) -> dict | None:
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return {
            "y_low": float(obj["y_low"]),
            "y_mid": float(obj["y_mid"]),
            "y_high": float(obj["y_high"]),
        }
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot LLM baseline on 200 final-test posts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--unseen-json", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--n-seen", type=int, default=100)
    parser.add_argument("--n-unseen", type=int, default=100)
    parser.add_argument("--input-cost-per-1m", type=float, default=0.15)
    parser.add_argument("--output-cost-per-1m", type=float, default=0.60)
    args = parser.parse_args()

    load_dotenv(BACKEND_ROOT / ".env", override=False)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    if not api_key or api_key.upper().startswith(("PASTE_", "YOUR_")):
        raise SystemExit(
            "ERROR: LLM_API_KEY is not set in environment or backend/.env. "
            "Configure LLM_API_KEY (and optional LLM_BASE_URL / LLM_MODEL) before running."
        )

    raw = pd.read_parquet(args.input)
    bundle = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=args.seed)
    sample = _sample_final_test_posts(
        raw,
        bundle.unseen_creator_ids,
        bundle.test_start,
        bundle.maturity_cutoff,
        n_seen=args.n_seen,
        n_unseen=args.n_unseen,
        seed=args.seed,
    )

    records: list[dict] = []
    total_in_tok = 0
    total_out_tok = 0
    started = time.perf_counter()

    with httpx.Client(
        base_url=base_url,
        timeout=30.0,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    ) as client:
        for item in sample:
            prompt = _build_anonymized_prompt(
                item["caption"], item["published_at"], item["earlier_10_views"]
            )
            resp = client.post(
                "/chat/completions",
                json={
                    "model": model_name,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            answer = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
            total_in_tok += int(usage.get("prompt_tokens", 0))
            total_out_tok += int(usage.get("completion_tokens", 0))
            parsed = _parse_json_answer(answer)

            records.append(
                {
                    "video_id": item["video_id"],
                    "is_unseen": item["is_unseen"],
                    "y_true": item["y_true"],
                    "prompt": prompt,
                    "raw_answer": answer,
                    "parsed": parsed,
                }
            )

    total_cost_usd = (
        (total_in_tok / 1_000_000.0) * args.input_cost_per_1m
        + (total_out_tok / 1_000_000.0) * args.output_cost_per_1m
    )
    valid = [r for r in records if r["parsed"] is not None]
    y_true = np.array([r["y_true"] for r in valid])
    y_low = np.array([r["parsed"]["y_low"] for r in valid])
    y_mid = np.array([r["parsed"]["y_mid"] for r in valid])
    y_high = np.array([r["parsed"]["y_high"] for r in valid])

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.results_dir / f"llm_baseline_{ts}.json"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": model_name,
        "base_url": base_url,
        "seed": args.seed,
        "n_requested_seen": args.n_seen,
        "n_requested_unseen": args.n_unseen,
        "n_total_evaluated": len(records),
        "n_parsed_valid": len(valid),
        "metrics": {
            "mae": round(mae(y_true, y_mid), 5) if len(valid) else None,
            "coverage_80": round(interval_coverage(y_true, y_low, y_high), 5) if len(valid) else None,
            "mean_width": round(interval_width(y_low, y_high)["mean_width"], 5) if len(valid) else None,
        },
        "usage": {
            "prompt_tokens": total_in_tok,
            "completion_tokens": total_out_tok,
            "estimated_cost_usd": round(total_cost_usd, 6),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "records": records,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved LLM baseline report to {out_path}")


if __name__ == "__main__":
    main()
