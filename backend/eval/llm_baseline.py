"""LLM zero-shot baseline evaluation script (WRITE ONLY — do NOT run during development).

Samples 200 final-test posts (100 seen, 100 unseen; caps cleanly if fewer unseen posts
have 10+ allowed earlier posts) with a fixed seed, builds anonymized prompts containing
ONLY caption, publish date, and the same 10 allowed earlier post view results (NO creator
name, NO channel_id, NO follower count), and queries Gemini via the Interactions API
(`POST https://generativelanguage.googleapis.com/v1/interactions`) using:
- `GEMINI_API_KEY` from env / backend/.env (never printed or logged)
- `GEMINI_MODEL` (default: `gemini-3.8-flash`)
- The model's **default** thinking level (omits `thinking_level` unless overridden; `medium` on `gemini-3.8-flash`)
- Exponential backoff retries on transient HTTP 429 / 503 / transport errors
- Disk prompt-hash cache under `data/cache/llm_baseline/` so interrupted runs resume cleanly

Saves model name, thinking level, prompts, raw answers, parsed predictions, metrics,
token breakdown (including reasoning/thought tokens billed as output), and dual cost
estimates (intro through 2026-12-31 and standard from 2027-01-01) to `results/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from services.llm import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_PRICE_TABLE,
    _compute_dual_costs,
    _extract_interaction_output_text,
)

DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_RESULTS_DIR = BACKEND_ROOT / "results"
DEFAULT_CACHE_DIR = BACKEND_ROOT / "data" / "cache" / "llm_baseline"
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1/interactions"
MIN_LAG_DAYS = 7
HISTORY_K = 10
RETRYABLE_STATUS_CODES = frozenset({429, 503})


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


def _compute_metrics(records: list[dict]) -> dict:
    valid = [r for r in records if r.get("parsed") is not None]
    if not valid:
        return {"n_valid": 0, "mae": None, "coverage_80": None, "mean_width": None}
    y_true = np.array([r["y_true"] for r in valid], dtype=float)
    y_low = np.array([r["parsed"]["y_low"] for r in valid], dtype=float)
    y_mid = np.array([r["parsed"]["y_mid"] for r in valid], dtype=float)
    y_high = np.array([r["parsed"]["y_high"] for r in valid], dtype=float)
    return {
        "n_valid": len(valid),
        "mae": round(mae(y_true, y_mid), 5),
        "coverage_80": round(interval_coverage(y_true, y_low, y_high), 5),
        "mean_width": round(interval_width(y_low, y_high)["mean_width"], 5),
    }


def _call_gemini_with_retry_and_cache(
    client: httpx.Client,
    *,
    api_key: str,
    model_name: str,
    prompt: str,
    thinking_level: str,
    max_output_tokens: int,
    cache_dir: Path,
    max_retries: int = 5,
    base_backoff_s: float = 2.0,
) -> dict:
    """Query Gemini Interactions API with atomic disk cache resume and 429/503 exponential backoff."""
    cache_key = f"{model_name}\n{thinking_level}\n{max_output_tokens}\n{prompt}"
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{digest}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["cache_hit"] = True
        return cached

    gen_cfg: dict = {"max_output_tokens": int(max_output_tokens)}
    # Fair baseline: omit thinking_level when set to "default" so the model uses its native default
    if thinking_level != "default":
        gen_cfg["thinking_level"] = thinking_level

    body = {
        "model": model_name,
        "input": prompt,
        "store": False,
        "generation_config": gen_cfg,
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(INTERACTIONS_URL, headers=headers, json=body)
            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_err = f"HTTP {resp.status_code}"
                if attempt < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else base_backoff_s * (2 ** attempt) + random.uniform(0.0, 0.5)
                    )
                    time.sleep(min(delay, 60.0))
                    continue
                raise RuntimeError(f"Exhausted {max_retries} retries on {last_err}")
            resp.raise_for_status()
            payload = resp.json()
            answer = _extract_interaction_output_text(payload)
            usage = payload.get("usage") or {}
            entry = {
                "model": model_name,
                "thinking_level": thinking_level,
                "raw_answer": answer,
                "input_tokens": int(usage.get("total_input_tokens", 0)),
                "output_tokens": int(usage.get("total_output_tokens", 0)),
                "thought_tokens": int(usage.get("total_thought_tokens", 0)),
                "status_code": int(resp.status_code),
                "cache_hit": False,
            }
            # Atomic write so parallel workers never corrupt cache JSON files
            tmp_file = cache_dir / f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
            tmp_file.write_text(json.dumps(entry), encoding="utf-8")
            os.replace(tmp_file, cache_file)
            return entry
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = type(exc).__name__
            if attempt < max_retries:
                time.sleep(min(base_backoff_s * (2 ** attempt) + random.uniform(0.0, 0.5), 60.0))
                continue
            raise RuntimeError(f"Exhausted {max_retries} retries on {last_err}") from exc

    raise RuntimeError(f"Gemini call failed: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-shot Gemini baseline on 200 final-test posts.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--unseen-json", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="default",
        choices=("default", "low", "medium", "high"),
        help="Use 'default' for a fair baseline (model native default; 'medium' on gemini-3.8-flash).",
    )
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--max-workers", type=int, default=8, help="Thread-pool concurrency (default: 8).")
    parser.add_argument("--timeout-seconds", type=float, default=90.0, help="Per-call HTTP timeout for baseline.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--n-seen", type=int, default=100)
    parser.add_argument("--n-unseen", type=int, default=100)
    args = parser.parse_args()

    load_dotenv(BACKEND_ROOT / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = args.model.strip() or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    if not api_key or api_key.upper().startswith(("PASTE_", "YOUR_")):
        raise SystemExit(
            "ERROR: GEMINI_API_KEY is not set in environment or backend/.env. "
            "Configure GEMINI_API_KEY before running."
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

    recorded_thinking = (
        f"default (model native; medium on {model_name})"
        if args.thinking_level == "default"
        else args.thinking_level
    )
    max_workers = max(1, int(args.max_workers))
    records_by_idx: list[dict | None] = [None] * len(sample)
    total_in_tok = 0
    total_out_tok = 0
    total_thought_tok = 0
    cache_hits = 0
    done_count = 0
    lock = threading.Lock()
    started = time.perf_counter()

    limits = httpx.Limits(max_connections=max_workers * 2, max_keepalive_connections=max_workers)
    with httpx.Client(timeout=float(args.timeout_seconds), limits=limits) as client:
        def _process(idx: int, item: dict) -> tuple[int, dict]:
            prompt = _build_anonymized_prompt(
                item["caption"], item["published_at"], item["earlier_10_views"]
            )
            entry = _call_gemini_with_retry_and_cache(
                client,
                api_key=api_key,
                model_name=model_name,
                prompt=prompt,
                thinking_level=args.thinking_level,
                max_output_tokens=args.max_output_tokens,
                cache_dir=args.cache_dir,
                max_retries=args.max_retries,
            )
            in_t = int(entry.get("input_tokens", 0))
            out_t = int(entry.get("output_tokens", 0))
            th_t = int(entry.get("thought_tokens", 0))
            answer = str(entry.get("raw_answer", ""))
            parsed = _parse_json_answer(answer)
            return idx, {
                "video_id": item["video_id"],
                "is_unseen": item["is_unseen"],
                "y_true": item["y_true"],
                "prompt": prompt,
                "raw_answer": answer,
                "parsed": parsed,
                "input_tokens": in_t,
                "output_tokens": out_t,
                "thought_tokens": th_t,
                "cache_hit": bool(entry.get("cache_hit", False)),
            }

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process, i, item) for i, item in enumerate(sample)]
            for fut in as_completed(futures):
                idx, rec = fut.result()
                with lock:
                    records_by_idx[idx] = rec
                    total_in_tok += rec["input_tokens"]
                    total_out_tok += rec["output_tokens"]
                    total_thought_tok += rec["thought_tokens"]
                    if rec["cache_hit"]:
                        cache_hits += 1
                    done_count += 1
                    if done_count % 20 == 0 or done_count == len(sample):
                        print(f"  Progress: {done_count}/{len(sample)} (cache_hits={cache_hits})", flush=True)

    records: list[dict] = [r for r in records_by_idx if r is not None]

    # Count reasoning/thought tokens as output tokens per official pricing
    billed_out_tok = total_out_tok + total_thought_tok
    cost_intro_usd, cost_std_usd = _compute_dual_costs(total_in_tok, billed_out_tok)

    seen_records = [r for r in records if not r["is_unseen"]]
    unseen_records = [r for r in records if r["is_unseen"]]

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.results_dir / f"llm_baseline_{ts}.json"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": model_name,
        "api_endpoint": INTERACTIONS_URL,
        "thinking_level": recorded_thinking,
        "max_output_tokens": int(args.max_output_tokens),
        "max_workers": max_workers,
        "timeout_seconds": float(args.timeout_seconds),
        "price_table_per_1m_usd": GEMINI_PRICE_TABLE,
        "seed": args.seed,
        "n_requested_seen": args.n_seen,
        "n_requested_unseen": args.n_unseen,
        "n_total_evaluated": len(records),
        "n_cache_hits": cache_hits,
        "prompt_template": _build_anonymized_prompt("<CAPTION>", "<PUBLISHED_AT_UTC>", [0] * HISTORY_K),
        "metrics": {
            "all": _compute_metrics(records),
            "seen": _compute_metrics(seen_records),
            "unseen": _compute_metrics(unseen_records),
        },
        "usage": {
            "total_input_tokens": total_in_tok,
            "total_output_tokens_raw": total_out_tok,
            "total_thought_tokens": total_thought_tok,
            "total_billed_output_tokens": billed_out_tok,
            "estimated_cost_intro_usd_through_2026_12_31": round(cost_intro_usd, 6),
            "estimated_cost_std_usd_from_2027_01_01": round(cost_std_usd, 6),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "records": records,
    }
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved LLM baseline report to {out_path}")


if __name__ == "__main__":
    main()
