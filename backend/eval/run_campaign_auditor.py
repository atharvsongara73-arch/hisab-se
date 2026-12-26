"""Train Campaign Auditor on dev seeds 1-200 and evaluate on held-out seeds 9001-9020.

Strict separation:
- Text encoder and tampering model are trained ONLY on `seen` creators using dev seeds 1-200.
- Blend weight (GB vs IsolationForest) is chosen strictly on an internal dev holdout
  (train seeds 1-160, internal val seeds 161-200), then refitted on seeds 1-200.
- Held-out evaluation seeds 9001-9020 are NEVER used during training or tuning.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from eval.splits import load_unseen_creators
from eval.tamper import DEV_SEEDS, EVAL_SEEDS, TamperIndex, generate_tamper_draw
from ml.campaign_auditor.features import (
    AUDITOR_FEATURE_COLS,
    AuditorTextEncoder,
    extract_creator_audit_features,
)
from ml.campaign_auditor.model import fit_auditor_ensemble

DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_MODEL_OUT = BACKEND_ROOT / "trained_models" / "campaign_auditor" / "auditor_bundle.joblib"
DEFAULT_RESULTS_OUT = BACKEND_ROOT / "results" / "campaign_auditor_eval.json"


def _build_draws_table(
    index: TamperIndex,
    seeds: tuple[int, ...],
    text_encoder: AuditorTextEncoder,
    clean_cache: dict[str, dict[str, float]],
) -> pd.DataFrame:
    rows: list[dict] = []
    for seed in seeds:
        draw = generate_tamper_draw(index, seed)
        for cid in draw.creator_ids:
            lbl = draw.labels[cid]
            if lbl is None:
                if cid not in clean_cache:
                    clean_cache[cid] = extract_creator_audit_features(draw.histories[cid], text_encoder)
                feats = clean_cache[cid]
            else:
                feats = extract_creator_audit_features(draw.histories[cid], text_encoder)
            rec = {"seed": int(seed), "channel_id": cid, "label": lbl or "clean", "is_tampered": int(lbl is not None)}
            rec.update(feats)
            rows.append(rec)
    return pd.DataFrame(rows)


def _score_draws(df: pd.DataFrame, anomaly_scores: np.ndarray, *, top_k: int = 10) -> dict:
    work = df[["seed", "channel_id", "label", "is_tampered"]].copy()
    work["score"] = anomaly_scores

    totals: list[int] = []
    by_type: dict[str, list[int]] = {
        "sudden_spike": [],
        "missing_history": [],
        "content_drift": [],
    }
    type_denoms: dict[str, list[int]] = {k: [] for k in by_type}

    for _seed, grp in work.groupby("seed", sort=True):
        flagged = grp.sort_values("score", ascending=False).head(top_k)
        totals.append(int(flagged["is_tampered"].sum()))
        for t in by_type:
            by_type[t].append(int((flagged["label"] == t).sum()))
            type_denoms[t].append(int((grp["label"] == t).sum()))

    return {
        "n_draws": int(len(totals)),
        "avg_caught_total": round(float(np.mean(totals)), 3),
        "std_caught_total": round(float(np.std(totals)), 3),
        "min_caught_total": int(np.min(totals)),
        "max_caught_total": int(np.max(totals)),
        "by_type": {
            t: {
                "avg_caught": round(float(np.mean(by_type[t])), 3),
                "avg_present": round(float(np.mean(type_denoms[t])), 3),
                "recall": round(float(np.mean(by_type[t]) / max(float(np.mean(type_denoms[t])), 1e-6)), 4),
            }
            for t in by_type
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Campaign Auditor.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--unseen-json", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--results-out", type=Path, default=DEFAULT_RESULTS_OUT)
    args = parser.parse_args()

    raw = pd.read_parquet(args.input)
    raw["channel_id"] = raw["channel_id"].astype(str)
    unseen_ids = set(load_unseen_creators(args.unseen_json))

    # Strict: fit text encoder and tampering classifier ONLY on seen creators
    seen_raw = raw[~raw["channel_id"].isin(unseen_ids)].copy()
    text_encoder = AuditorTextEncoder().fit(seen_raw["title"].fillna("").astype(str).tolist())

    seen_index = TamperIndex(seen_raw)
    full_index = TamperIndex(raw)

    assert set(DEV_SEEDS).isdisjoint(set(EVAL_SEEDS)), "Dev and eval seeds must be disjoint!"

    clean_cache: dict[str, dict[str, float]] = {}
    print(f"Generating dev draws ({len(DEV_SEEDS)} seeds on {len(seen_index.creator_ids)} seen creators)...")
    dev_df = _build_draws_table(seen_index, DEV_SEEDS, text_encoder, clean_cache)

    # Internal dev split for selecting GB/IsolationForest blend weight (NEVER touches EVAL_SEEDS!)
    tr_df = dev_df[dev_df["seed"] <= 160]
    va_df = dev_df[dev_df["seed"] > 160]

    best_w = 0.85
    best_va = -1.0
    blend_sweep = []
    base_ens = fit_auditor_ensemble(tr_df[AUDITOR_FEATURE_COLS], tr_df["is_tampered"].to_numpy(), gb_weight=1.0, seed=2027)
    gb_p_va, iso_p_va, _ = base_ens.predict_components(va_df[AUDITOR_FEATURE_COLS])
    for w in (0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00):
        comb = w * gb_p_va + (1.0 - w) * iso_p_va
        sc = _score_draws(va_df, comb)["avg_caught_total"]
        blend_sweep.append({"gb_weight": w, "internal_val_avg_caught": sc})
        if sc > best_va:
            best_va = sc
            best_w = w

    # Refit final ensemble on ALL dev seeds (1-200)
    final_ens = fit_auditor_ensemble(
        dev_df[AUDITOR_FEATURE_COLS],
        dev_df["is_tampered"].to_numpy(),
        gb_weight=best_w,
        seed=2027,
    )

    # Save frozen model bundle BEFORE scoring held-out seeds
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "ensemble": final_ens,
            "text_encoder": text_encoder,
            "feature_cols": AUDITOR_FEATURE_COLS,
            "dev_seeds": [int(DEV_SEEDS[0]), int(DEV_SEEDS[-1])],
            "trained_on": "seen_creators_only",
            "model_version": "auditor-hgb-iso-v1",
        },
        args.model_out,
    )

    # Evaluate on 20 held-out seeds (9001-9020) — full pool (per problem statement)
    print(f"Evaluating on held-out seeds {EVAL_SEEDS[0]}-{EVAL_SEEDS[-1]} ({len(full_index.creator_ids)} creators)...")
    eval_df = _build_draws_table(full_index, EVAL_SEEDS, text_encoder, clean_cache)
    _, _, eval_anom = final_ens.predict_components(eval_df[AUDITOR_FEATURE_COLS])
    agent_eval = _score_draws(eval_df, eval_anom)
    baseline_eval = _score_draws(eval_df, eval_df["jump_measure"].to_numpy(dtype=float))

    # Secondary diagnostic: held-out seeds restricted to seen creators only
    eval_seen_df = _build_draws_table(seen_index, EVAL_SEEDS, text_encoder, clean_cache)
    _, _, eval_seen_anom = final_ens.predict_components(eval_seen_df[AUDITOR_FEATURE_COLS])
    agent_eval_seen = _score_draws(eval_seen_df, eval_seen_anom)
    baseline_eval_seen = _score_draws(eval_seen_df, eval_seen_df["jump_measure"].to_numpy(dtype=float))

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_version": "auditor-hgb-iso-v1",
        "dev_seeds": [int(DEV_SEEDS[0]), int(DEV_SEEDS[-1])],
        "eval_seeds": [int(EVAL_SEEDS[0]), int(EVAL_SEEDS[-1])],
        "trained_on_seen_creators": len(seen_index.creator_ids),
        "eval_full_pool_creators": len(full_index.creator_ids),
        "selected_gb_weight": best_w,
        "internal_dev_blend_sweep": blend_sweep,
        "held_out_eval_full_pool": {
            "agent": agent_eval,
            "baseline_largest_jump": baseline_eval,
            "meets_target_ge_6_of_10": bool(agent_eval["avg_caught_total"] >= 6.0),
        },
        "held_out_eval_seen_only_diagnostic": {
            "agent": agent_eval_seen,
            "baseline_largest_jump": baseline_eval_seen,
        },
    }
    args.results_out.parent.mkdir(parents=True, exist_ok=True)
    args.results_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[AUDITOR] Held-out seeds 9001-9020 (full pool): "
        f"Agent={agent_eval['avg_caught_total']:.3f}/10 vs Jump-Baseline={baseline_eval['avg_caught_total']:.3f}/10 "
        f"(target >=6: {report['held_out_eval_full_pool']['meets_target_ge_6_of_10']})"
    )
    for t in ("sudden_spike", "missing_history", "content_drift"):
        a_t = agent_eval["by_type"][t]
        b_t = baseline_eval["by_type"][t]
        print(
            f"  - {t}: Agent={a_t['avg_caught']:.3f}/{a_t['avg_present']:.1f} "
            f"vs Baseline={b_t['avg_caught']:.3f}/{b_t['avg_present']:.1f}"
        )


if __name__ == "__main__":
    main()
