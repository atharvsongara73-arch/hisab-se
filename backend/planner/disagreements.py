"""Deterministic agent disagreement detection with allowed resolution codes."""

from __future__ import annotations

from typing import Any

ALLOWED_RESOLUTION_CODES: dict[str, tuple[str, ...]] = {
    "intel_vs_auditor": (
        "PRIORITIZE_AUDITOR_EXCLUDE",
        "KEEP_WITH_RISK_PENALTY",
        "CAP_AT_ONE_POST",
    ),
    "trend_vs_intel": (
        "FOLLOW_INTEL_DOWNSIDE",
        "BLEND_TREND_AND_INTEL",
        "PRIORITIZE_TREND_UPSIDE",
    ),
    "fit_vs_reach": (
        "ENFORCE_BRIEF_FIT",
        "NOTE_REACH_TRADEOFF",
    ),
    "mega_cap_tradeoff": (
        "ENFORCE_MEGA_CAP",
    ),
}


def detect_disagreements(
    candidates: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    selected_ids: set[str],
    *,
    trust_threshold: float,
    max_mega_creators: int,
) -> list[dict[str, Any]]:
    """Deterministically surface meaningful conflicts between agents and default resolutions."""
    disagreements: list[dict[str, Any]] = []

    if candidates:
        mids = sorted(c["raw_mid_views"] for c in candidates)
        p75_mid = mids[min(len(mids) - 1, int(0.75 * len(mids)))]
    else:
        p75_mid = 0.0

    # 1. Influencer Intel vs Campaign Auditor: high predicted views, low trust / audit flags
    flagged_high_reach = [
        r for r in rejected
        if r.get("rejection_code") == "low_trust_score"
        and r.get("raw_mid_views", 0.0) >= p75_mid
        and r.get("raw_mid_views", 0.0) > 0.0
    ]
    if not flagged_high_reach:
        # Also catch any low-trust creator even if below p75
        flagged_high_reach = [
            r for r in rejected
            if r.get("rejection_code") == "low_trust_score" and r.get("raw_mid_views", 0.0) > 0.0
        ]
    for r in sorted(flagged_high_reach, key=lambda x: x.get("raw_mid_views", 0.0), reverse=True)[:2]:
        disagreements.append(
            {
                "conflict_type": "intel_vs_auditor",
                "creator_id": r["creator_id"],
                "agents_involved": ["influencer_intel", "campaign_auditor"],
                "evidence": {
                    "creator_id": r["creator_id"],
                    "predicted_mid_views": round(float(r.get("raw_mid_views", 0.0)), 1),
                    "trust_score": round(float(r.get("trust_score", 0.0)), 4),
                    "trust_threshold": round(float(trust_threshold), 4),
                    "audit_flags": list(r.get("audit_flags", [])),
                    "unit_cost_inr": int(r["unit_cost_inr"]),
                },
                "allowed_codes": list(ALLOWED_RESOLUTION_CODES["intel_vs_auditor"]),
                "resolution_code": "PRIORITIZE_AUDITOR_EXCLUDE",
                "summary": (
                    f"Influencer Intel projected {r.get('raw_mid_views', 0.0):,.0f} views/post for "
                    f"{r['creator_id']}, while Campaign Auditor scored trust={r.get('trust_score', 0.0):.2f} "
                    f"(< {trust_threshold:.2f}) with flags {r.get('audit_flags', [])}."
                ),
                "resolution": "PRIORITIZE_AUDITOR_EXCLUDE",
                "reason": (
                    f"Excluded {r['creator_id']} because trust_score={r.get('trust_score', 0.0):.2f} "
                    f"fell below the configured threshold {trust_threshold:.2f}."
                ),
            }
        )

    # 2. Trend Scout vs Influencer Intel: rising topic match vs negative predicted log ratio
    trend_intel_conflicts = [
        c for c in candidates
        if c["trend_delta"] > 0.03 and c["y_mid"] < -0.05
    ]
    trend_intel_conflicts.sort(key=lambda c: c["trend_delta"] - c["y_mid"], reverse=True)
    for c in trend_intel_conflicts[:2]:
        in_plan = c["creator_id"] in selected_ids
        code = "BLEND_TREND_AND_INTEL" if in_plan else "FOLLOW_INTEL_DOWNSIDE"
        disagreements.append(
            {
                "conflict_type": "trend_vs_intel",
                "creator_id": c["creator_id"],
                "agents_involved": ["trend_scout", "influencer_intel"],
                "evidence": {
                    "creator_id": c["creator_id"],
                    "trend_delta": round(float(c["trend_delta"]), 4),
                    "intel_y_mid": round(float(c["y_mid"]), 4),
                    "adjusted_mid_views": round(float(c["adj_mid_views"]), 1),
                    "selected": in_plan,
                },
                "allowed_codes": list(ALLOWED_RESOLUTION_CODES["trend_vs_intel"]),
                "resolution_code": code,
                "summary": (
                    f"Trend Scout sees positive topic momentum (delta=+{c['trend_delta']:.3f}) for "
                    f"{c['creator_id']}, while Influencer Intel forecasts below-usual views (y_mid={c['y_mid']:+.3f})."
                ),
                "resolution": code,
                "reason": (
                    "Applied multiplicative blend (1 + beta * trend_delta) to Intel's prediction; "
                    + (f"{c['creator_id']} remained competitive." if in_plan else f"{c['creator_id']} lost to stronger risk-adjusted peers.")
                ),
            }
        )

    # 3. Brief-fit vs raw reach: large follower creator excluded by fits_brief
    fit_rej = [
        r for r in rejected
        if r.get("rejection_code") in ("brief_fit_below_threshold", "avoid_list_blocked")
    ]
    fit_rej.sort(key=lambda r: r.get("followers", 0), reverse=True)
    if fit_rej:
        r = fit_rej[0]
        disagreements.append(
            {
                "conflict_type": "fit_vs_reach",
                "creator_id": r["creator_id"],
                "agents_involved": ["campaign_auditor", "optimizer"],
                "evidence": {
                    "creator_id": r["creator_id"],
                    "followers": int(r["followers"]),
                    "fit_score": round(float(r.get("fit_score", 0.0)), 4),
                    "rejection_code": r["rejection_code"],
                },
                "allowed_codes": list(ALLOWED_RESOLUTION_CODES["fit_vs_reach"]),
                "resolution_code": "ENFORCE_BRIEF_FIT",
                "summary": (
                    f"High-reach creator {r['creator_id']} ({r['followers']:,} followers) was blocked by "
                    f"fits_brief ({r['rejection_code']}, score={r.get('fit_score', 0.0):.3f})."
                ),
                "resolution": "ENFORCE_BRIEF_FIT",
                "reason": "Deterministic brand-relevance and avoid-list gate strictly overrides follower count.",
            }
        )

    # 4. Mega-creator cap tradeoff
    unselected_mega = [
        c for c in candidates
        if c["is_mega"] and c["creator_id"] not in selected_ids
    ]
    unselected_mega.sort(key=lambda c: c["value_per_inr"], reverse=True)
    selected_mega_cnt = sum(1 for c in candidates if c["is_mega"] and c["creator_id"] in selected_ids)
    if unselected_mega and selected_mega_cnt >= max_mega_creators:
        c = unselected_mega[0]
        disagreements.append(
            {
                "conflict_type": "mega_cap_tradeoff",
                "creator_id": c["creator_id"],
                "agents_involved": ["optimizer", "influencer_intel"],
                "evidence": {
                    "creator_id": c["creator_id"],
                    "followers": int(c["followers"]),
                    "max_mega_creators": int(max_mega_creators),
                    "selected_mega_count": int(selected_mega_cnt),
                    "adjusted_mid_views": round(float(c["adj_mid_views"]), 1),
                },
                "allowed_codes": list(ALLOWED_RESOLUTION_CODES["mega_cap_tradeoff"]),
                "resolution_code": "ENFORCE_MEGA_CAP",
                "summary": (
                    f"Mega creator {c['creator_id']} ({c['adj_mid_views']:,.0f} adj. views/post) was left out "
                    f"after hitting the max_mega_creators cap ({max_mega_creators})."
                ),
                "resolution": "ENFORCE_MEGA_CAP",
                "reason": f"Hard policy constraint limits 1M+ creators to at most {max_mega_creators}.",
            }
        )

    return disagreements
