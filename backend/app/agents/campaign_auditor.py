"""Campaign Auditor Agent: detects engagement anomalies and evaluates brief relevance."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.agents.base import AgentEnvelope, BaseAgent, CampaignContext
from app.core.constants import AgentStatus, RelevanceLabel
from app.ml.anomaly_model import score_creator_anomalies


@dataclass(frozen=True)
class CreatorAuditItem:
    """Anomaly & campaign-brief relevance verdict for one creator."""

    creator_id: str
    anomaly_score: float
    risk_level: str
    anomaly_flags: list[str]
    relevance_score: float
    relevance_label: str
    matched_topics: list[str]


@dataclass(frozen=True)
class CampaignAuditorOutput:
    """Batch auditor verdicts across candidate creators."""

    audits: list[CreatorAuditItem]


def _flatten_hashtags(raw) -> str:
    if isinstance(raw, list):
        return " ".join(str(tag).lstrip("#") for tag in raw)
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    try:
        parsed = json.loads(str(raw))
        if isinstance(parsed, list):
            return " ".join(str(tag).lstrip("#") for tag in parsed)
    except Exception:
        pass
    return str(raw).replace("#", " ")


def _relevance_label(score: float) -> str:
    if score >= 0.55:
        return RelevanceLabel.HIGH.value
    if score >= 0.30:
        return RelevanceLabel.MEDIUM.value
    if score >= 0.15:
        return RelevanceLabel.LOW.value
    return RelevanceLabel.IRRELEVANT.value


class CampaignAuditorAgent(BaseAgent):
    """Evaluates creator engagement integrity and textual/topic fit to a campaign brief."""

    name = "campaign_auditor"

    def __init__(
        self,
        *,
        medium_threshold: float = 0.45,
        high_threshold: float = 0.70,
    ) -> None:
        self.medium_threshold = medium_threshold
        self.high_threshold = high_threshold

    def _compute_relevance(
        self,
        creators_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        context: CampaignContext,
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        """Compute TF-IDF cosine similarity + category/topic match score per creator."""
        target_cats = {c.lower() for c in context.target_categories}
        target_topics = {t.lower() for t in context.target_topics}

        posts_by_creator = (
            {str(cid): g for cid, g in posts_df.groupby("creator_id")} if not posts_df.empty else {}
        )

        creator_ids: list[str] = []
        creator_docs: list[str] = []
        meta_boosts: list[float] = []
        matched_map: dict[str, list[str]] = {}

        for c in creators_df.to_dict(orient="records"):
            cid = str(c["creator_id"])
            primary_cat = str(c.get("primary_category", "")).lower()
            secondary_raw = c.get("secondary_categories", [])
            if isinstance(secondary_raw, str):
                try:
                    secondary = [str(s).lower() for s in json.loads(secondary_raw)]
                except Exception:
                    secondary = []
            else:
                secondary = [str(s).lower() for s in (secondary_raw or [])]

            g = posts_by_creator.get(cid)
            if g is not None and not g.empty:
                recent = g.sort_values("published_at").tail(25)
                captions = " ".join(recent["caption"].dropna().astype(str).tolist())
                hashtags = " ".join(recent["hashtags"].apply(_flatten_hashtags).tolist())
                topics_str = " ".join(recent["topic"].astype(str).str.replace("_", " ").tolist())
                posted_topics = set(recent["topic"].astype(str).str.lower().unique())
            else:
                captions = hashtags = topics_str = ""
                posted_topics = set()

            matched = sorted(posted_topics & target_topics)
            matched_map[cid] = matched

            doc = f"{primary_cat} {' '.join(secondary)} {topics_str} {hashtags} {captions}".strip()
            creator_ids.append(cid)
            creator_docs.append(doc if doc else primary_cat)

            cat_match = 0.0
            if primary_cat in target_cats:
                cat_match = 0.35
            elif any(sc in target_cats for sc in secondary):
                cat_match = 0.18
            topic_match = 0.25 * min(1.0, len(matched) / max(len(target_topics), 1)) if target_topics else 0.0
            meta_boosts.append(cat_match + topic_match)

        brief_doc = context.brief_document
        if brief_doc and creator_docs:
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english", max_features=4000)
                tfidf = vec.fit_transform([brief_doc, *creator_docs])
                sims = cosine_similarity(tfidf[0:1], tfidf[1:]).ravel()
                # Scale cosine similarity mildly so meaningful matches span [0, 0.55+]
                sim_scaled = np.clip(sims * 2.1, 0.0, 0.60)
            except ValueError:
                sim_scaled = np.zeros(len(creator_docs), dtype=float)
        else:
            sim_scaled = np.zeros(len(creator_docs), dtype=float)

        scores: dict[str, float] = {}
        for idx, cid in enumerate(creator_ids):
            scores[cid] = round(float(np.clip(sim_scaled[idx] + meta_boosts[idx], 0.0, 1.0)), 4)
        return scores, matched_map

    def run(
        self,
        creators_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        context: CampaignContext,
    ) -> AgentEnvelope[CampaignAuditorOutput]:
        start = time.perf_counter()
        warnings: list[str] = []

        if creators_df.empty:
            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                errors=["No candidate creators provided to CampaignAuditorAgent."],
                latency_ms=self._elapsed_ms(start),
            )

        try:
            anomaly_df = score_creator_anomalies(
                creators_df,
                posts_df,
                medium_threshold=self.medium_threshold,
                high_threshold=self.high_threshold,
            )
            anomaly_map = {
                str(r["creator_id"]): r for r in anomaly_df.to_dict(orient="records")
            }
            relevance_map, matched_map = self._compute_relevance(creators_df, posts_df, context)

            audits: list[CreatorAuditItem] = []
            for c in creators_df.to_dict(orient="records"):
                cid = str(c["creator_id"])
                anom = anomaly_map.get(cid)
                if anom is None:
                    a_score, risk, flags = 0.5, "unknown", ["missing_anomaly_record"]
                    warnings.append(f"Creator {cid} missing anomaly assessment; defaulted to unknown.")
                else:
                    a_score = float(anom["anomaly_score"])
                    risk = str(anom["risk_level"])
                    flags = list(anom["anomaly_flags"])

                rel_score = float(relevance_map.get(cid, 0.0))
                audits.append(
                    CreatorAuditItem(
                        creator_id=cid,
                        anomaly_score=round(a_score, 4),
                        risk_level=risk,
                        anomaly_flags=flags,
                        relevance_score=round(rel_score, 4),
                        relevance_label=_relevance_label(rel_score),
                        matched_topics=matched_map.get(cid, []),
                    )
                )

            status = AgentStatus.DEGRADED if warnings else AgentStatus.OK
            return AgentEnvelope(
                agent_name=self.name,
                status=status,
                payload=CampaignAuditorOutput(audits=audits),
                warnings=warnings,
                latency_ms=self._elapsed_ms(start),
            )
        except Exception as exc:
            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                payload=None,
                errors=[f"CampaignAuditorAgent failed: {exc}"],
                latency_ms=self._elapsed_ms(start),
            )
