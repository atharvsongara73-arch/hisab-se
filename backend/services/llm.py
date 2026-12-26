"""Gemini LLM layer for HISAB SE (3 narrow jobs ONLY; never invents numbers).

Uses the official Gemini Interactions API (`POST /v1/interactions`) with `gemini-3.8-flash`:
1. parse_brief(brief_text) -> ParsedBrief (Pydantic validated, thinking_level="low")
2. resolve_disagreement(evidence_dict) -> {resolution_code, reason} (thinking_level="low")
3. classify_chat_action(message, context) + narrate_chat_answer(message, action, computed)

Safety, pricing & reproducibility:
- Reads GEMINI_API_KEY from environment / backend/.env (never prints or logs it).
- Price table (per 1M tokens, reasoning/thought tokens counted as output tokens;
  verified against official Google AI Studio pricing docs on 2026-12-26):
    * intro_through_2026_12_31: $0.75 input / $3.75 output
    * standard_from_2027_01_01: $1.50 input / $7.50 output
- Caches responses on disk by SHA-256(model, thinking_level, max_output_tokens, prompt).
- Verifies EVERY number in LLM-generated chat replies appears in computed results;
  regenerates once if ungrounded; otherwise returns deterministic template text.
- Falls back cleanly to deterministic parsing/templates if GEMINI_API_KEY is missing or HTTP fails.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger("hisab_se.llm")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = BACKEND_ROOT / "data" / "cache" / "llm"

# Load .env safely without ever printing values
load_dotenv(BACKEND_ROOT / ".env", override=False)

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"

# Official verified pricing for gemini-3.8-flash (aistudio.google.com/docs/pricing#gemini-3.8-flash)
GEMINI_PRICE_TABLE: dict[str, dict[str, float]] = {
    "intro_through_2026_12_31": {
        "input_per_1m": float(os.getenv("GEMINI_INPUT_PRICE_PER_1M", "0.75")),
        "output_per_1m": float(os.getenv("GEMINI_OUTPUT_PRICE_PER_1M", "3.75")),
    },
    "standard_from_2027_01_01": {
        "input_per_1m": float(os.getenv("GEMINI_STD_INPUT_PRICE_PER_1M", "1.50")),
        "output_per_1m": float(os.getenv("GEMINI_STD_OUTPUT_PRICE_PER_1M", "7.50")),
    },
}

# gemini-3.8-flash does NOT support thinking_level="minimal"; lowest supported level is "low".
LOWEST_THINKING_LEVEL = "low"
CAP_PARSE_BRIEF_TOKENS = 512
CAP_CLASSIFY_CHAT_TOKENS = 512
CAP_DISAGREEMENT_TOKENS = 768
CAP_NARRATE_TOKENS = 768


def get_llm_timeout_seconds() -> float:
    """Interactive app per-call timeout (env: LLM_TIMEOUT_SECONDS, default 12s)."""
    raw = os.getenv("LLM_TIMEOUT_SECONDS", "12").strip()
    try:
        return max(0.1, float(raw))
    except ValueError:
        return 12.0


def get_llm_max_retries() -> int:
    """Interactive app max retries on non-timeout/non-5xx errors (env: LLM_MAX_RETRIES, default 1)."""
    raw = os.getenv("LLM_MAX_RETRIES", "1").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 1


class ParsedBrief(BaseModel):
    goal: str = "Maximize expected campaign views within budget and risk constraints"
    audience: str | None = None
    topics: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)
    limits: dict[str, Any] = Field(default_factory=dict)


class ChatAction(BaseModel):
    action: Literal["explain_creator", "why_not", "replan", "risk_ranking", "summary"] = "summary"
    creator_id: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)


@dataclass
class LLMUsageTracker:
    model: str = "deterministic-fallback"
    input_tokens: int = 0
    output_tokens: int = 0          # includes thought/reasoning tokens billed at output rate
    thought_tokens: int = 0
    total_cost_usd: float = 0.0     # intro rate through 2026-12-31
    standard_cost_usd_2027: float = 0.0  # standard rate from 2027-01-01
    llm_ms: int = 0
    calls: int = 0
    cache_hits: int = 0
    used_live_llm: bool = False
    fell_back: bool = False
    _first_live_call_mono: float | None = None
    logs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def llm_used(self) -> bool:
        """True only when Gemini served the turn without triggering a timeout/5xx/error fallback."""
        return bool(self.used_live_llm and not self.fell_back)

    def mark_fallback(self) -> None:
        self.fell_back = True

    def remaining_turn_budget_s(self, per_call_timeout_s: float) -> float:
        """Cap aggregate interactive LLM latency per turn (<= ~15s at default 12s timeout)."""
        if self._first_live_call_mono is None:
            self._first_live_call_mono = time.monotonic()
        cap_s = min(per_call_timeout_s + 2.5, 14.5) if per_call_timeout_s <= 12.0 else per_call_timeout_s + 3.0
        return cap_s - (time.monotonic() - self._first_live_call_mono)

    def record(
        self,
        *,
        job: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thought_tokens: int,
        cost_intro_usd: float,
        cost_std_usd: float,
        latency_ms: int,
        cache_hit: bool,
        live: bool,
    ) -> None:
        self.calls += 1
        self.input_tokens += int(input_tokens)
        self.output_tokens += int(output_tokens)
        self.thought_tokens += int(thought_tokens)
        self.total_cost_usd += float(cost_intro_usd)
        self.standard_cost_usd_2027 += float(cost_std_usd)
        self.llm_ms += int(latency_ms)
        if cache_hit:
            self.cache_hits += 1
        if live:
            self.used_live_llm = True
            self.model = model
        entry = {
            "job": job,
            "model": model,
            "input_tokens": int(input_tokens),
            "output_tokens_incl_thought": int(output_tokens),
            "thought_tokens": int(thought_tokens),
            "cost_intro_usd": round(float(cost_intro_usd), 6),
            "cost_std_2027_usd": round(float(cost_std_usd), 6),
            "latency_ms": int(latency_ms),
            "cache_hit": cache_hit,
        }
        self.logs.append(entry)
        logger.info(
            "llm_call job=%s model=%s in=%d out=%d thought=%d intro=$%.6f std2027=$%.6f ms=%d hit=%s",
            job, model, input_tokens, output_tokens, thought_tokens, cost_intro_usd, cost_std_usd, latency_ms, cache_hit,
        )

    def to_cost_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "total_cost_usd": round(float(self.total_cost_usd), 6),
            "is_mock": False,
            "llm_used": self.llm_used,
        }


def _get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key.upper().startswith(("PASTE_", "YOUR_")):
        return ""
    return key


def _extract_json_block(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_interaction_output_text(payload: dict[str, Any]) -> str:
    """Extract trailing model_output text from an Interactions API v1 response."""
    steps = payload.get("steps") or []
    chunks: list[str] = []
    for step in reversed(steps):
        if step.get("type") != "model_output":
            if chunks:
                break
            continue
        step_texts = [
            str(item.get("text", ""))
            for item in (step.get("content") or [])
            if item.get("type") == "text" and item.get("text") is not None
        ]
        if step_texts:
            chunks.insert(0, "".join(step_texts))
    return "".join(chunks)


def _compute_dual_costs(in_tok: int, billed_out_tok: int) -> tuple[float, float]:
    intro = GEMINI_PRICE_TABLE["intro_through_2026_12_31"]
    std = GEMINI_PRICE_TABLE["standard_from_2027_01_01"]
    c_intro = (in_tok / 1_000_000.0) * intro["input_per_1m"] + (billed_out_tok / 1_000_000.0) * intro["output_per_1m"]
    c_std = (in_tok / 1_000_000.0) * std["input_per_1m"] + (billed_out_tok / 1_000_000.0) * std["output_per_1m"]
    return c_intro, c_std


def _call_gemini_cached(
    prompt: str,
    *,
    job: str,
    tracker: LLMUsageTracker,
    model: str = DEFAULT_GEMINI_MODEL,
    thinking_level: str = LOWEST_THINKING_LEVEL,
    max_output_tokens: int = CAP_NARRATE_TOKENS,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> str | None:
    """Invoke Gemini Interactions API (`POST /v1/interactions`) with disk prompt-hash cache.

    Never prints or logs API keys. Omits deprecated Gemini 2.x sampling params (temperature/top_p/top_k).
    Counts thought/reasoning tokens as output tokens.
    Interactive safety: reads LLM_TIMEOUT_SECONDS (default 12) and LLM_MAX_RETRIES (default 1).
    Falls back immediately on timeout or 5xx and marks tracker.fell_back=True (llm_used=False)
    so a chat turn stays under ~15 seconds.
    """
    api_key = _get_api_key()
    if not api_key or tracker.fell_back:
        return None

    cache_key_str = f"{model}\n{thinking_level}\n{max_output_tokens}\n{prompt}"
    digest = hashlib.sha256(cache_key_str.encode("utf-8")).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{digest}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            tracker.record(
                job=job,
                model=cached.get("model", model),
                input_tokens=0,
                output_tokens=0,
                thought_tokens=0,
                cost_intro_usd=0.0,
                cost_std_usd=0.0,
                latency_ms=0,
                cache_hit=True,
                live=True,
            )
            return str(cached["text"])
        except Exception:
            pass

    timeout_s = get_llm_timeout_seconds()
    max_retries = get_llm_max_retries()
    remaining_s = tracker.remaining_turn_budget_s(timeout_s)
    if remaining_s <= 0.15:
        logger.warning("Interactive LLM turn budget exhausted before job=%s; falling back immediately.", job)
        tracker.mark_fallback()
        return None

    url = "https://generativelanguage.googleapis.com/v1/interactions"
    body = {
        "model": model,
        "input": prompt,
        "store": False,
        "generation_config": {
            "thinking_level": thinking_level,
            "max_output_tokens": int(max_output_tokens),
        },
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    t0 = time.perf_counter()
    payload: dict[str, Any] | None = None

    for attempt in range(max_retries + 1):
        rem = tracker.remaining_turn_budget_s(timeout_s)
        if rem <= 0.15:
            logger.warning("Interactive LLM turn budget exhausted for job=%s; falling back immediately.", job)
            tracker.mark_fallback()
            return None
        call_timeout = min(timeout_s, rem)
        try:
            with httpx.Client(timeout=call_timeout) as client:
                resp = client.post(url, headers=headers, json=body)
            if resp.status_code >= 500:
                logger.warning(
                    "Gemini Interactions returned HTTP %d for job=%s; falling back immediately.",
                    resp.status_code,
                    job,
                )
                tracker.mark_fallback()
                return None
            if resp.status_code == 429 and attempt < max_retries:
                rem_after = tracker.remaining_turn_budget_s(timeout_s)
                if rem_after > 0.5:
                    time.sleep(min(0.25, rem_after - 0.25))
                    continue
                tracker.mark_fallback()
                return None
            resp.raise_for_status()
            payload = resp.json()
            break
        except httpx.TimeoutException:
            logger.warning(
                "Gemini Interactions timed out after %.1fs for job=%s; falling back immediately.",
                call_timeout,
                job,
            )
            tracker.mark_fallback()
            return None
        except httpx.TransportError as exc:
            if attempt < max_retries and tracker.remaining_turn_budget_s(timeout_s) > 0.5:
                logger.warning("Gemini transport error (%s) for job=%s; retrying once.", type(exc).__name__, job)
                time.sleep(0.2)
                continue
            logger.warning("Gemini transport error (%s) for job=%s; falling back.", type(exc).__name__, job)
            tracker.mark_fallback()
            return None
        except Exception as exc:
            logger.warning("Gemini Interactions failed for job=%s (%s); falling back.", job, type(exc).__name__)
            tracker.mark_fallback()
            return None

    if payload is None:
        tracker.mark_fallback()
        return None

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    text = _extract_interaction_output_text(payload)
    if not text:
        tracker.mark_fallback()
        return None

    usage = payload.get("usage") or {}
    in_tok = int(usage.get("total_input_tokens", 0))
    raw_out_tok = int(usage.get("total_output_tokens", 0))
    thought_tok = int(usage.get("total_thought_tokens", 0))
    # Count reasoning/thought tokens as output tokens per official pricing rules
    billed_out_tok = raw_out_tok + thought_tok
    c_intro, c_std = _compute_dual_costs(in_tok, billed_out_tok)

    try:
        cache_file.write_text(
            json.dumps({
                "model": model,
                "text": text,
                "in_tok": in_tok,
                "out_tok": raw_out_tok,
                "thought_tok": thought_tok,
            }),
            encoding="utf-8",
        )
    except Exception:
        pass

    tracker.record(
        job=job,
        model=model,
        input_tokens=in_tok,
        output_tokens=billed_out_tok,
        thought_tokens=thought_tok,
        cost_intro_usd=c_intro,
        cost_std_usd=c_std,
        latency_ms=elapsed_ms,
        cache_hit=False,
        live=True,
    )
    return text


# ---------------------------------------------------------------------------
# Deterministic parsers (always used as fallback and safety net)
# ---------------------------------------------------------------------------

def _parse_inr_amount(text: str) -> int | None:
    m_lakh = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|\bL\b)", text, flags=re.IGNORECASE)
    if m_lakh:
        return int(round(float(m_lakh.group(1)) * 100_000))
    m_amt = re.search(r"(?:rs\.?|inr|₹)?\s*(\d{1,3}(?:,\d{2,3})+|\d{5,8})", text, flags=re.IGNORECASE)
    if m_amt:
        return int(m_amt.group(1).replace(",", ""))
    return None


def _deterministic_parse_brief(brief_text: str) -> ParsedBrief:
    low = brief_text.lower()
    known_topics = [
        "smartphone", "phone", "camera", "battery", "laptop", "review", "unboxing",
        "gaming", "bgmi", "gta", "minecraft", "free fire", "valorant", "esports",
        "pc", "earbuds", "audio", "iphone", "samsung", "oneplus", "realme",
    ]
    topics = [t for t in known_topics if re.search(rf"\b{re.escape(t)}\b", low)]
    avoid: list[str] = []
    for pat in (r"\bavoid\s+([a-z0-9_-]+)", r"\bexclude\s+([a-z0-9_-]+)", r"\bno\s+(gambling|betting|casino|nsfw|crypto|scam)"):
        for m in re.finditer(pat, low):
            term = m.group(1).strip()
            if term not in ("any", "the", "mega", "1m") and term not in avoid:
                avoid.append(term)
    limits: dict[str, Any] = {}
    if re.search(r"\bno\s+1m|\bavoid\s+1m|\bno\s+mega|\bavoid\s+mega", low):
        limits["max_mega_creators"] = 0
    m_posts = re.search(r"max(?:imum)?\s+posts?(?:\s+per\s+creator)?\s*(?:=|:|to)?\s*(\d+)", low)
    if m_posts:
        limits["max_posts_per_creator"] = int(m_posts.group(1))
    m_aud = re.search(r"(?:audience|for)\s+(indian\s+[a-z0-9\s-]{3,30}|gamers|students|developers|tech enthusiasts|youth)", low)
    audience = m_aud.group(1).strip() if m_aud else None
    return ParsedBrief(
        goal=brief_text.strip()[:200] or "Maximize expected views within budget",
        audience=audience,
        topics=topics,
        avoid=avoid,
        limits=limits,
    )


def _deterministic_classify_chat(message: str, known_creator_ids: list[str]) -> ChatAction:
    msg = message.strip()
    low = msg.lower()

    matched_cid = None
    for cid in known_creator_ids:
        if cid.lower() in low or (len(cid) >= 8 and cid[-8:].lower() in low):
            matched_cid = cid
            break

    if re.search(r"\bwhy\s+not\b|\bwhy\s+wasn['’]?t\b|\bwhy\s+excluded\b|\bwhy\s+rejected\b", low):
        if matched_cid is None:
            m = re.search(r"(?:creator|channel)\s+([A-Za-z0-9_-]+)", msg, flags=re.IGNORECASE)
            if m:
                matched_cid = m.group(1)
        return ChatAction(action="why_not", creator_id=matched_cid)

    if re.search(r"riskiest|most risky|highest risk|risk ranking|least trusted|audit flags", low):
        return ChatAction(action="risk_ranking")

    overrides: dict[str, Any] = {}
    if re.search(r"budget|cut\s+the\s+budget|reduce.*budget|lower.*budget|set.*budget|rs\.?|inr|₹|lakh", low):
        amt = _parse_inr_amount(msg)
        if amt is not None and amt >= 5_000:
            overrides["budget_inr"] = amt

    m_posts = re.search(r"max(?:imum)?\s*posts?(?:\s*per\s*creator)?\s*(?:=|:|to|is)?\s*(\d+)", low)
    if m_posts:
        overrides["max_posts_per_creator"] = max(1, int(m_posts.group(1)))

    m_mega = re.search(r"max(?:imum)?\s*(?:mega|1m\+?)\s*(?:creators?)?\s*(?:=|:|to|is)?\s*(\d+)", low)
    if m_mega:
        overrides["max_mega_creators"] = max(0, int(m_mega.group(1)))
    elif re.search(r"no\s+1m|avoid\s+1m|no\s+mega|avoid\s+mega|without\s+mega", low):
        overrides["max_mega_creators"] = 0

    m_min_c = re.search(r"min(?:imum)?\s*creators?\s*(?:=|:|to|is)?\s*(\d+)", low)
    if m_min_c:
        overrides["min_creators"] = max(1, int(m_min_c.group(1)))

    if re.search(r"\bremove\b|\bdrop\b|\bexclude\b|\bban\b", low):
        if matched_cid is not None:
            overrides["removed_creators"] = [matched_cid]
        else:
            m = re.search(r"(?:remove|drop|exclude)\s+(?:creator|channel)?\s*([A-Za-z0-9_-]{3,})", msg, flags=re.IGNORECASE)
            if m:
                tok = m.group(1)
                if tok.startswith("UC") or any(tok.lower() in c.lower() for c in known_creator_ids):
                    overrides["removed_creators"] = [tok]
                else:
                    overrides["avoid_terms"] = [tok.lower()]

    if re.search(r"\bavoid\b", low):
        for m in re.finditer(r"\bavoid\s+([a-z0-9_-]+)", low):
            t = m.group(1)
            if t not in ("mega", "1m", "creator", "channel"):
                overrides.setdefault("avoid_terms", []).append(t)

    if overrides:
        return ChatAction(action="replan", overrides=overrides)

    if matched_cid is not None and re.search(r"explain|why|about|details|tell me", low):
        return ChatAction(action="explain_creator", creator_id=matched_cid)

    return ChatAction(action="summary")


# ---------------------------------------------------------------------------
# Public 3-job API
# ---------------------------------------------------------------------------

def parse_brief(brief_text: str, tracker: LLMUsageTracker) -> ParsedBrief:
    prompt = (
        "Extract structured campaign intent from the brief below as strict JSON ONLY.\n"
        "Rules: audience must contain ONLY what is explicitly stated (else null). Never invent numbers.\n"
        'Schema: {"goal": str, "audience": str|null, "topics": [str], "avoid": [str], "limits": {}}\n\n'
        f"Brief: {brief_text}"
    )
    raw = _call_gemini_cached(
        prompt,
        job="parse_brief",
        tracker=tracker,
        thinking_level=LOWEST_THINKING_LEVEL,
        max_output_tokens=CAP_PARSE_BRIEF_TOKENS,
    )
    if raw:
        obj = _extract_json_block(raw)
        if obj:
            try:
                return ParsedBrief.model_validate(obj)
            except Exception:
                pass
    return _deterministic_parse_brief(brief_text)


def resolve_disagreement(
    disagreement: dict[str, Any],
    tracker: LLMUsageTracker,
) -> dict[str, Any]:
    """Ask LLM to choose one allowed resolution code from structured evidence ONLY."""
    allowed = list(disagreement.get("allowed_codes", []))
    default_code = str(disagreement.get("resolution_code", allowed[0] if allowed else "ENFORCE_POLICY"))
    default_reason = str(disagreement.get("reason", "Resolved by deterministic policy."))
    if not allowed:
        return {"resolution_code": default_code, "reason": default_reason}

    prompt = (
        "You are settling a disagreement between campaign-planning agents using ONLY the structured evidence below.\n"
        "Never invent any numbers. Pick EXACTLY one resolution_code from allowed_codes and write a 1-sentence reason.\n"
        'Return strict JSON ONLY: {"resolution_code": str, "reason": str}\n\n'
        f"conflict_type: {disagreement.get('conflict_type')}\n"
        f"allowed_codes: {json.dumps(allowed)}\n"
        f"evidence: {json.dumps(disagreement.get('evidence', {}))}"
    )
    raw = _call_gemini_cached(
        prompt,
        job="resolve_disagreement",
        tracker=tracker,
        thinking_level=LOWEST_THINKING_LEVEL,
        max_output_tokens=CAP_DISAGREEMENT_TOKENS,
    )
    if raw:
        obj = _extract_json_block(raw)
        if obj and str(obj.get("resolution_code", "")) in allowed and obj.get("reason"):
            return {
                "resolution_code": str(obj["resolution_code"]),
                "reason": str(obj["reason"]).strip()[:300],
            }
    return {"resolution_code": default_code, "reason": default_reason}


def classify_chat_action(
    message: str,
    known_creator_ids: list[str],
    tracker: LLMUsageTracker,
) -> ChatAction:
    prompt = (
        "Classify the campaign manager's message into strict JSON ONLY.\n"
        'Allowed actions: "explain_creator", "why_not", "replan", "risk_ranking", "summary".\n'
        "Optional overrides keys: budget_inr (int), max_posts_per_creator (int), max_mega_creators (int), "
        "min_creators (int), removed_creators ([str]), avoid_terms ([str]).\n"
        'Schema: {"action": str, "creator_id": str|null, "overrides": {}}\n'
        f"Known creator IDs (sample): {json.dumps(known_creator_ids[:40])}\n"
        f"Message: {message}"
    )
    raw = _call_gemini_cached(
        prompt,
        job="classify_chat",
        tracker=tracker,
        thinking_level=LOWEST_THINKING_LEVEL,
        max_output_tokens=CAP_CLASSIFY_CHAT_TOKENS,
    )
    if raw:
        obj = _extract_json_block(raw)
        if obj:
            try:
                parsed = ChatAction.model_validate(obj)
                det = _deterministic_classify_chat(message, known_creator_ids)
                if parsed.action == "summary" and det.action != "summary":
                    return det
                return parsed
            except Exception:
                pass
    return _deterministic_classify_chat(message, known_creator_ids)


# ---------------------------------------------------------------------------
# Strict number-grounding checker for /chat narration
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")


def _extract_numeric_values(text: str) -> list[float]:
    vals: list[float] = []
    for tok in _NUM_RE.findall(text):
        cleaned = tok.replace(",", "")
        try:
            vals.append(float(cleaned))
        except ValueError:
            continue
    return vals


def _collect_allowed_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        out.add(round(v, 4))
        out.add(float(round(v)))
        out.add(float(int(v)))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_allowed_numbers(v, out)
    elif isinstance(obj, str):
        for v in _extract_numeric_values(obj):
            out.add(round(v, 4))
            out.add(float(round(v)))


def verify_numbers_grounded(reply_text: str, computed_payload: dict[str, Any]) -> tuple[bool, list[float]]:
    allowed: set[float] = set()
    _collect_allowed_numbers(computed_payload, allowed)
    ungrounded: list[float] = []
    for val in _extract_numeric_values(reply_text):
        rv = round(val, 4)
        if rv in allowed or float(round(val)) in allowed:
            continue
        if any(abs(val - a) <= max(0.01, 0.001 * abs(a)) for a in allowed if a != 0):
            continue
        ungrounded.append(val)
    return (len(ungrounded) == 0), ungrounded


def _template_chat_answer(action: ChatAction, computed: dict[str, Any]) -> str:
    act = action.action
    if act == "why_not":
        rec = computed.get("rejected_creator")
        if rec:
            return (
                f"Creator {rec['creator_id']} was not included: {rec['reason']} "
                f"(unit cost INR {rec.get('unit_cost_inr', 0):,})."
            )
        if computed.get("is_selected"):
            sel = computed["selected_creator"]
            return (
                f"Creator {sel['creator_id']} IS in the current plan with {sel['posts']} post(s) "
                f"at INR {sel['cost']:,} total cost."
            )
        return f"Creator '{action.creator_id}' was not found in the active campaign pool."

    if act == "risk_ranking":
        top = computed.get("riskiest_creators", [])
        if not top:
            return "No audited risk rankings are available for this plan."
        parts = [
            f"{i+1}. {r['creator_id']} (risk={r['risk_score']}, flags={','.join(r['audit_flags']) or 'none'})"
            for i, r in enumerate(top[:5])
        ]
        return "Riskiest creators in the pool: " + "; ".join(parts) + "."

    if act == "explain_creator":
        sel = computed.get("selected_creator")
        if sel:
            return (
                f"Creator {sel['creator_id']}: {sel['posts']} post(s), cost INR {sel['cost']:,}, "
                f"expected views mid {sel['expected_result']['mid']:,.0f} "
                f"(range {sel['expected_result']['low']:,.0f} to {sel['expected_result']['high']:,.0f}), "
                f"risk={sel['risk']['score']}."
            )

    if computed.get("infeasibility_explanation"):
        return f"No feasible plan found under current constraints: {computed['infeasibility_explanation']}"

    return (
        f"Updated plan v{computed.get('plan_version', 1)}: "
        f"{computed.get('selected_count', 0)} creator(s), "
        f"total cost INR {computed.get('total_cost_inr', 0):,} / budget INR {computed.get('budget_inr', 0):,}, "
        f"expected views mid {computed.get('expected_mid', 0):,.0f}, "
        f"all constraints satisfied: {computed.get('all_satisfied', False)}."
    )


def narrate_chat_answer(
    message: str,
    action: ChatAction,
    computed: dict[str, Any],
    tracker: LLMUsageTracker,
) -> str:
    """Write grounded answer text; verify every number; regenerate once; else template fallback."""
    base_prompt = (
        "Write a concise 2-sentence response to the campaign manager using ONLY the computed JSON facts below.\n"
        "CRITICAL: Do NOT invent, estimate, or alter ANY number. Every number you write MUST appear verbatim in the JSON.\n\n"
        f"Manager message: {message}\n"
        f"Action: {action.action}\n"
        f"Computed JSON: {json.dumps(computed)}"
    )
    for attempt in range(2):
        prompt = base_prompt if attempt == 0 else (
            base_prompt + "\nWARNING: Your previous draft contained ungrounded numbers. Copy ONLY numbers present in Computed JSON."
        )
        raw = _call_gemini_cached(
            prompt,
            job="narrate_chat",
            tracker=tracker,
            thinking_level=LOWEST_THINKING_LEVEL,
            max_output_tokens=CAP_NARRATE_TOKENS,
        )
        if not raw:
            break
        ok, _bad = verify_numbers_grounded(raw, computed)
        if ok:
            return raw.strip()
    return _template_chat_answer(action, computed)
