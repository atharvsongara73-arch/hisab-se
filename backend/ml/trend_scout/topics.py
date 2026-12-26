"""Freeze 60+ gaming & tech-review topics strictly from seen creators' pre-final-test posts."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

TOPIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "was",
        "were", "have", "has", "had", "not", "but", "all", "can", "will", "just", "now",
        "out", "how", "why", "what", "who", "when", "where", "into", "over", "after",
        "new", "best", "top", "full", "live", "official", "video", "videos", "shorts",
        "short", "india", "indian", "hindi", "english", "part", "ep", "episode", "day",
        "days", "week", "year", "2020", "2021", "2022", "2023", "2024", "2025", "2026",
        "one", "two", "more", "most", "very", "got", "get", "make", "made", "first",
        "ever", "real", "only", "much", "than", "then", "also", "here", "there", "our",
        "their", "his", "her", "its", "about", "like", "know", "watch", "must", "dont",
        "didnt", "vs", "ft", "feat", "with", "my", "me", "in", "on", "of", "to", "at",
        "by", "is", "it", "be", "or", "as", "an", "so", "up", "no", "go", "we", "us",
        "mein", "kya", "hai", "hain", "aur", "nahi", "ka", "ki", "ke", "se", "ko", "par",
        "ye", "yeh", "kar", "karo", "sab", "ek", "bhi", "mera", "mere", "meri", "tum",
        "aap", "wala", "wali", "lelo", "dekho", "kheli", "khela", "bhai", "dosto", "guys",
        "channel", "subscribe", "check", "update", "series", "season", "chapter", "mode",
        "pro", "max", "plus", "mini", "ultra", "lite", "edition", "version", "under",
        "time", "big", "crazy", "insane", "epic", "funny", "op", "wtf", "omg", "rip",
        "don", "won", "didn", "isn", "aren", "couldn", "wouldn", "shouldn", "doesn",
        "every", "finally", "back", "ultimate", "biggest", "found", "end", "before",
        "better", "last", "use", "hidden", "super", "look", "need", "stop", "wait",
        "try", "thing", "things", "everything", "nothing", "something", "everyone",
        "actually", "really", "secret", "world", "play", "buy",
    }
)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#-]{2,}")


def _post_text_tokens(title: str, hashtags, tags) -> tuple[str, set[str]]:
    ht_str = " ".join(str(x).lstrip("#") for x in hashtags) if isinstance(hashtags, (list, tuple)) or hasattr(hashtags, "__iter__") and not isinstance(hashtags, str) else ""
    tg_str = " ".join(str(x) for x in tags) if isinstance(tags, (list, tuple)) or hasattr(tags, "__iter__") and not isinstance(tags, str) else ""
    combined = f"{title or ''} {ht_str} {tg_str}".lower()
    raw_tokens = [t.strip(".-#") for t in TOKEN_RE.findall(combined)]
    tokens = [
        t for t in raw_tokens
        if len(t) >= 3 and t not in TOPIC_STOPWORDS and not t.isdigit()
    ]
    return combined, set(tokens)


def build_and_save_topics(
    df_pre_test_seen: pd.DataFrame,
    output_path: Path,
    *,
    target_topics: int = 80,
    min_posts: int = 40,
    min_creators: int = 4,
    generated_before: str,
) -> dict:
    """Extract and freeze 60+ distinct keyword/bigram/hashtag topics strictly pre-final-test."""
    term_posts: Counter[str] = Counter()
    term_creators: dict[str, set[str]] = defaultdict(set)

    # First pass: count hashtags + meaningful unigrams + bigrams across seen pre-test posts
    for row in df_pre_test_seen[["channel_id", "title", "hashtags", "tags"]].itertuples(index=False):
        cid = str(row.channel_id)
        title = str(row.title or "")
        hashtags = row.hashtags if row.hashtags is not None else []
        tags = row.tags if row.tags is not None else []

        ht_clean = []
        if hasattr(hashtags, "__iter__") and not isinstance(hashtags, str):
            for h in hashtags:
                tok = str(h).lstrip("#").lower().strip()
                if len(tok) >= 3 and tok not in TOPIC_STOPWORDS and not tok.isdigit():
                    ht_clean.append(tok)

        title_toks = [
            t.strip(".-#")
            for t in TOKEN_RE.findall(title.lower())
            if len(t.strip(".-#")) >= 3 and t.strip(".-#") not in TOPIC_STOPWORDS and not t.isdigit()
        ]
        bigrams = [f"{title_toks[i]} {title_toks[i + 1]}" for i in range(len(title_toks) - 1)]

        tag_toks = []
        if hasattr(tags, "__iter__") and not isinstance(tags, str):
            for tg in list(tags)[:10]:
                t_low = str(tg).lower().strip()
                if 3 <= len(t_low) <= 24 and t_low not in TOPIC_STOPWORDS and not t_low.isdigit():
                    tag_toks.append(t_low)

        seen_in_post = set(title_toks) | set(bigrams) | set(ht_clean) | set(tag_toks)
        for term in seen_in_post:
            term_posts[term] += 1
            term_creators[term].add(cid)

    candidates = [
        (term, count, len(term_creators[term]))
        for term, count in term_posts.items()
        if count >= min_posts and len(term_creators[term]) >= min_creators
    ]
    # Prefer broad multi-creator topics (blend creator spread + post volume; mild bonus to bigrams)
    candidates.sort(
        key=lambda x: (x[2] * (1.15 if " " in x[0] else 1.0), x[1]),
        reverse=True,
    )

    topics: list[dict] = []
    used_norms: set[str] = set()
    for term, count, n_cr in candidates:
        norm = re.sub(r"[^a-z0-9]+", "", term)
        if not norm or norm in used_norms:
            continue
        # Skip redundant near-duplicates (e.g. exact plural 'phones' if 'phone' exists)
        if norm.endswith("s") and norm[:-1] in used_norms:
            continue
        used_norms.add(norm)
        slug = re.sub(r"[^a-z0-9]+", "_", term).strip("_")
        if any(t["topic_id"] == slug for t in topics):
            continue
        topics.append(
            {
                "topic_id": slug,
                "label": term,
                "terms": [term],
                "match_type": "bigram" if " " in term else "keyword_hashtag",
                "pre_test_post_count": int(count),
                "pre_test_creator_count": int(n_cr),
            }
        )
        if len(topics) >= target_topics:
            break

    # Safety fallback if strict thresholds returned < 60
    if len(topics) < 60:
        for term, count in term_posts.most_common(400):
            if count < 20 or len(term_creators[term]) < 2:
                continue
            norm = re.sub(r"[^a-z0-9]+", "", term)
            if not norm or norm in used_norms:
                continue
            used_norms.add(norm)
            slug = re.sub(r"[^a-z0-9]+", "_", term).strip("_")
            if any(t["topic_id"] == slug for t in topics):
                continue
            topics.append(
                {
                    "topic_id": slug,
                    "label": term,
                    "terms": [term],
                    "match_type": "bigram" if " " in term else "keyword_hashtag",
                    "pre_test_post_count": int(count),
                    "pre_test_creator_count": int(len(term_creators[term])),
                }
            )
            if len(topics) >= 75:
                break

    payload = {
        "generated_before": generated_before,
        "only_seen_creators": True,
        "topic_count": len(topics),
        "topics": topics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_topics(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["topics"])


def build_post_topic_membership(df: pd.DataFrame, topics: list[dict]) -> pd.DataFrame:
    """Return long DataFrame of (published_at, channel_id, video_id, topic_id). Multi-label allowed."""
    compiled = [
        (t["topic_id"], re.compile(r"(?<![a-z0-9])" + re.escape(t["terms"][0].lower()) + r"(?![a-z0-9])"))
        for t in topics
    ]
    rows: list[tuple] = []
    pub_vals = pd.to_datetime(df["published_at"], utc=True).tolist()
    cids = df["channel_id"].astype(str).tolist()
    vids = df["video_id"].astype(str).tolist()
    titles = df["title"].fillna("").astype(str).tolist()
    hashtags_col = df["hashtags"].tolist() if "hashtags" in df.columns else [[]] * len(df)
    tags_col = df["tags"].tolist() if "tags" in df.columns else [[]] * len(df)

    for pub, cid, vid, title, ht, tg in zip(pub_vals, cids, vids, titles, hashtags_col, tags_col):
        ht_str = " ".join(str(x).lstrip("#") for x in ht) if hasattr(ht, "__iter__") and not isinstance(ht, str) else ""
        tg_str = " ".join(str(x) for x in tg) if hasattr(tg, "__iter__") and not isinstance(tg, str) else ""
        doc = f"{title} {ht_str} {tg_str}".lower()
        for tid, pat in compiled:
            if pat.search(doc):
                rows.append((pub, cid, vid, tid))

    return pd.DataFrame(rows, columns=["published_at", "channel_id", "video_id", "topic_id"])
