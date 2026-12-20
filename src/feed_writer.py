"""Dual v1 (Play Store backward-compatible) + slim v2 unified feed writers."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

from src.config import canonicalize_category
from src.landing_writer import write_landing_page


def estimate_read_time_sec(text: str) -> int:
    words = len((text or "").split())
    return max(30, int(round((words / 180.0) * 60)))


def make_story_id(date_str: str, cat_slug: str, url: str, index: int) -> str:
    raw = f"{date_str}|{cat_slug}|{url or index}|{index}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"{date_str}_{cat_slug}_{digest}"


def interleave_v2_stories(stories: List[Dict]) -> List[Dict]:
    """Interleaves stories across categories so the vertical Reels feed stays varied."""
    buckets: Dict[str, List[Dict]] = defaultdict(list)
    for st in stories:
        buckets[st["category"]].append(st)
    for items in buckets.values():
        items.sort(key=lambda x: x.get("sentiment_score", 0), reverse=True)
    ordered: List[Dict] = []
    added = True
    while added:
        added = False
        for items in buckets.values():
            if items:
                ordered.append(items.pop(0))
                added = True
    return ordered


def build_v2_feed_document(
    date_str: str,
    results_by_category: Dict[str, List[Dict]],
    category_summaries: Dict[str, Dict[str, str]],
    daily_quizzes: Optional[List[Dict]] = None,
) -> Dict:
    """
    Constructs the slim single-request v2 daily feed payload.
    Strips raw scraped `content` (~80% smaller payloads for mobile).
    """
    v2_stories: List[Dict] = []
    seen_urls = set()

    for display_cat, articles in results_by_category.items():
        _, cat_slug = canonicalize_category(display_cat)
        for idx, art in enumerate(articles):
            url = (art.get("url") or "").strip()
            if url and url.lower() in seen_urls:
                continue
            if url:
                seen_urls.add(url.lower())

            presentation = art.get("personality_presentation") or ""
            photo = art.get("photo") or (
                {"url": art.get("image_url"), "source": "ai", "mode": "ai"}
                if art.get("image_url")
                else {"url": None, "source": "editorial", "mode": "editorial"}
            )
            v2_stories.append({
                "id": make_story_id(date_str, cat_slug, url, idx),
                "date": date_str,
                "category": cat_slug,
                "title": art.get("personality_title") or art.get("title", ""),
                "title_fr": art.get("personality_title_fr") or "",
                "title_es": art.get("personality_title_es") or "",
                "hook": art.get("hook") or "",
                "hook_fr": art.get("hook_fr") or "",
                "hook_es": art.get("hook_es") or "",
                "presentation": presentation,
                "presentation_fr": art.get("personality_presentation_fr") or "",
                "presentation_es": art.get("personality_presentation_es") or "",
                "source": art.get("source") or "FeelGoodNews",
                "url": url,
                "published": art.get("published") or date_str,
                "sentiment_score": art.get("sentiment_score", 0.85),
                "reasoning": art.get("reasoning") or "",
                "read_time_sec": estimate_read_time_sec(presentation),
                "photo": photo,
            })

    return {
        "version": 2,
        "date": date_str,
        "generated_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "category_summaries": category_summaries,
        "daily_quizzes": daily_quizzes or [],
        "stories": interleave_v2_stories(v2_stories),
    }


def write_dual_outputs(
    output_dir: str,
    date_str: str,
    personality: Optional[str],
    results_by_category: Dict[str, List[Dict]],
    category_summaries: Dict[str, Dict[str, str]],
    daily_quizzes: Optional[List[Dict]] = None,
) -> Dict[str, str]:
    """
    Writes BOTH:
      1. Legacy v1 JSONs under `<output_dir>/data/{date}_{cat}.json`
         (mapping Culture & Arts + Everyday Heroes -> `other` for v1 Play Store clients)
      2. Slim unified v2 feed under `<output_dir>/data/v2/{date}_feed.json` and `latest.json`
    """
    data_dir = os.path.join(output_dir, "data")
    v2_dir = os.path.join(data_dir, "v2")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(v2_dir, exist_ok=True)

    written: Dict[str, str] = {}

    legacy_buckets: Dict[str, List[Dict]] = defaultdict(list)
    legacy_summaries: Dict[str, Dict[str, str]] = {}
    for display_cat, articles in results_by_category.items():
        if not articles:
            continue
        _, cat_slug = canonicalize_category(display_cat)
        legacy_slug = "other" if cat_slug in ("culture", "everyday_heroes") else cat_slug
        legacy_buckets[legacy_slug].extend(articles)
        if legacy_slug not in legacy_summaries and cat_slug in category_summaries:
            legacy_summaries[legacy_slug] = category_summaries[cat_slug]

    for legacy_slug, articles in legacy_buckets.items():
        if not articles:
            continue
        summaries = legacy_summaries.get(legacy_slug, {})
        legacy_path = os.path.join(data_dir, f"{date_str}_{legacy_slug}.json")
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "personality": personality,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "category": legacy_slug.replace("_", " ").title(),
                    "news_summary": summaries.get("en", ""),
                    "news_summary_fr": summaries.get("fr", ""),
                    "news_summary_es": summaries.get("es", ""),
                    "articles": articles,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        written[f"v1_{legacy_slug}"] = legacy_path
        print(f"✅ Saved v1 legacy: {legacy_path}")

    v2_doc = build_v2_feed_document(
        date_str, results_by_category, category_summaries, daily_quizzes=daily_quizzes
    )
    v2_dated_path = os.path.join(v2_dir, f"{date_str}_feed.json")
    v2_latest_path = os.path.join(v2_dir, "latest.json")
    for path, key in ((v2_dated_path, "v2_dated"), (v2_latest_path, "v2_latest")):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(v2_doc, f, ensure_ascii=False, indent=2)
        written[key] = path
        print(f"✅ Saved v2 feed: {path}")

    landing = write_landing_page(output_dir, v2_doc)
    written.update(landing)

    return written
