#!/usr/bin/env python3
"""
Fast offline artwork regenerator for FeelGoodNews.

Reuses already-fetched stories (from staging_public/data/v2/latest.json or public/data/)
to test image prompts and FLUX.1 artwork in seconds WITHOUT scraping RSS feeds or
re-summarizing articles.

Usage:
  python regenerate_images.py                       # regenerate all stories in staging_public
  python regenerate_images.py --limit 4             # regenerate first 4 stories only
  python regenerate_images.py --from-public --limit 6   # pull stories from latest public/data/ into staging_public
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, List

from preview_feed import build_feed_preview_html
from src.config import Settings, canonicalize_category
from src.llm_analyzer import LLMAnalyzer
from src.models import NewsArticle
from src.photo_fetcher import SustainablePhotoFetcher


def _load_v1_public_stories(public_data_dir: str) -> Dict:
    """Builds an in-memory v2-like feed dict from the latest date's v1 JSONs in public/data/."""
    files = glob.glob(os.path.join(public_data_dir, "*_*.json"))
    dates = []
    for f in files:
        m = re.match(r"^(\d{4}-\d{2}-\d{2})_", os.path.basename(f))
        if m:
            dates.append(m.group(1))
    if not dates:
        raise FileNotFoundError(f"No dated v1 JSON files found in {public_data_dir}")
    latest_date = sorted(set(dates))[-1]
    stories: List[Dict] = []
    for path in sorted(glob.glob(os.path.join(public_data_dir, f"{latest_date}_*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for art in payload.get("articles", []):
            cat_label, cat_slug = canonicalize_category(art.get("category") or payload.get("category") or "Other")
            stories.append(
                {
                    "id": f"{latest_date}_{cat_slug}_{len(stories)}",
                    "category": cat_label,
                    "category_slug": cat_slug,
                    "title": art.get("personality_title") or art.get("title") or "",
                    "title_fr": art.get("personality_title_fr") or "",
                    "title_es": art.get("personality_title_es") or "",
                    "hook": art.get("summary") or "",
                    "hook_fr": "",
                    "hook_es": "",
                    "presentation": art.get("personality_presentation") or art.get("summary") or "",
                    "presentation_fr": art.get("personality_presentation_fr") or "",
                    "presentation_es": art.get("personality_presentation_es") or "",
                    "source": art.get("source") or "",
                    "url": art.get("url") or "",
                    "published": art.get("published") or latest_date,
                    "photo": {"url": art.get("image_url") or "", "source": "ai", "mode": "ai"},
                }
            )
    return {
        "version": 2,
        "date": latest_date,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stories": stories,
        "daily_quizzes": [],
    }


def regenerate_images(
    output_dir: str = "staging_public",
    feed_path: str | None = None,
    from_public: bool = False,
    limit: int | None = None,
    model: str | None = None,
) -> str:
    settings = Settings.from_env(output_dir=output_dir)
    if not settings.cf_api_token or not settings.cf_account_id:
        raise RuntimeError(
            "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must be set (in .env or shell) to generate AI images."
        )

    target_model = model or settings.cf_image_model
    analyzer = LLMAnalyzer(
        openai_api_key=settings.openai_api_key,
        model=settings.openai_model,
        cf_api_token=settings.cf_api_token,
        cf_account_id=settings.cf_account_id,
        cf_image_model=target_model,
    )
    photo_fetcher = SustainablePhotoFetcher(
        unsplash_access_key=settings.unsplash_access_key,
        pexels_api_key=settings.pexels_api_key,
        registry_path=os.path.join(output_dir, "data", "v2", "used_photo_ids.json"),
    )

    if from_public:
        v2_public = os.path.join("public", "data", "v2", "latest.json")
        if os.path.exists(v2_public):
            with open(v2_public, "r", encoding="utf-8") as f:
                feed = json.load(f)
        else:
            feed = _load_v1_public_stories(os.path.join("public", "data"))
    else:
        src_path = feed_path or os.path.join(output_dir, "data", "v2", "latest.json")
        if not os.path.exists(src_path):
            raise FileNotFoundError(
                f"Feed not found at {src_path}. Run generate_daily.py once or pass --from-public."
            )
        with open(src_path, "r", encoding="utf-8") as f:
            feed = json.load(f)

    stories = feed.get("stories", [])
    if limit is not None and limit > 0:
        stories = stories[:limit]
        feed["stories"] = stories

    print(
        f"🎨 Regenerating artwork for {len(stories)} stories "
        f"(model={target_model} | openai={bool(settings.openai_api_key)} | unsplash={bool(settings.unsplash_access_key)})"
    )

    for idx, st in enumerate(stories, start=1):
        title = st.get("title", "")
        summary = st.get("hook") or st.get("presentation", "")[:300]
        content = st.get("presentation") or summary
        article = NewsArticle(
            title=title,
            summary=summary,
            content=content,
            url=st.get("url", ""),
            source=st.get("source", ""),
            published=st.get("published", ""),
            category=st.get("category", ""),
        )
        prompt = analyzer.generate_image_prompt(article)
        print(f"\n[{idx}/{len(stories)}] {title}")
        print(f"   🖌️ Prompt: {prompt}")

        img_path = analyzer.generate_image_cf(prompt, title, output_dir=output_dir, overwrite=True)
        st["image_prompt"] = prompt
        if img_path:
            st["photo"] = {
                "url": img_path,
                "source": "ai",
                "mode": "ai",
                "credit_name": None,
                "credit_url": None,
                "source_url": None,
                "photo_id": None,
                "alt": title,
            }
        else:
            print("   ℹ️ CF unavailable — falling back to Unsplash/NASA photo.")
            fallback = photo_fetcher.find_photo_for_story(
                title=title,
                category=st.get("category", ""),
                source_name=st.get("source", ""),
                image_mode="photo",
            )
            st["photo"] = fallback.to_public_dict()

    out_v2_dir = os.path.join(output_dir, "data", "v2")
    os.makedirs(out_v2_dir, exist_ok=True)
    out_latest = os.path.join(out_v2_dir, "latest.json")
    with open(out_latest, "w", encoding="utf-8") as f:
        json.dump(feed, f, ensure_ascii=False, indent=2)

    preview_path = build_feed_preview_html(output_dir)
    print(f"\n✅ Updated feed: {out_latest}")
    print(f"👀 Open preview: {os.path.abspath(preview_path)}")
    return preview_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate AI artwork for existing stories without refetching RSS feeds."
    )
    parser.add_argument("--output-dir", default="staging_public", help="Staging output folder (default: staging_public)")
    parser.add_argument("--feed", default=None, help="Explicit v2 feed JSON to read stories from")
    parser.add_argument(
        "--from-public",
        action="store_true",
        help="Read latest stories from public/data/ (v1 or v2) without touching public/",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only regenerate the first N stories")
    parser.add_argument(
        "--model",
        default=None,
        help="Cloudflare Workers AI model ID (default: @cf/black-forest-labs/flux-2-klein-4b)",
    )
    args = parser.parse_args()
    regenerate_images(
        output_dir=args.output_dir,
        feed_path=args.feed,
        from_public=args.from_public,
        limit=args.limit,
        model=args.model,
    )


if __name__ == "__main__":
    main()
