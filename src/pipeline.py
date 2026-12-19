"""Main orchestrator tying RSS scraping, LLM curation, photo sourcing, and dual outputs."""

from __future__ import annotations

import os
import random
import time
from collections import defaultdict
import concurrent.futures
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src.config import Settings, V2_CATEGORIES, canonicalize_category
from src.feed_writer import write_dual_outputs
from src.llm_analyzer import LLMAnalyzer
from src.models import NewsArticle, PhotoResult
from src.photo_fetcher import SustainablePhotoFetcher
from src.quiz_generator import build_daily_quizzes
from src.rss_scraper import (
    fetch_rss_feed,
    get_rss_sources,
    is_recent_article,
    load_previous_articles,
    normalize_text,
    parse_published_date,
)
from src.translators import translate_text_deepl


def scrape_and_curate(
    llm: LLMAnalyzer,
    previous_articles: List[Dict],
    max_sources: Optional[int] = None,
    max_days_back: int = 1,
    max_workers: int = 6,
) -> List[NewsArticle]:
    all_articles: List[NewsArticle] = []
    sources = get_rss_sources(max_sources=max_sources)

    def _fetch_one(url: str) -> Tuple[str, List[Dict]]:
        print(f"📡 Fetching from: {url}")
        return url, fetch_rss_feed(url)

    # Parallelize RSS HTTP fetching across feeds (~4-5x faster)
    fetched_batches: List[Tuple[str, List[Dict]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for batch in pool.map(_fetch_one, sources):
            fetched_batches.append(batch)

    for _source_url, raw_items in fetched_batches:
        for item in raw_items:
            try:
                published_date = parse_published_date(item["published"])
                if not is_recent_article(published_date, max_days_back):
                    continue
                link = item["link"]
                if "/av/" in link or "video" in link:
                    continue

                title_norm = normalize_text(item["title"])
                if any(p["title"] == title_norm or p["url"] == link for p in previous_articles):
                    continue
                if any(normalize_text(a.title) == title_norm or a.url == link for a in all_articles):
                    continue

                if llm.preanalyze_news_sentiment(item["title"], item["summary"]) == 0:
                    continue

                analysis = llm.analyze_news_sentiment(
                    item["title"], item["summary"], item["content"]
                )
                if analysis.get("is_good_news"):
                    display_cat, _ = canonicalize_category(analysis.get("category"))
                    all_articles.append(
                        NewsArticle(
                            title=item["title"],
                            summary=item["summary"],
                            content=item["content"],
                            url=link,
                            source=item["source"],
                            published=published_date,
                            category=display_cat,
                            sentiment_score=float(analysis.get("sentiment_score", 0.85)),
                            is_good_news=True,
                            reasoning=analysis.get("reasoning", ""),
                            dedupe_key=(analysis.get("dedupe_key") or "").lower().strip(),
                        )
                    )
                    print(f"✅ Good news [{display_cat}]: {item['title'][:65]}")
            except Exception as exc:
                print(f"⚠️ Error analyzing article: {exc}")

    all_articles.sort(key=lambda a: a.sentiment_score, reverse=True)
    return all_articles


def run_daily_pipeline(
    settings: Settings,
    max_articles: int = 4,
    generate_images: bool = True,
    dry_run: bool = False,
    max_sources: Optional[int] = None,
    use_dall_e: bool = False,
    personality: Optional[str] = None,
) -> Dict[str, List[Dict]]:
    llm = LLMAnalyzer(
        openai_api_key=settings.openai_api_key,
        model=settings.openai_model,
        use_dall_e=use_dall_e,
        cf_api_token=settings.cf_api_token,
        cf_account_id=settings.cf_account_id,
        cf_image_model=settings.cf_image_model,
        cf_fallback_image_model=settings.cf_fallback_image_model,
        max_phoenix_per_run=settings.cf_max_phoenix_per_run,
    )
    photo_fetcher = SustainablePhotoFetcher(
        registry_path=os.path.join(settings.output_dir, "data", "used_photo_ids.json"),
        unsplash_access_key=settings.unsplash_access_key,
        pexels_api_key=settings.pexels_api_key,
        llm_client=llm.client,
        llm_model=llm.model,
    )

    previous = load_previous_articles(os.path.join(settings.output_dir, "data"))
    articles = scrape_and_curate(llm, previous, max_sources=max_sources)

    # Deduplicate by URL
    unique_by_url = {}
    for art in articles:
        if art.url not in unique_by_url:
            unique_by_url[art.url] = art
    articles = list(unique_by_url.values())

    by_category: Dict[str, List[NewsArticle]] = defaultdict(list)
    for art in articles:
        display_cat, _ = canonicalize_category(art.category)
        art.category = display_cat
        by_category[display_cat].append(art)

    selected: List[NewsArticle] = []
    # Prioritize categories with complex mechanical/scientific subjects first so they
    # get Leonardo Phoenix 1.0's native negative_prompt before budget routes to FLUX.2 klein 4B
    priority_order = [
        "Technology",
        "Health",
        "Space",
        "Environment",
        "Culture & Arts",
        "Everyday Heroes",
        "Human Rights",
    ]
    ordered_cats = [c for c in priority_order if c in by_category] + [
        c for c in by_category if c not in priority_order
    ]
    for cat in ordered_cats:
        chosen = llm.select_top_articles_with_llm(cat, by_category[cat], max_selected=max_articles)
        selected.extend(chosen)

    print(f"🎯 Selected {len(selected)} stories from {len(articles)} candidates.")

    results_by_category: Dict[str, List[Dict]] = {cat: [] for cat in V2_CATEGORIES}

    for art in selected:
        presentation_data = llm.generate_summary_response(art)
        if not presentation_data:
            print(f"❌ Skipping story with empty presentation: {art.title}")
            continue
        time.sleep(0.3)

        def _legacy_ai_fn() -> Optional[str]:
            prompt = llm.generate_image_prompt(art)
            art.image_prompt = prompt
            return llm.generate_image_cf(prompt, art.title, output_dir=settings.output_dir)

        if generate_images:
            photo_res = photo_fetcher.find_photo_for_story(
                title=presentation_data.get("title") or art.title,
                category=art.category,
                source_name=art.source,
                photo_queries=presentation_data.get("photo_queries"),
                visual_subject=presentation_data.get("visual_subject") or "",
                image_mode=settings.image_mode,
                legacy_ai_fn=_legacy_ai_fn if settings.image_mode in ("ai", "hybrid") else None,
            )
        else:
            photo_res = PhotoResult(url=None, source="editorial", mode="editorial")

        art.photo_data = photo_res.to_public_dict()
        art.image_url = photo_res.url or ""

        if not art.image_url and settings.image_mode == "ai" and os.path.isdir("public/images"):
            fallbacks = [
                os.path.join("public/images", f)
                for f in sorted(os.listdir("public/images"))
                if f.startswith("fallback")
            ]
            if fallbacks:
                art.image_url = random.choice(fallbacks)

        target_cat = art.category if art.category in results_by_category else "Everyday Heroes"
        results_by_category[target_cat].append({
            "title": art.title,
            "summary": art.summary,
            "content": art.content,
            "url": art.url,
            "source": art.source,
            "published": art.published.strftime("%Y-%m-%d"),
            "sentiment_score": art.sentiment_score,
            "reasoning": art.reasoning,
            "category": target_cat,
            "personality_title": presentation_data["title"],
            "personality_presentation": presentation_data["text"],
            "personality_title_fr": presentation_data.get("title_fr", ""),
            "personality_presentation_fr": presentation_data.get("text_fr", ""),
            "personality_title_es": presentation_data.get("title_es", ""),
            "personality_presentation_es": presentation_data.get("text_es", ""),
            "hook": presentation_data.get("hook", ""),
            "hook_fr": presentation_data.get("hook_fr", ""),
            "hook_es": presentation_data.get("hook_es", ""),
            "image_url": art.image_url,
            "image_prompt": art.image_prompt,
            "photo": art.photo_data,
        })

    category_summaries: Dict[str, Dict[str, str]] = {}
    for cat, cat_items in results_by_category.items():
        if not cat_items:
            continue
        results_by_category[cat] = cat_items[:max_articles]
        _, cat_slug = canonicalize_category(cat)
        summary_en = llm.generate_category_summary(results_by_category[cat], cat)
        summary_fr, summary_es = "", ""
        if settings.deepl_api_key and summary_en:
            try:
                summary_fr = translate_text_deepl(summary_en, settings.deepl_api_key, "FR")
            except Exception as exc:
                print(f"⚠️ DeepL FR error: {exc}")
            try:
                summary_es = translate_text_deepl(summary_en, settings.deepl_api_key, "ES")
            except Exception as exc:
                print(f"⚠️ DeepL ES error: {exc}")
        category_summaries[cat_slug] = {"en": summary_en, "fr": summary_fr, "es": summary_es}

    date_str = datetime.now().strftime("%Y-%m-%d")
    all_selected_dicts = [
        item for cat_list in results_by_category.values() for item in cat_list
    ]
    daily_quizzes = build_daily_quizzes(
        date_str=date_str,
        today_articles=all_selected_dicts,
        registry_path=os.path.join(settings.output_dir, "data", "used_quiz_ids.json"),
        llm_client=llm.client,
        llm_model=llm.model,
        save_registry=not dry_run,
    )

    if dry_run:
        print(f"🧪 Dry run — skipping file writes (would write to {settings.output_dir}).")
    else:
        write_dual_outputs(
            output_dir=settings.output_dir,
            date_str=date_str,
            personality=personality,
            results_by_category=results_by_category,
            category_summaries=category_summaries,
            daily_quizzes=daily_quizzes,
        )
        photo_fetcher.save_registry()
        try:
            llm.save_token_csv(os.path.join(settings.output_dir, "data", "token_usage.csv"))
        except Exception as exc:
            print(f"⚠️ Token CSV save error: {exc}")

    return results_by_category
