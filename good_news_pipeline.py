"""
Backward-compatible shim preserving old `from good_news_pipeline import ...` imports.
All implementation now lives in modular files under `src/`.
"""

from src.config import Settings, canonicalize_category
from src.feed_writer import (
    build_v2_feed_document,
    estimate_read_time_sec,
    interleave_v2_stories,
    make_story_id,
    write_dual_outputs,
)
from src.llm_analyzer import LLMAnalyzer
from src.models import NewsArticle, PhotoResult
from src.photo_fetcher import SustainablePhotoFetcher
from src.pipeline import run_daily_pipeline
from src.translators import (
    protect_bold_sections,
    restore_bold_sections,
    translate_text_deepl,
    translate_text_google,
)


def generate_daily_good_news(
    openai_api_key=None,
    use_dall_e=False,
    cf_api_token=None,
    cf_account_id=None,
    deepl_api_key=None,
    personality=None,
    max_articles=4,
    generate_images=True,
    image_mode="photo",
    pexels_api_key=None,
    unsplash_access_key=None,
    output_dir="public",
    dry_run=False,
    max_sources=None,
):
    settings = Settings(
        openai_api_key=openai_api_key,
        unsplash_access_key=unsplash_access_key,
        pexels_api_key=pexels_api_key,
        cf_api_token=cf_api_token,
        cf_account_id=cf_account_id,
        deepl_api_key=deepl_api_key,
        image_mode=image_mode,
        output_dir=output_dir,
    )
    return run_daily_pipeline(
        settings=settings,
        max_articles=max_articles,
        generate_images=generate_images,
        dry_run=dry_run,
        max_sources=max_sources,
        use_dall_e=use_dall_e,
        personality=personality,
    )
