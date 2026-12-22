"""Configuration, environment loading, RSS sources, and category taxonomy."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

PHOTO_USER_AGENT = (
    "FeelGoodNews/2.0 (https://daily-good-news.netlify.app; non-commercial)"
)

V2_CATEGORIES = [
    "Health",
    "Environment",
    "Technology",
    "Human Rights",
    "Space",
    "Culture & Arts",
    "Everyday Heroes",
]

V2_CATEGORY_CANONICAL = {
    "health": ("Health", "health"),
    "environment": ("Environment", "environment"),
    "technology": ("Technology", "technology"),
    "human rights": ("Human Rights", "human_rights"),
    "human_rights": ("Human Rights", "human_rights"),
    "space": ("Space", "space"),
    "culture": ("Culture & Arts", "culture"),
    "culture & arts": ("Culture & Arts", "culture"),
    "culture_arts": ("Culture & Arts", "culture"),
    "everyday heroes": ("Everyday Heroes", "everyday_heroes"),
    "everyday_heroes": ("Everyday Heroes", "everyday_heroes"),
    "other": ("Everyday Heroes", "everyday_heroes"),
}

RSS_SOURCES = [
    # --- Everyday Heroes & Positive Journalism ---
    "https://www.goodgoodgood.co/articles/rss.xml",
    "https://www.goodnewsnetwork.org/feed/",
    "https://reasonstobecheerful.world/feed/",
    "https://www.optimistdaily.com/feed/",
    "https://nicenews.com/feed/",
    # --- Culture & Arts ---
    "https://www.thisiscolossal.com/feed/",
    "https://www.atlasobscura.com/feeds/latest",
    "https://www.smithsonianmag.com/rss/latest_articles/",
    "https://www.france24.com/en/culture/rss",
    # --- Environment & Climate Solutions ---
    "https://news.mongabay.com/feed/",
    "https://cleantechnica.com/feed/",
    "https://www.carbonbrief.org/feed/",
    "https://grist.org/feed/",
    "http://earth911.com/feed/",
    "https://feeds.feedburner.com/ConservationInternationalBlog",
    "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "https://www.france24.com/en/earth/rss",
    # --- Health & Medicine ---
    "https://www.who.int/rss-feeds/news-english.xml",
    "https://medicalxpress.com/rss-feed/",
    "https://www.france24.com/en/health/rss",
    # --- Technology & Science ---
    "https://news.mit.edu/rss/feed",
    "https://phys.org/rss-feed/",
    "https://www.sciencedaily.com/rss/top.xml",
    "https://www.nature.com/nature.rss",
    "https://feeds.bbci.co.uk/news/technology/rss.xml",
    # --- Space ---
    "https://www.nasa.gov/rss/dyn/breaking_news.rss",
    "https://www.esa.int/rssfeed/Our_Activities/Space_Science",
    "https://www.space.com/feeds/all",
    # --- Human Rights & Global Progress ---
    "https://news.un.org/feed/subscribe/en/news/all/rss.xml",
    "https://www.europarl.europa.eu/rss/doc/press-releases/en.xml",
    "https://europeannewsroom.com/feed/",
    "https://feeds.bbci.co.uk/news/rss.xml",
]


def canonicalize_category(raw_category: Optional[str]) -> Tuple[str, str]:
    """Returns (display_name, slug) for any raw category label."""
    key = (raw_category or "Everyday Heroes").strip().lower()
    return V2_CATEGORY_CANONICAL.get(key, ("Everyday Heroes", "everyday_heroes"))


def load_dotenv_file(path: str = ".env") -> bool:
    """
    Loads KEY=VALUE pairs from a local .env file without overriding existing
    environment variables (so GitHub Actions / shell exports always win).
    """
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    return True


DEFAULT_CF_IMAGE_MODEL = "@cf/leonardo/phoenix-1.0"
FALLBACK_CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"


@dataclass
class Settings:
    openai_api_key: Optional[str] = None
    unsplash_access_key: Optional[str] = None
    pexels_api_key: Optional[str] = None
    cf_api_token: Optional[str] = None
    cf_account_id: Optional[str] = None
    cf_image_model: str = DEFAULT_CF_IMAGE_MODEL
    cf_fallback_image_model: str = FALLBACK_CF_IMAGE_MODEL
    cf_max_phoenix_per_run: int = 4
    deepl_api_key: Optional[str] = None
    openai_model: str = "gpt-4.1-mini"
    image_mode: str = "ai"
    output_dir: str = "public"

    @classmethod
    def from_env(
        cls,
        dotenv_path: str = ".env",
        image_mode: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> "Settings":
        load_dotenv_file(dotenv_path)
        return cls(
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            unsplash_access_key=os.getenv("UNSPLASH_ACCESS_KEY"),
            pexels_api_key=os.getenv("PEXELS_API_KEY"),
            cf_api_token=os.getenv("CLOUDFLARE_API_TOKEN"),
            cf_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID"),
            cf_image_model=os.getenv("CF_IMAGE_MODEL", DEFAULT_CF_IMAGE_MODEL),
            cf_fallback_image_model=os.getenv("CF_FALLBACK_IMAGE_MODEL", FALLBACK_CF_IMAGE_MODEL),
            cf_max_phoenix_per_run=int(os.getenv("CF_MAX_PHOENIX_PER_RUN", "4")),
            deepl_api_key=os.getenv("DEEPL_API_KEY"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            image_mode=image_mode or os.getenv("IMAGE_MODE", "ai"),
            output_dir=output_dir or os.getenv("OUTPUT_DIR", "public"),
        )
