"""RSS scraping, article extraction, and recent-article deduplication."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import feedparser
import requests
from bs4 import BeautifulSoup
from newspaper import Article

from src.config import RSS_SOURCES, USER_AGENT


def strip_html(raw_html: str) -> str:
    return BeautifulSoup(raw_html or "", "html.parser").get_text()


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split()).lower()


def get_recent_dates(days_back: int) -> List[str]:
    today = datetime.now().date()
    return [(today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days_back)]


def extract_full_article_fallback(url: str) -> str:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Referer": "https://www.google.com/",
    }
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        content_section = soup.find("section", class_="article__content")
        if content_section:
            return "\n".join(p.get_text() for p in content_section.find_all("p"))
        return ""
    except Exception as exc:
        print(f"⚠️ Fallback extraction failed for {url}: {exc}")
        return ""


def extract_full_article(url: str) -> str:
    try:
        article = Article(url.strip())
        article.download()
        article.parse()
        return article.text
    except Exception as exc:
        print(f"⚠️ Newspaper extraction failed for {url}: {exc}")
        return extract_full_article_fallback(url)


def load_previous_articles(data_dir: str = "public/data", days_back: int = 6) -> List[Dict]:
    articles: List[Dict] = []
    if not os.path.isdir(data_dir):
        return articles
    recent = set(get_recent_dates(days_back))
    for fname in os.listdir(data_dir):
        if not fname.endswith(".json") or "_" not in fname:
            continue
        date_part = fname.split("_")[0]
        if date_part not in recent:
            continue
        try:
            with open(os.path.join(data_dir, fname), "r", encoding="utf-8") as f:
                data = json.load(f)
            for art in data.get("articles", []):
                articles.append({
                    "summary": normalize_text(art.get("summary", "")),
                    "title": normalize_text(art.get("title", "")),
                    "category": data.get("category", "Unknown"),
                    "url": art.get("url", ""),
                })
        except Exception as exc:
            print(f"⚠️ Error reading previous file {fname}: {exc}")
    return articles


def fetch_rss_feed(url: str, max_entries: int = 15, max_days_back: int = 2) -> List[Dict]:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; FeelGoodNews/2.0)"}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        articles = []
        for entry in feed.entries[:max_entries]:
            pub_parsed = entry.get("published_parsed", None)
            pub_date = parse_published_date(pub_parsed)
            # Skip stale articles BEFORE downloading full HTML (much faster & fewer 403s)
            if pub_parsed and not is_recent_article(pub_date, max_days_back):
                continue
            link = entry.get("link", "")
            full_content = extract_full_article(link) if link else ""
            if not full_content:
                full_content = strip_html(entry.get("summary", ""))
            articles.append({
                "title": entry.get("title", ""),
                "summary": strip_html(entry.get("summary", "")),
                "content": full_content,
                "link": link,
                "published": pub_parsed,
                "source": feed.feed.get("title", url),
            })
        return articles
    except Exception as exc:
        print(f"⚠️ Error fetching RSS {url}: {exc}")
        return []


def is_recent_article(published_date: datetime, days_back: int = 1) -> bool:
    today = datetime.now().date()
    return published_date.date() >= (today - timedelta(days=days_back))


def parse_published_date(raw_parsed) -> datetime:
    if raw_parsed:
        try:
            return datetime(*raw_parsed[:6])
        except (TypeError, ValueError):
            pass
    return datetime.now()


def get_rss_sources(max_sources: Optional[int] = None) -> List[str]:
    return RSS_SOURCES[:max_sources] if max_sources else list(RSS_SOURCES)
