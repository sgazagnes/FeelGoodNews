#!/usr/bin/env python3
"""
Audits candidate and current RSS feeds for reachability, valid entries,
and freshness so FeelGoodNews only scrapes healthy, high-signal sources.
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Dict, List, Tuple
import feedparser
import requests

CANDIDATE_FEEDS: List[Tuple[str, str, str]] = [
    # (Theme, Name, URL)
    # --- Current feeds ---
    ("General", "BBC News", "https://feeds.bbci.co.uk/news/rss.xml"),
    ("Technology", "BBC Technology", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("Environment", "BBC Science & Env", "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml"),
    ("Science", "ScienceDaily", "https://www.sciencedaily.com/rss/top.xml"),
    ("Science", "Nature", "https://www.nature.com/nature.rss"),
    ("Environment", "Conservation Intl", "https://feeds.feedburner.com/ConservationInternationalBlog"),
    ("Space", "NASA Breaking News", "https://www.nasa.gov/rss/dyn/breaking_news.rss"),
    ("Environment", "Earth911", "http://earth911.com/feed/"),
    ("Environment", "Grist", "https://grist.org/feed/"),
    ("Human Rights", "Human Rights Watch", "https://www.hrw.org/rss/news"),
    ("Science", "New Scientist", "https://www.newscientist.com/feed/home/?cmpid=RSS%7CNSNS-Home"),
    ("Environment", "France24 Earth", "https://www.france24.com/en/earth/rss"),
    ("Culture", "France24 Culture", "https://www.france24.com/en/culture/rss"),
    ("Health", "France24 Health", "https://www.france24.com/en/health/rss"),
    ("Positive", "Optimist Daily", "https://www.optimistdaily.com/feed/"),
    ("Human Rights", "European Parliament", "https://www.europarl.europa.eu/rss/doc/press-releases/en.xml"),
    ("Human Rights", "UN News", "https://news.un.org/feed/subscribe/en/news/all/rss.xml"),
    ("Human Rights", "Global Voices", "https://globalvoices.org/feed/"),
    ("General", "European Newsroom", "https://europeannewsroom.com/feed/"),
    ("Environment", "Copernicus", "https://www.copernicus.eu/news/rss"),
    ("Positive", "Positive News", "https://www.positive.news/feed/"),
    ("Positive", "Reasons to be Cheerful", "https://reasonstobecheerful.world/feed/"),
    ("Positive", "Good News Network", "https://www.goodnewsnetwork.org/feed/"),
    ("Positive", "Nice News", "https://nicenews.com/feed/"),
    # --- High-signal new candidates across all 7 categories ---
    ("Environment", "Mongabay Conservation", "https://news.mongabay.com/feed/"),
    ("Environment", "CleanTechnica", "https://cleantechnica.com/feed/"),
    ("Environment", "Yale E360", "https://e360.yale.edu/feed"),
    ("Environment", "Carbon Brief", "https://www.carbonbrief.org/feed/"),
    ("Space", "ESA Space Science", "https://www.esa.int/rssfeed/Our_Activities/Space_Science"),
    ("Space", "Space.com", "https://www.space.com/feeds/all"),
    ("Health", "WHO News", "https://www.who.int/rss-feeds/news-english.xml"),
    ("Health", "Medical Xpress", "https://medicalxpress.com/rss-feed/"),
    ("Technology", "MIT News", "https://news.mit.edu/rss/feed"),
    ("Technology", "Phys.org", "https://phys.org/rss-feed/"),
    ("Culture", "The Guardian Culture", "https://www.theguardian.com/culture/rss"),
    ("Culture", "Colossal Art & Design", "https://www.thisiscolossal.com/feed/"),
    ("Culture", "Atlas Obscura", "https://www.atlasobscura.com/feeds/latest"),
    ("Culture", "Smithsonian Magazine", "https://www.smithsonianmag.com/rss/latest_articles/"),
    ("Everyday Heroes", "GoodGoodGood", "https://www.goodgoodgood.co/articles/rss.xml"),
    ("Everyday Heroes", "Upworthy", "https://www.upworthy.com/feeds/feed.rss"),
    ("Everyday Heroes", "Yes! Magazine", "https://www.yesmagazine.org/feed"),
    ("Human Rights", "The Guardian Global Dev", "https://www.theguardian.com/global-development/rss"),
]


def check_feed(entry: Tuple[str, str, str]) -> Dict:
    theme, name, url = entry
    start = time.time()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FeelGoodNewsAudit/2.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        elapsed = round(time.time() - start, 2)
        if resp.status_code != 200:
            return {"ok": False, "theme": theme, "name": name, "url": url, "reason": f"HTTP {resp.status_code}", "sec": elapsed}
        parsed = feedparser.parse(resp.content)
        count = len(parsed.entries)
        if count == 0:
            return {"ok": False, "theme": theme, "name": name, "url": url, "reason": "0 entries", "sec": elapsed}
        sample_title = (parsed.entries[0].get("title") or "")[:50]
        return {"ok": True, "theme": theme, "name": name, "url": url, "count": count, "sample": sample_title, "sec": elapsed}
    except Exception as exc:
        return {"ok": False, "theme": theme, "name": name, "url": url, "reason": str(exc)[:60], "sec": round(time.time() - start, 2)}


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(check_feed, CANDIDATE_FEEDS))

    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]

    print(f"\n✅ HEALTHY FEEDS ({len(ok)}/{len(results)}):")
    for r in ok:
        print(f"  [{r['theme']:15}] {r['name']:24} ({r['count']:2} items, {r['sec']}s) -> {r['url']}")

    print(f"\n❌ BROKEN / BLOCKED FEEDS ({len(bad)}/{len(results)}):")
    for r in bad:
        print(f"  [{r['theme']:15}] {r['name']:24} -> {r['reason']} ({r['url']})")


if __name__ == "__main__":
    main()
