#!/usr/bin/env python3
"""
Zero-OpenAI Photo Preview Tool for FeelGoodNews v2.

Reads existing news JSON files from `public/data/` (without scraping or calling
OpenAI), fetches matching Unsplash / NASA / Wikimedia portrait photographs using
your local `.env`, and writes a safe preview into `staging_public/` — including
a side-by-side HTML comparison (`staging_public/preview.html`) and a full v2
feed (`staging_public/data/v2/latest.json`). Never modifies `public/`.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from src.config import Settings, canonicalize_category
from src.feed_writer import build_v2_feed_document
from src.photo_fetcher import SustainablePhotoFetcher, build_fallback_queries


def find_latest_date(data_dir: str) -> Optional[str]:
    pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})_.*\.json$")
    dates = set()
    if not os.path.isdir(data_dir):
        return None
    for fname in os.listdir(data_dir):
        match = pattern.match(fname)
        if match:
            dates.add(match.group(1))
    return max(dates) if dates else None


def load_existing_day(data_dir: str, date_str: str) -> Tuple[Dict[str, List[Dict]], Dict[str, Dict[str, str]]]:
    results_by_cat: Dict[str, List[Dict]] = defaultdict(list)
    summaries: Dict[str, Dict[str, str]] = {}
    prefix = f"{date_str}_"

    for fname in sorted(os.listdir(data_dir)):
        if not fname.startswith(prefix) or not fname.endswith(".json"):
            continue
        raw_cat = fname[len(prefix) : -len(".json")]
        display_cat, cat_slug = canonicalize_category(raw_cat)
        with open(os.path.join(data_dir, fname), "r", encoding="utf-8") as f:
            payload = json.load(f)
        summaries[cat_slug] = {
            "en": payload.get("news_summary", ""),
            "fr": payload.get("news_summary_fr", ""),
            "es": payload.get("news_summary_es", ""),
        }
        for art in payload.get("articles", []):
            results_by_cat[display_cat].append(dict(art))

    return results_by_cat, summaries


def render_preview_html(
    date_str: str,
    comparisons: List[Dict],
    output_path: str,
    source_root: str = "public",
) -> None:
    cards_html = []
    for item in comparisons:
        old_img = item.get("old_image_url") or ""
        if old_img and not old_img.startswith("http"):
            # Resolve relative path from staging_public/ back to ../public/images/...
            rel_old = os.path.relpath(old_img, os.path.dirname(output_path))
        else:
            rel_old = old_img

        new_photo = item.get("new_photo") or {}
        new_url = new_photo.get("url") or ""
        credit = new_photo.get("credit_name") or "Editorial fallback (no image)"
        source_badge = new_photo.get("source", "editorial").upper()
        queries = ", ".join(item.get("queries") or [])

        old_block = (
            f'<img src="{html.escape(rel_old)}" alt="Old AI image" />'
            if rel_old
            else '<div class="placeholder">No previous image</div>'
        )
        new_block = (
            f'<img src="{html.escape(new_url)}" alt="New matched photo" />'
            if new_url
            else '<div class="placeholder editorial">Editorial Typography Card</div>'
        )

        cards_html.append(
            f"""
            <article class="card">
              <div class="meta">
                <span class="cat">{html.escape(item['category'])}</span>
                <span class="badge">{html.escape(source_badge)}</span>
              </div>
              <h2>{html.escape(item['title'])}</h2>
              <p class="queries"><strong>Queries:</strong> {html.escape(queries)}</p>
              <div class="compare">
                <div class="pane">
                  <div class="label">Legacy AI Image</div>
                  {old_block}
                </div>
                <div class="pane">
                  <div class="label">New Sustainable Photo · {html.escape(credit)}</div>
                  {new_block}
                </div>
              </div>
            </article>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FeelGoodNews Photo Preview ({html.escape(date_str)})</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b1117; color: #f8fafc; margin: 0; padding: 24px; }}
    header {{ max-width: 1100px; margin: 0 auto 24px; }}
    h1 {{ margin: 0 0 6px; font-size: 26px; }}
    p.sub {{ color: #94a3b8; margin: 0; }}
    .grid {{ max-width: 1100px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
    .card {{ background: #141c24; border: 1px solid #263445; border-radius: 16px; padding: 18px; }}
    .meta {{ display: flex; gap: 8px; align-items: center; margin-bottom: 8px; }}
    .cat {{ background: #1e293b; color: #38bdf8; font-size: 12px; font-weight: 700; padding: 4px 10px; border-radius: 999px; }}
    .badge {{ background: #064e3b; color: #34d399; font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px; }}
    h2 {{ margin: 0 0 6px; font-size: 19px; line-height: 1.3; }}
    .queries {{ margin: 0 0 14px; font-size: 12.5px; color: #94a3b8; }}
    .compare {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
    .pane {{ background: #0b1117; border-radius: 12px; overflow: hidden; border: 1px solid #1e293b; }}
    .label {{ padding: 8px 12px; font-size: 12px; color: #cbd5e1; border-bottom: 1px solid #1e293b; }}
    img {{ width: 100%; height: 320px; object-fit: cover; display: block; }}
    .placeholder {{ height: 320px; display: flex; align-items: center; justify-content: center; color: #94a3b8; font-size: 14px; }}
    .placeholder.editorial {{ background: linear-gradient(135deg, #0f766e, #134e4a); color: #fff; font-weight: 700; }}
    @media (max-width: 720px) {{ .compare {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <header>
    <h1>FeelGoodNews — Sustainable Photo Preview ({html.escape(date_str)})</h1>
    <p class="sub">Generated from existing news JSONs without calling OpenAI or modifying live <code>public/</code>.</p>
  </header>
  <main class="grid">
    {''.join(cards_html)}
  </main>
</body>
</html>
"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)


def run_preview(
    source_data_dir: str = "public/data",
    output_dir: str = "staging_public",
    date_str: Optional[str] = None,
    limit: Optional[int] = None,
    env_file: str = ".env",
) -> Tuple[str, str, int]:
    settings = Settings.from_env(dotenv_path=env_file, output_dir=output_dir)
    target_date = date_str or find_latest_date(source_data_dir)
    if not target_date:
        raise FileNotFoundError(f"No dated JSON files found in {source_data_dir}")

    results_by_cat, summaries = load_existing_day(source_data_dir, target_date)
    fetcher = SustainablePhotoFetcher(
        registry_path=os.path.join(output_dir, "data", "used_photo_ids.json"),
        unsplash_access_key=settings.unsplash_access_key,
        pexels_api_key=settings.pexels_api_key,
    )

    comparisons: List[Dict] = []
    processed = 0

    for display_cat, articles in results_by_cat.items():
        for art in articles:
            if limit is not None and processed >= limit:
                break
            title = art.get("personality_title") or art.get("title", "")
            queries = build_fallback_queries(title, display_cat)
            old_img = art.get("image_url", "")

            photo = fetcher.find_photo_for_story(
                title=title,
                category=display_cat,
                source_name=art.get("source", ""),
                photo_queries=queries,
                visual_subject=title,
                image_mode="photo",
            )
            photo_dict = photo.to_public_dict()
            art["photo"] = photo_dict
            if photo.url:
                art["image_url"] = photo.url

            comparisons.append({
                "category": display_cat,
                "title": title,
                "queries": queries,
                "old_image_url": old_img,
                "new_photo": photo_dict,
            })
            processed += 1
            print(f"[{display_cat}] {title[:55]} -> {photo.source}: {photo.credit_name or 'editorial'}")

    v2_doc = build_v2_feed_document(target_date, results_by_cat, summaries)
    v2_dir = os.path.join(output_dir, "data", "v2")
    os.makedirs(v2_dir, exist_ok=True)
    latest_path = os.path.join(v2_dir, "latest.json")
    dated_path = os.path.join(v2_dir, f"{target_date}_feed.json")
    for p in (latest_path, dated_path):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(v2_doc, f, ensure_ascii=False, indent=2)

    fetcher.save_registry()

    html_path = os.path.join(output_dir, "preview.html")
    render_preview_html(target_date, comparisons, html_path)
    return html_path, latest_path, processed


def main():
    parser = argparse.ArgumentParser(
        description="Preview Unsplash/NASA photo matching on existing news JSONs (zero OpenAI cost)."
    )
    parser.add_argument("--source-dir", default="public/data", help="Existing data folder to read")
    parser.add_argument("--output-dir", default="staging_public", help="Staging output folder")
    parser.add_argument("--date", default=None, help="Specific YYYY-MM-DD date (defaults to latest)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on stories to fetch")
    parser.add_argument("--env-file", default=".env", help="Path to .env file")
    args = parser.parse_args()

    html_path, latest_path, count = run_preview(
        source_data_dir=args.source_dir,
        output_dir=args.output_dir,
        date_str=args.date,
        limit=args.limit,
        env_file=args.env_file,
    )
    print(f"\n✅ Matched {count} stories!")
    print(f"🖼️  Open side-by-side preview: {os.path.abspath(html_path)}")
    print(f"📦 v2 staging feed saved to:   {os.path.abspath(latest_path)}")


if __name__ == "__main__":
    main()
