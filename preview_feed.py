#!/usr/bin/env python3
"""
Visual HTML Previewer for any FeelGoodNews v2 staging/production directory.

Usage:
  python3 preview_feed.py                    # previews staging_public/data/v2/latest.json
  python3 preview_feed.py staging_public     # custom directory
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys


def build_feed_preview_html(
    root_dir: str = "staging_public",
    input_path: str | None = None,
    output_path: str | None = None,
) -> str:
    latest_path = input_path or os.path.join(root_dir, "data", "v2", "latest.json")
    if not os.path.exists(latest_path):
        raise FileNotFoundError(f"No v2 feed found at {latest_path}")

    with open(latest_path, "r", encoding="utf-8") as f:
        feed = json.load(f)

    out_path = output_path or os.path.join(root_dir, "feed_preview.html")
    story_cards = []
    for st in feed.get("stories", []):
        photo = st.get("photo") or {}
        raw_url = photo.get("url") or ""
        if raw_url and not raw_url.startswith("http"):
            # Resolve staging_public/images/... or public/images/... relative to out_path
            rel = os.path.relpath(raw_url, os.path.dirname(out_path))
            mtime = int(os.path.getmtime(raw_url)) if os.path.exists(raw_url) else 0
            img_src = f"{rel}?v={mtime}" if mtime else rel
        else:
            img_src = raw_url

        img_html = (
            f'<img src="{html.escape(img_src)}" alt="Story artwork" />'
            if img_src
            else '<div class="placeholder">Editorial Card (no image)</div>'
        )
        pres_en = html.escape(st.get("presentation", "")).replace("\n", "<br/>")
        prompt_text = st.get("image_prompt") or ""
        prompt_block = (
            f'<p class="prompt"><strong>Prompt:</strong> {html.escape(prompt_text)}</p>'
            if prompt_text
            else ""
        )
        story_cards.append(
            f"""
            <article class="card">
              <div class="img-wrap">{img_html}</div>
              <div class="body">
                <div class="meta">
                  <span class="cat">{html.escape(st.get('category', ''))}</span>
                  <span class="src">{html.escape(st.get('source', ''))} · {html.escape(photo.get('source', 'ai'))}</span>
                </div>
                <h2>{html.escape(st.get('title', ''))}</h2>
                <p class="fr-title">🇫🇷 {html.escape(st.get('title_fr', ''))}</p>
                <p class="hook"><strong>Hook:</strong> {html.escape(st.get('hook', ''))}</p>
                <p class="hook-fr"><strong>FR Hook:</strong> {html.escape(st.get('hook_fr', ''))}</p>
                {prompt_block}
                <details>
                  <summary>Full structured story</summary>
                  <div class="full-text">{pres_en}</div>
                </details>
              </div>
            </article>
            """
        )

    quiz_cards = []
    for q in feed.get("daily_quizzes", []):
        opts = "".join(
            f'<li class="{"correct" if idx == q.get("correctIndex") else ""}">{html.escape(opt)}</li>'
            for idx, opt in enumerate((q.get("options") or {}).get("en", []))
        )
        quiz_cards.append(
            f"""
            <div class="quiz">
              <span class="cat">{html.escape(q.get('kind', 'factfulness'))} · {html.escape(q.get('source', ''))}</span>
              <h3>{html.escape((q.get('question') or {}).get('en', ''))}</h3>
              <p class="fr-title">🇫🇷 {html.escape((q.get('question') or {}).get('fr', ''))}</p>
              <ul>{opts}</ul>
              <p class="hook">{html.escape((q.get('explanation') or {}).get('en', ''))}</p>
            </div>
            """
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FeelGoodNews v2 Staging Preview ({html.escape(feed.get('date', ''))})</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b1117; color: #f8fafc; margin: 0; padding: 24px; }}
    header, main {{ max-width: 1100px; margin: 0 auto; }}
    header {{ margin-bottom: 24px; }}
    h1 {{ margin: 0 0 6px; }}
    .sub {{ color: #94a3b8; margin: 0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 18px; margin-bottom: 32px; }}
    .card {{ background: #141c24; border: 1px solid #263445; border-radius: 16px; overflow: hidden; display: flex; flex-direction: column; }}
    .img-wrap {{ height: 260px; background: #0f172a; }}
    .img-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
    .placeholder {{ height: 100%; display: flex; align-items: center; justify-content: center; color: #94a3b8; }}
    .body {{ padding: 16px; display: flex; flex-direction: column; gap: 8px; }}
    .meta {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12px; }}
    .cat {{ background: #1e293b; color: #34d399; font-weight: 700; padding: 3px 10px; border-radius: 999px; text-transform: uppercase; font-size: 11px; }}
    .src {{ color: #94a3b8; }}
    h2 {{ margin: 4px 0 0; font-size: 17px; line-height: 1.35; }}
    .fr-title {{ margin: 0; color: #93c5fd; font-size: 13.5px; }}
    .hook, .hook-fr {{ margin: 0; font-size: 13.5px; color: #cbd5e1; line-height: 1.45; }}
    .prompt {{ margin: 4px 0 0; font-size: 12.5px; color: #fcd34d; background: #1e293b; padding: 8px 10px; border-radius: 8px; line-height: 1.4; }}
    details {{ margin-top: 6px; font-size: 13px; color: #94a3b8; }}
    summary {{ cursor: pointer; color: #38bdf8; font-weight: 600; }}
    .full-text {{ margin-top: 8px; color: #cbd5e1; line-height: 1.5; }}
    .quizzes {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 16px; }}
    .quiz {{ background: #171936; border: 1px solid #312e81; border-radius: 16px; padding: 16px; }}
    .quiz ul {{ padding-left: 18px; }}
    .quiz li.correct {{ color: #34d399; font-weight: 700; }}
  </style>
</head>
<body>
  <header>
    <h1>FeelGoodNews v2 Staging Preview · {html.escape(feed.get('date', ''))}</h1>
    <p class="sub">{len(feed.get('stories', []))} stories · {len(feed.get('daily_quizzes', []))} verified daily quizzes</p>
  </header>
  <main>
    <section class="grid">{''.join(story_cards)}</section>
    <h2>Daily Verified Quizzes</h2>
    <section class="quizzes">{''.join(quiz_cards)}</section>
  </main>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build HTML preview for a FeelGoodNews v2 feed.")
    parser.add_argument("root_dir", nargs="?", default="staging_public", help="Output directory (default: staging_public)")
    parser.add_argument("--input", default=None, help="Explicit path to a v2 feed JSON")
    parser.add_argument("--output", default=None, help="Explicit path to output HTML file")
    args = parser.parse_args()
    path = build_feed_preview_html(args.root_dir, input_path=args.input, output_path=args.output)
    print(f"✅ Visual feed preview generated: {os.path.abspath(path)}")
