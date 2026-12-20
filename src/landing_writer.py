"""Static warm editorial SEO landing page generator for daily-good-news.netlify.app."""

from __future__ import annotations

import html
import json
import os
import re
from typing import Dict, List, Optional

SITE_URL = "https://daily-good-news.netlify.app"
PLAY_STORE_URL = "https://play.google.com/store/apps/details?id=com.simongazagnes.feelgoodnews"
SUPPORT_URL = "https://buymeacoffee.com/sgazagnes"

CATEGORY_META: Dict[str, Dict[str, str]] = {
    "health": {"en": "Health", "fr": "Santé", "es": "Salud", "color": "#2A6F8E"},
    "environment": {"en": "Environment", "fr": "Environnement", "es": "Medio Ambiente", "color": "#2D6A4F"},
    "technology": {"en": "Technology", "fr": "Technologie", "es": "Tecnología", "color": "#5B5EA6"},
    "human_rights": {"en": "Human Rights", "fr": "Droits humains", "es": "Derechos Humanos", "color": "#9E4764"},
    "space": {"en": "Space", "fr": "Espace", "es": "Espacio", "color": "#B85D3B"},
    "culture": {"en": "Culture & Arts", "fr": "Culture & Arts", "es": "Cultura y Artes", "color": "#9A7222"},
    "everyday_heroes": {"en": "Everyday Heroes", "fr": "Héros du quotidien", "es": "Héroes cotidianos", "color": "#2A7B6F"},
}


def _resolve_web_image(raw_url: Optional[str]) -> str:
    """Converts a local public/images/... path into a site-relative images/... path."""
    if not raw_url:
        return ""
    if raw_url.startswith("http://") or raw_url.startswith("https://"):
        return raw_url
    return re.sub(r"^(?:public|staging_public)/", "", raw_url.lstrip("/"))


def _resolve_absolute_image(raw_url: Optional[str]) -> str:
    rel = _resolve_web_image(raw_url)
    if not rel:
        return f"{SITE_URL}/images/fallback1.png"
    if rel.startswith("http://") or rel.startswith("https://"):
        return rel
    return f"{SITE_URL}/{rel.lstrip('/')}"


def _pick_diverse_top_stories(stories: List[Dict], count: int = 3) -> List[Dict]:
    """Selects up to `count` stories from distinct categories (preferring stories with artwork)."""
    if not stories:
        return []
    picked: List[Dict] = []
    seen_cats = set()
    for st in stories:
        cat = st.get("category", "")
        has_img = bool((st.get("photo") or {}).get("url"))
        if has_img and cat not in seen_cats:
            picked.append(st)
            seen_cats.add(cat)
            if len(picked) >= count:
                return picked
    picked_ids = {s.get("id") for s in picked}
    for st in stories:
        if st.get("id") not in picked_ids:
            picked.append(st)
            if len(picked) >= count:
                break
    return picked


def write_landing_page(output_dir: str, v2_doc: Dict) -> Dict[str, str]:
    """
    Generates a warm, human, print-inspired static SEO landing page (index.html),
    robots.txt, and sitemap.xml inside `output_dir`.
    """
    os.makedirs(output_dir, exist_ok=True)
    date_str = v2_doc.get("date") or ""
    stories = v2_doc.get("stories") or []
    top_stories = _pick_diverse_top_stories(stories, count=3)
    quizzes = v2_doc.get("daily_quizzes") or []
    sample_quiz = quizzes[0] if quizzes else None

    hero_og_image = _resolve_absolute_image(
        ((top_stories[0].get("photo") or {}).get("url") if top_stories else None)
    )

    json_ld = json.dumps(
        {
            "@context": "https://schema.org",
            "@type": "MobileApplication",
            "name": "FeelGoodNews",
            "operatingSystem": "Android",
            "applicationCategory": "NewsApplication",
            "url": SITE_URL,
            "downloadUrl": PLAY_STORE_URL,
            "description": (
                "A quiet, ad-free Android app sharing a few real positive stories each day "
                "across science, nature, health, culture, and everyday people."
            ),
            "inLanguage": ["en", "fr", "es"],
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "EUR"},
        },
        ensure_ascii=False,
    )

    story_cards_html: List[str] = []
    client_stories: List[Dict] = []

    for idx, st in enumerate(top_stories):
        cat_slug = st.get("category", "everyday_heroes")
        meta = CATEGORY_META.get(cat_slug, CATEGORY_META["everyday_heroes"])
        img_rel = _resolve_web_image((st.get("photo") or {}).get("url"))
        title_en = st.get("title") or ""
        hook_en = st.get("hook") or ""
        source = st.get("source") or "FeelGoodNews"
        src_url = st.get("url") or PLAY_STORE_URL

        client_stories.append(
            {
                "idx": idx,
                "cat": {"en": meta["en"], "fr": meta["fr"], "es": meta["es"]},
                "title": {
                    "en": title_en,
                    "fr": st.get("title_fr") or title_en,
                    "es": st.get("title_es") or title_en,
                },
                "hook": {
                    "en": hook_en,
                    "fr": st.get("hook_fr") or hook_en,
                    "es": st.get("hook_es") or hook_en,
                },
            }
        )

        img_tag = (
            f'<img src="{html.escape(img_rel)}" alt="{html.escape(title_en)}" loading="lazy" />'
            if img_rel
            else '<div class="img-fallback">FeelGoodNews</div>'
        )
        story_cards_html.append(
            f"""
            <article class="story" data-story-idx="{idx}">
              <div class="story-media">{img_tag}</div>
              <div class="story-copy">
                <span class="story-cat" style="color: {meta['color']}" data-field="cat">{html.escape(meta['en'])}</span>
                <h3 data-field="title">{html.escape(title_en)}</h3>
                <p class="story-hook" data-field="hook">{html.escape(hook_en)}</p>
                <div class="story-meta">
                  <span>{html.escape(source)}</span>
                  <a href="{html.escape(src_url)}" target="_blank" rel="noopener noreferrer" data-i18n="read_source">Read original →</a>
                </div>
              </div>
            </article>
            """
        )

    quiz_section_html = ""
    quiz_json = "null"
    if sample_quiz:
        q_en = (sample_quiz.get("question") or {}).get("en", "")
        opts_en = (sample_quiz.get("options") or {}).get("en", [])
        exp_en = (sample_quiz.get("explanation") or {}).get("en", "")
        q_src = sample_quiz.get("source") or ""
        opts_buttons = "".join(
            f'<button class="quiz-opt" type="button" data-opt-idx="{i}">{html.escape(opt)}</button>'
            for i, opt in enumerate(opts_en)
        )
        quiz_json = json.dumps(sample_quiz, ensure_ascii=False).replace("</", "<\\/")
        quiz_section_html = f"""
        <section class="quiz-wrap" aria-labelledby="quiz-heading">
          <p class="eyebrow" data-i18n="quiz_badge">A small question for today</p>
          <h2 id="quiz-heading" class="quiz-q">{html.escape(q_en)}</h2>
          <div class="quiz-options" id="quiz-options">{opts_buttons}</div>
          <div class="quiz-reveal" id="quiz-reveal" hidden>
            <p class="quiz-status" id="quiz-status"></p>
            <p class="quiz-exp" id="quiz-explanation">{html.escape(exp_en)}</p>
            <p class="quiz-src">{html.escape(q_src)}</p>
          </div>
        </section>
        """

    client_stories_json = json.dumps(client_stories, ensure_ascii=False).replace("</", "<\\/")

    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>FeelGoodNews — Quiet Daily Good News</title>
  <meta name="description" content="Good things happen every day. FeelGoodNews is a quiet, free, ad-free Android app sharing a few real positive stories each morning." />
  <meta name="keywords" content="positive news, good news app, uplifting news, bonnes nouvelles, actu positive, buenas noticias, Android" />
  <link rel="canonical" href="{SITE_URL}/" />

  <meta property="og:type" content="website" />
  <meta property="og:site_name" content="FeelGoodNews" />
  <meta property="og:url" content="{SITE_URL}/" />
  <meta property="og:title" content="FeelGoodNews — Good things happen every day" />
  <meta property="og:description" content="A quiet, independent, ad-free Android app sharing a few real positive stories each morning." />
  <meta property="og:image" content="{html.escape(hero_og_image)}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="FeelGoodNews — Quiet Daily Good News" />
  <meta name="twitter:description" content="Free, ad-free, tracker-free positive news app for Android." />
  <meta name="twitter:image" content="{html.escape(hero_og_image)}" />

  <script type="application/ld+json">{json_ld}</script>

  <style>
    :root {{
      --paper: #ffffff;
      --subtle: #f7f7f7;
      --ink: #111111;
      --body: #333333;
      --muted: #666666;
      --line: #dddddd;
      --accent: #111111;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }}
    h1, h2, h3, .brand-name {{
      font-family: Georgia, "Times New Roman", Times, serif;
      font-weight: 700;
      letter-spacing: -0.015em;
    }}
    a {{ color: inherit; }}
    .wrap {{
      max-width: 1000px;
      margin: 0 auto;
      padding: 0 24px;
    }}

    /* Classic newspaper masthead */
    .masthead {{
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      align-items: center;
      padding: 24px 0 18px;
      border-bottom: 3px double var(--ink);
      gap: 12px;
    }}
    .masthead-date {{
      font-size: 12.5px;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--muted);
    }}
    .brand-name {{
      text-decoration: none;
      font-size: 28px;
      color: var(--ink);
      text-align: center;
    }}
    .masthead-right {{
      display: flex;
      justify-content: flex-end;
      align-items: center;
      font-size: 13px;
      color: var(--muted);
    }}
    .lang-links {{
      display: inline-flex;
      gap: 10px;
    }}
    .lang-btn {{
      background: none;
      border: 0;
      padding: 0;
      font: inherit;
      font-size: 13px;
      color: var(--muted);
      cursor: pointer;
    }}
    .lang-btn.active {{
      color: var(--ink);
      font-weight: 700;
      text-decoration: underline;
      text-underline-offset: 4px;
    }}

    /* Hero */
    .hero {{
      padding: 44px 0 38px;
      border-bottom: 1px solid var(--line);
      text-align: center;
    }}
    .hero h1 {{
      margin: 0 auto 14px;
      max-width: 780px;
      font-size: clamp(32px, 4.8vw, 48px);
      line-height: 1.14;
      color: var(--ink);
    }}
    .hero p {{
      margin: 0 auto 24px;
      font-size: 17.5px;
      color: var(--body);
      max-width: 640px;
    }}
    .actions {{
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      align-items: center;
      gap: 14px 22px;
    }}
    .btn-play {{
      display: inline-block;
      background: var(--ink);
      color: #ffffff;
      text-decoration: none;
      font-weight: 600;
      font-size: 15px;
      padding: 12px 24px;
      border-radius: 4px;
      transition: opacity 0.15s ease;
    }}
    .btn-play:hover {{ opacity: 0.85; }}
    .link-subtle {{
      font-size: 14.5px;
      color: var(--body);
      text-decoration: underline;
      text-underline-offset: 4px;
    }}
    .link-subtle:hover {{ color: var(--ink); }}

    /* Today's 3 stories */
    .stories-section {{
      padding: 36px 0 34px;
      border-bottom: 1px solid var(--line);
    }}
    .section-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 22px;
    }}
    .section-top h2 {{
      margin: 0;
      font-size: 24px;
    }}
    .section-note {{
      margin: 0;
      font-size: 13.5px;
      color: var(--muted);
    }}
    .stories {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 28px;
      margin-bottom: 28px;
    }}
    .story {{
      display: flex;
      flex-direction: column;
    }}
    .story-media {{
      aspect-ratio: 1 / 1;
      background: var(--subtle);
      overflow: hidden;
      border: 1px solid var(--line);
      margin-bottom: 14px;
    }}
    .story-media img {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }}
    .img-fallback {{
      height: 100%;
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-family: Georgia, serif;
    }}
    .story-copy {{
      display: flex;
      flex-direction: column;
      flex: 1;
      gap: 7px;
    }}
    .story-cat {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.09em;
    }}
    .story-copy h3 {{
      margin: 0;
      font-size: 19px;
      line-height: 1.28;
      color: var(--ink);
    }}
    .story-hook {{
      margin: 0;
      font-size: 14.5px;
      color: var(--body);
      flex: 1;
    }}
    .story-meta {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-top: 10px;
      padding-top: 10px;
      border-top: 1px solid var(--line);
      font-size: 12.5px;
      color: var(--muted);
    }}
    .story-meta span {{
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .story-meta a {{
      color: var(--ink);
      text-decoration: underline;
      text-underline-offset: 3px;
      font-weight: 600;
      white-space: nowrap;
    }}

    .edition-foot {{
      font-size: 15px;
      color: var(--body);
      margin: 0;
      padding-top: 18px;
      border-top: 1px solid var(--line);
    }}
    .edition-foot a {{
      color: var(--ink);
      font-weight: 700;
      text-underline-offset: 3px;
    }}

    /* Full-width 2-column editorial lower section (Quiz + Note) */
    .lower-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 40px;
      padding: 40px 0 48px;
      align-items: start;
    }}
    .lower-grid.single-col {{
      grid-template-columns: 1fr;
    }}

    /* Quiet daily question */
    .quiz-wrap {{
      background: var(--subtle);
      border: 1px solid var(--line);
      padding: 24px 26px;
    }}
    .eyebrow {{
      margin: 0 0 8px;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--muted);
    }}
    .quiz-q {{
      margin: 0 0 16px;
      font-size: 21px;
      line-height: 1.32;
    }}
    .quiz-options {{
      display: grid;
      gap: 8px;
    }}
    .quiz-opt {{
      text-align: left;
      background: #ffffff;
      border: 1px solid #cccccc;
      color: var(--ink);
      font: inherit;
      font-size: 14.5px;
      padding: 11px 14px;
      border-radius: 3px;
      cursor: pointer;
    }}
    .quiz-opt:hover {{ border-color: var(--ink); }}
    .quiz-opt.correct {{
      background: #e9f5ee;
      border-color: #2d6a4f;
      color: #163d2c;
      font-weight: 600;
    }}
    .quiz-opt.wrong {{
      background: #fbeceb;
      border-color: #b84a3e;
      color: #6b241b;
    }}
    .quiz-reveal {{
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid var(--line);
    }}
    .quiz-status {{
      margin: 0 0 6px;
      font-weight: 700;
      color: #2d6a4f;
      font-size: 14.5px;
    }}
    .quiz-exp {{
      margin: 0 0 6px;
      font-size: 14.5px;
      color: var(--body);
    }}
    .quiz-src {{
      margin: 0;
      font-size: 12px;
      color: var(--muted);
    }}

    /* Personal note */
    .note {{
      padding-top: 4px;
    }}
    .note h2 {{
      margin: 0 0 14px;
      font-size: 24px;
    }}
    .note p {{
      margin: 0 0 14px;
      font-size: 15.5px;
      color: var(--body);
    }}
    .note a {{
      color: var(--ink);
      font-weight: 700;
      text-underline-offset: 3px;
    }}

    footer {{
      border-top: 2px solid var(--ink);
      padding: 20px 0 38px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      font-size: 13px;
      color: var(--muted);
    }}
    footer a {{
      color: var(--muted);
      text-decoration: none;
    }}
    footer a:hover {{
      color: var(--ink);
      text-decoration: underline;
    }}

    @media (max-width: 820px) {{
      .stories {{ grid-template-columns: 1fr; }}
      .lower-grid {{ grid-template-columns: 1fr; gap: 28px; }}
      .masthead {{ grid-template-columns: auto 1fr; }}
      .masthead-date {{ display: none; }}
      .brand-name {{ text-align: left; font-size: 23px; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="masthead">
      <span class="masthead-date" data-i18n="date_line">Edition of {html.escape(date_str)}</span>
      <a class="brand-name" href="{SITE_URL}/">FeelGoodNews</a>
      <div class="masthead-right">
        <div class="lang-links" role="group" aria-label="Language">
          <button class="lang-btn active" type="button" data-set-lang="en">EN</button>
          <button class="lang-btn" type="button" data-set-lang="fr">FR</button>
          <button class="lang-btn" type="button" data-set-lang="es">ES</button>
        </div>
      </div>
    </header>

    <main>
      <section class="hero">
        <h1 data-i18n="hero_title">Good things happen every day. They rarely make the front page.</h1>
        <p data-i18n="hero_sub">FeelGoodNews is a quiet, independent Android app built to replace mindless scrolling with a handful of real stories — science breakthroughs, nature recovering, and everyday kindness.</p>
        <div class="actions">
          <a class="btn-play" href="{PLAY_STORE_URL}" target="_blank" rel="noopener noreferrer" data-i18n="cta_play">Get FeelGoodNews on Google Play</a>
          <a class="link-subtle" href="#today" data-i18n="cta_preview">Read three stories from today</a>
        </div>
      </section>

      <section id="today" class="stories-section" aria-labelledby="today-heading">
        <div class="section-top">
          <h2 id="today-heading" data-i18n="today_heading">From today's edition</h2>
          <p class="section-note" data-i18n="today_note">3 of {len(stories)} stories · {html.escape(date_str)}</p>
        </div>

        <div class="stories">
          {''.join(story_cards_html)}
        </div>

        <p class="edition-foot" data-i18n="edition_foot">
          Want the full {len(stories)}-story edition, offline Smile Bank, and daily questions?
          <a href="{PLAY_STORE_URL}" target="_blank" rel="noopener noreferrer">Open FeelGoodNews on Google Play</a> — it's free, with no ads and no tracking.
        </p>
      </section>

      <div class="lower-grid{'' if quiz_section_html else ' single-col'}">
        {quiz_section_html}

        <section class="note" aria-labelledby="note-heading">
          <p class="eyebrow" data-i18n="note_eyebrow">Independent &amp; Ad-Free</p>
          <h2 id="note-heading" data-i18n="note_title">Why this exists</h2>
          <p data-i18n="note_p1">Most news feeds are designed to keep you anxious and scrolling forever. FeelGoodNews is made to be opened once a day, read in two quiet minutes, and closed — leaving you a little calmer and more hopeful than when you arrived.</p>
          <p data-i18n="note_p2">It is an independent project that costs roughly €0.10 to €0.20 a day to run. There are no ads, no paywalls, and no tracking. Any voluntary support goes straight back into operational running costs and new features.</p>
          <p>
            <a href="{PLAY_STORE_URL}" target="_blank" rel="noopener noreferrer" data-i18n="note_play">Download for Android</a>
            &nbsp;·&nbsp;
            <a href="{SUPPORT_URL}" target="_blank" rel="noopener noreferrer" data-i18n="note_support">Support the project</a>
          </p>
        </section>
      </div>
    </main>

    <footer>
      <span>FeelGoodNews · {html.escape(date_str)}</span>
      <div style="display:flex; gap:18px;">
        <a href="{PLAY_STORE_URL}" target="_blank" rel="noopener noreferrer">Google Play</a>
        <a href="{SUPPORT_URL}" target="_blank" rel="noopener noreferrer" data-i18n="footer_support">Support</a>
      </div>
    </footer>
  </div>

  <script>
    const STORIES = {client_stories_json};
    const QUIZ = {quiz_json};
    const STORY_COUNT = {len(stories)};
    const EDITION_DATE = {json.dumps(date_str)};
    const PLAY_URL = {json.dumps(PLAY_STORE_URL)};

    const COPY = {{
      en: {{
        date_line: `Edition of ${{EDITION_DATE}}`,
        hero_title: "Good things happen every day. They rarely make the front page.",
        hero_sub: "FeelGoodNews is a quiet, independent Android app built to replace mindless scrolling with a handful of real stories — science breakthroughs, nature recovering, and everyday kindness.",
        cta_play: "Get FeelGoodNews on Google Play",
        cta_preview: "Read three stories from today",
        today_heading: "From today's edition",
        today_note: `3 of ${{STORY_COUNT}} stories · ${{EDITION_DATE}}`,
        read_source: "Read original →",
        edition_foot_html: `Want the full ${{STORY_COUNT}}-story edition, offline Smile Bank, and daily questions? <a href="${{PLAY_URL}}" target="_blank" rel="noopener noreferrer">Open FeelGoodNews on Google Play</a> — it's free, with no ads and no tracking.`,
        quiz_badge: "A small question for today",
        quiz_right: "Spot on — the world is often doing better than the headlines suggest.",
        quiz_wrong: "Surprising, isn't it? Here is what actually happened:",
        note_eyebrow: "Independent & Ad-Free",
        note_title: "Why this exists",
        note_p1: "Most news feeds are designed to keep you anxious and scrolling forever. FeelGoodNews is made to be opened once a day, read in two quiet minutes, and closed — leaving you a little calmer and more hopeful than when you arrived.",
        note_p2: "It is an independent project that costs roughly €0.10 to €0.20 a day to run. There are no ads, no paywalls, and no tracking. Any voluntary support goes straight back into operational running costs and new features.",
        note_play: "Download for Android",
        note_support: "Support the project",
        footer_support: "Support",
      }},
      fr: {{
        date_line: `Édition du ${{EDITION_DATE}}`,
        hero_title: "De belles choses arrivent chaque jour. Elles font rarement la une.",
        hero_sub: "FeelGoodNews est une application Android sobre et indépendante, pensée pour remplacer le défilement sans fin par quelques vraies histoires qui redonnent confiance — avancées scientifiques, nature qui se régénère et solidarité du quotidien.",
        cta_play: "Télécharger sur Google Play",
        cta_preview: "Lire trois histoires du jour",
        today_heading: "Extrait de l'édition du jour",
        today_note: `3 histoires sur ${{STORY_COUNT}} · ${{EDITION_DATE}}`,
        read_source: "Lire la source →",
        edition_foot_html: `Envie de lire les ${{STORY_COUNT}} histoires du jour, de garder vos favoris hors ligne et de répondre aux quiz ? <a href="${{PLAY_URL}}" target="_blank" rel="noopener noreferrer">Ouvrir FeelGoodNews sur Google Play</a> — gratuit, sans pub et sans pistage.`,
        quiz_badge: "La petite question du jour",
        quiz_right: "Bien vu — le monde avance souvent plus qu'on ne l'imagine.",
        quiz_wrong: "Surprenant, non ? Voici la réalité encourageante :",
        note_eyebrow: "Indépendant & Sans Pub",
        note_title: "Pourquoi ce projet existe",
        note_p1: "La plupart des fils d'actualité sont conçus pour vous garder inquiet et scotché à votre écran. FeelGoodNews est pensée pour être ouverte une fois par jour, lue en deux minutes calmes, puis refermée — avec un peu plus de sérénité.",
        note_p2: "C'est un projet indépendant qui coûte environ 0,10 € à 0,20 € par jour à faire tourner. Aucune publicité, aucun abonnement obligatoire, aucune revente de données. Les dons volontaires financent uniquement les coûts opérationnels et les nouvelles fonctionnalités.",
        note_play: "Télécharger sur Android",
        note_support: "Soutenir le projet",
        footer_support: "Soutenir",
      }},
      es: {{
        date_line: `Edición del ${{EDITION_DATE}}`,
        hero_title: "Cada día ocurren cosas buenas. Casi nunca salen en portada.",
        hero_sub: "FeelGoodNews es una aplicación Android tranquila e independiente, creada para sustituir el scroll infinito por unas pocas historias reales: avances científicos, naturaleza que se recupera y gestos cotidianos de empatía.",
        cta_play: "Descargar en Google Play",
        cta_preview: "Leer tres historias de hoy",
        today_heading: "De la edición de hoy",
        today_note: `3 de ${{STORY_COUNT}} historias · ${{EDITION_DATE}}`,
        read_source: "Leer fuente original →",
        edition_foot_html: `¿Quieres leer las ${{STORY_COUNT}} historias de hoy, guardar tus favoritas sin conexión y responder a las preguntas diarias? <a href="${{PLAY_URL}}" target="_blank" rel="noopener noreferrer">Abrir FeelGoodNews en Google Play</a> — gratis, sin anuncios ni rastreo.`,
        quiz_badge: "Una pequeña pregunta de hoy",
        quiz_right: "¡Exacto — el mundo suele avanzar más de lo que muestran los titulares!",
        quiz_wrong: "Sorprendente, ¿verdad? Esta es la realidad esperanzadora:",
        note_eyebrow: "Independiente y Sin Anuncios",
        note_title: "Por qué existe este proyecto",
        note_p1: "La mayoría de las noticias están diseñadas para mantenerte inquieto y atrapado en la pantalla. FeelGoodNews está hecha para abrirse una vez al día, leerse en dos minutos tranquilos y cerrarse con un poco más de calma.",
        note_p2: "Es un proyecto independiente que cuesta entre 0,10 € y 0,20 € al día. Sin anuncios, sin muros de pago y sin rastreo. Cualquier apoyo voluntario se reinvierte en costes operativos y nuevas funciones.",
        note_play: "Descargar para Android",
        note_support: "Apoyar el proyecto",
        footer_support: "Apoyar",
      }},
    }};

    let currentLang = "en";
    let quizAnswered = null;

    function applyLang(lang) {{
      currentLang = COPY[lang] ? lang : "en";
      document.documentElement.lang = currentLang;
      document.querySelectorAll("[data-set-lang]").forEach(btn => {{
        btn.classList.toggle("active", btn.dataset.setLang === currentLang);
      }});
      const dict = COPY[currentLang];
      document.querySelectorAll("[data-i18n]").forEach(el => {{
        const key = el.dataset.i18n;
        if (key === "edition_foot") {{
          el.innerHTML = dict.edition_foot_html;
        }} else if (dict[key]) {{
          el.textContent = dict[key];
        }}
      }});
      STORIES.forEach(s => {{
        const card = document.querySelector(`[data-story-idx="${{s.idx}}"]`);
        if (!card) return;
        card.querySelector('[data-field="cat"]').textContent = s.cat[currentLang] || s.cat.en;
        card.querySelector('[data-field="title"]').textContent = s.title[currentLang] || s.title.en;
        card.querySelector('[data-field="hook"]').textContent = s.hook[currentLang] || s.hook.en;
      }});
      renderQuiz();
    }}

    function renderQuiz() {{
      if (!QUIZ) return;
      const qEl = document.getElementById("quiz-heading");
      const optsWrap = document.getElementById("quiz-options");
      const rev = document.getElementById("quiz-reveal");
      const status = document.getElementById("quiz-status");
      const exp = document.getElementById("quiz-explanation");
      if (!qEl || !optsWrap) return;

      qEl.textContent = (QUIZ.question && QUIZ.question[currentLang]) || (QUIZ.question && QUIZ.question.en) || "";
      const opts = (QUIZ.options && QUIZ.options[currentLang]) || (QUIZ.options && QUIZ.options.en) || [];
      optsWrap.innerHTML = "";
      opts.forEach((opt, i) => {{
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "quiz-opt";
        btn.textContent = opt;
        if (quizAnswered !== null) {{
          if (i === QUIZ.correctIndex) btn.classList.add("correct");
          else if (i === quizAnswered) btn.classList.add("wrong");
        }}
        btn.onclick = () => {{
          if (quizAnswered !== null) return;
          quizAnswered = i;
          renderQuiz();
        }};
        optsWrap.appendChild(btn);
      }});

      if (quizAnswered !== null && rev) {{
        rev.hidden = false;
        status.textContent = quizAnswered === QUIZ.correctIndex ? COPY[currentLang].quiz_right : COPY[currentLang].quiz_wrong;
        exp.textContent = (QUIZ.explanation && QUIZ.explanation[currentLang]) || (QUIZ.explanation && QUIZ.explanation.en) || "";
      }}
    }}

    document.querySelectorAll("[data-set-lang]").forEach(btn => {{
      btn.addEventListener("click", () => applyLang(btn.dataset.setLang));
    }});

    const browserLang = (navigator.language || "en").slice(0, 2).toLowerCase();
    applyLang(["en", "fr", "es"].includes(browserLang) ? browserLang : "en");
  </script>
</body>
</html>
"""

    index_path = os.path.join(output_dir, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(index_html)

    robots_path = os.path.join(output_dir, "robots.txt")
    with open(robots_path, "w", encoding="utf-8") as f:
        f.write(f"User-agent: *\nAllow: /\nSitemap: {SITE_URL}/sitemap.xml\n")

    sitemap_path = os.path.join(output_dir, "sitemap.xml")
    lastmod = date_str or "2026-01-01"
    with open(sitemap_path, "w", encoding="utf-8") as f:
        f.write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"  <url>\n    <loc>{SITE_URL}/</loc>\n    <lastmod>{html.escape(lastmod)}</lastmod>\n"
            "    <changefreq>daily</changefreq>\n    <priority>1.0</priority>\n  </url>\n"
            "</urlset>\n"
        )

    print(f"✅ Saved SEO landing page: {index_path}")
    return {"index": index_path, "robots": robots_path, "sitemap": sitemap_path}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build public/index.html from a v2 feed JSON.")
    parser.add_argument("--input", default="public/data/v2/latest.json", help="Path to v2 latest.json")
    parser.add_argument("--output-dir", default="public", help="Directory where index.html is written")
    args = parser.parse_args()
    with open(args.input, "r", encoding="utf-8") as f:
        doc = json.load(f)
    write_landing_page(args.output_dir, doc)
