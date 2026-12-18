# FeelGoodNews Backend (v2)

Automated daily curation pipeline for [FeelGoodNews](https://play.google.com/store/apps/details?id=com.simongazagnes.feelgoodnews): fetches 34 verified positive/science/culture RSS sources in parallel, filters and writes concise EN/FR/ES stories via `gpt-4.1-mini`, generates minimalist editorial gouache artwork via FLUX.1 schnell (or open-licensed Unsplash/NASA photography), builds 2 non-repeating verified daily quizzes, and writes backward-compatible v1 + slim v2 static JSON feeds for Netlify.

## Project Structure

```text
├── generate_daily.py          # Main daily CLI entry point (used by GitHub Actions)
├── preview_photos.py          # Zero-OpenAI Unsplash/NASA photo preview tool
├── data/
│   └── factfulness_bank.json  # 24 verified, source-cited global progress quizzes (EN/FR/ES)
├── src/
│   ├── config.py              # .env loader, Settings, 34 RSS sources, 7 v2 categories
│   ├── models.py              # NewsArticle & PhotoResult dataclasses
│   ├── rss_scraper.py         # RSS parsing, article extraction, deduplication
│   ├── llm_analyzer.py        # OpenAI curation, digests, minimalist FLUX.1 prompts, token CSV
│   ├── photo_fetcher.py       # Optional NASA / Unsplash / Pexels / Wikimedia matcher
│   ├── quiz_generator.py      # Verified story quiz + non-repeating Factfulness quiz selector
│   ├── translators.py         # DeepL / Google translation helpers
│   ├── feed_writer.py         # Dual v1 (Play Store safe) + slim v2 unified feed writer
│   └── pipeline.py            # Parallelized orchestrator
├── scripts/
│   ├── audit_rss_sources.py   # Live reachability audit for RSS feeds
│   └── cleanup.py             # Prunes v1/v2 dated feeds older than 7 days
└── tests/
    └── test_v2_pipeline.py    # Offline pytest suite
```

## Local Usage & Safe Staging

Put local API keys in `.env` (never committed):

```bash
OPENAI_API_KEY=...
CLOUDFLARE_API_TOKEN=...
CLOUDFLARE_ACCOUNT_ID=...
DEEPL_API_KEY=...
# Optional for --image-mode photo|hybrid:
UNSPLASH_ACCESS_KEY=...
```

Run safely into `staging_public/` without touching live `public/`:

```bash
python3 generate_daily.py --output-dir staging_public --image-mode ai --max-sources 6 --max-articles 2
```

Run offline tests:

```bash
pytest tests/test_v2_pipeline.py -v
```

Audit RSS feeds anytime:

```bash
python3 scripts/audit_rss_sources.py
```
