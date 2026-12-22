#!/usr/bin/env python3
"""Thin CLI entry point for daily FeelGoodNews v1 + v2 feed generation."""

import argparse
from src.config import Settings
from src.pipeline import run_daily_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Generate FeelGoodNews daily v1 + v2 feeds.")
    parser.add_argument(
        "--image-mode",
        choices=["photo", "hybrid", "ai"],
        default=None,
        help="photo (default, Unsplash/NASA/Wikimedia), hybrid (photo -> legacy AI fallback), or ai (legacy FLUX.1)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output root directory (default: public; use staging_public for safe local tests)",
    )
    parser.add_argument("--max-articles", type=int, default=3, help="Max articles per category (default 3 = ~18-21 curated stories/day)")
    parser.add_argument("--max-sources", type=int, default=None, help="Limit RSS sources for fast staging runs")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing output files")
    parser.add_argument("--env-file", default=".env", help="Path to local .env file")
    return parser.parse_args()


def main():
    args = parse_args()
    settings = Settings.from_env(
        dotenv_path=args.env_file,
        image_mode=args.image_mode,
        output_dir=args.output_dir,
    )

    print(
        f"FeelGoodNews Backend | mode={settings.image_mode} | output={settings.output_dir} | "
        f"openai={bool(settings.openai_api_key)} | unsplash={bool(settings.unsplash_access_key)} | "
        f"pexels={bool(settings.pexels_api_key)} | cf={bool(settings.cf_api_token)} | dry_run={args.dry_run}"
    )

    run_daily_pipeline(
        settings=settings,
        max_articles=args.max_articles,
        generate_images=True,
        dry_run=args.dry_run,
        max_sources=args.max_sources,
    )


if __name__ == "__main__":
    main()
