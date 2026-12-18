#!/usr/bin/env python3
"""Prunes v1 and v2 dated JSON files older than 7 days while preserving latest.json and used_photo_ids.json."""

import json
import os
import re
from datetime import datetime, timedelta, timezone

DATA_DIR = "public/data"
V2_DIR = os.path.join(DATA_DIR, "v2")
IMAGE_PREFIX = "public/images/"
DATE_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})_.*\.json$")


def cleanup_directory(folder: str, cutoff: datetime, prune_images: bool = False):
    deleted_jsons = []
    deleted_images = []
    if not os.path.isdir(folder):
        return deleted_jsons, deleted_images

    for filename in os.listdir(folder):
        match = DATE_PATTERN.match(filename)
        if not match:
            continue
        date_str = match.group(1)
        try:
            file_date = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if file_date >= cutoff:
            continue

        filepath = os.path.join(folder, filename)
        if prune_images:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for article in data.get("articles", []):
                    image_path = article.get("image_url", "")
                    if (
                        isinstance(image_path, str)
                        and image_path.startswith(IMAGE_PREFIX)
                        and os.path.exists(image_path)
                        and "fallback" not in image_path
                    ):
                        os.remove(image_path)
                        deleted_images.append(image_path)
            except Exception as exc:
                print(f"Error reading {filepath}: {exc}")

        os.remove(filepath)
        deleted_jsons.append(filepath)

    return deleted_jsons, deleted_images


def main():
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    v1_jsons, v1_imgs = cleanup_directory(DATA_DIR, cutoff, prune_images=True)
    v2_jsons, _ = cleanup_directory(V2_DIR, cutoff, prune_images=False)

    all_jsons = v1_jsons + v2_jsons
    if all_jsons:
        print("Deleted old JSON files:")
        for p in all_jsons:
            print(f" - {p}")
    else:
        print("No old JSON files to delete.")

    if v1_imgs:
        print("Deleted associated legacy images:")
        for p in v1_imgs:
            print(f" - {p}")
    else:
        print("No associated images to delete.")


if __name__ == "__main__":
    main()
