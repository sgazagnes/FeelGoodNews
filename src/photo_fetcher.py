"""
Sustainable Photo-to-Story Matching Engine for FeelGoodNews v2.

Prioritizes open-licensed photography (NASA Images API, Unsplash, Pexels,
Wikimedia Commons) with strict deduplication and attribution, while keeping
legacy AI image generation available as an optional fallback (`hybrid` / `ai`).
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Sequence
import requests

from src.config import PHOTO_USER_AGENT
from src.models import PhotoResult

REQUEST_TIMEOUT = 10

QUERY_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "to", "for", "with", "and", "or", "by",
    "at", "from", "is", "are", "was", "were", "be", "been", "being", "as", "into",
    "new", "how", "why", "what", "when", "where", "who", "this", "that", "these",
    "could", "would", "might", "may", "can", "will", "just", "more", "most",
    "scientists", "researchers", "study", "finds", "find", "reveals", "reveal",
    "shows", "show", "says", "say", "report", "reports", "helps", "help", "make",
    "makes", "future", "major", "rare", "using", "used", "over", "after", "first",
    "breakthrough", "discovery", "discover", "progress", "update", "news", "story",
    "good", "positive", "inspiring", "testing", "tests", "opens", "open", "source",
}


class UsedPhotoRegistry:
    """Tracks previously used photo IDs so photos are never repeated across stories."""

    def __init__(self, path: str, retention_days: int = 180):
        self.path = path
        self.retention_days = retention_days
        self._entries: Dict[str, str] = {}
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.path):
            self._entries = {}
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                self._entries = {str(k): str(v) for k, v in raw.items()}
            self._prune()
        except Exception as exc:
            print(f"⚠️ Failed to load used photo registry {self.path}: {exc}")
            self._entries = {}

    def _prune(self) -> None:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        ).strftime("%Y-%m-%d")
        self._entries = {k: v for k, v in self._entries.items() if v >= cutoff}

    def is_used(self, photo_id: str) -> bool:
        return bool(photo_id) and photo_id in self._entries

    def mark_used(self, photo_id: str) -> None:
        if not photo_id:
            return
        self._entries[photo_id] = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def save(self) -> None:
        self._prune()
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._entries, f, ensure_ascii=False, indent=2)


def _tokenize(text: str) -> set:
    words = re.findall(r"[a-zA-Z]{3,}", (text or "").lower())
    return {w for w in words if w not in QUERY_STOPWORDS}


def lexical_relevance_score(candidate: PhotoResult, target_text: str) -> float:
    """Lightweight offline relevance score comparing candidate alt text to story cues."""
    target_tokens = _tokenize(target_text)
    cand_tokens = _tokenize(candidate.alt)
    if not target_tokens or not cand_tokens:
        return 0.15
    overlap = len(target_tokens & cand_tokens)
    return overlap / max(1, min(len(target_tokens), 6))


def search_nasa_images(
    query: str,
    limit: int = 6,
    session: Optional[requests.Session] = None,
) -> List[PhotoResult]:
    """Queries the free public-domain NASA Image and Video Library (no API key required)."""
    http = session or requests
    try:
        resp = http.get(
            "https://images-api.nasa.gov/search",
            params={"q": query, "media_type": "image", "page_size": limit},
            headers={"User-Agent": PHOTO_USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        items = resp.json().get("collection", {}).get("items", [])
    except Exception as exc:
        print(f"⚠️ NASA Images API error for '{query}': {exc}")
        return []

    results: List[PhotoResult] = []
    for item in items[:limit]:
        data_list = item.get("data") or []
        links = item.get("links") or []
        if not data_list or not links:
            continue
        meta = data_list[0]
        href = next(
            (lnk.get("href") for lnk in links if lnk.get("render") == "image"), None
        ) or links[0].get("href")
        nasa_id = meta.get("nasa_id") or href
        if not href:
            continue
        photographer = meta.get("photographer") or meta.get("center") or "NASA"
        alt = f"{meta.get('title', '')} {meta.get('description', '')[:160]}".strip()
        results.append(
            PhotoResult(
                url=href,
                source="nasa",
                mode="photo",
                credit_name=f"NASA / {photographer}" if photographer != "NASA" else "NASA",
                credit_url=f"https://images.nasa.gov/details/{nasa_id}",
                photo_id=f"nasa:{nasa_id}",
                alt=alt,
            )
        )
    return results


def search_unsplash(
    query: str,
    access_key: Optional[str],
    limit: int = 6,
    session: Optional[requests.Session] = None,
) -> List[PhotoResult]:
    """Queries Unsplash portrait photography API with required photographer attribution."""
    if not access_key:
        return []
    http = session or requests
    try:
        resp = http.get(
            "https://api.unsplash.com/search/photos",
            params={
                "query": query,
                "orientation": "portrait",
                "per_page": limit,
                "content_filter": "high",
            },
            headers={
                "Authorization": f"Client-ID {access_key}",
                "Accept-Version": "v1",
                "User-Agent": PHOTO_USER_AGENT,
            },
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        items = resp.json().get("results", [])
    except Exception as exc:
        print(f"⚠️ Unsplash API error for '{query}': {exc}")
        return []

    results: List[PhotoResult] = []
    for item in items[:limit]:
        urls = item.get("urls") or {}
        url = urls.get("regular") or urls.get("full")
        if not url:
            continue
        user = item.get("user") or {}
        name = user.get("name") or "Unsplash Photographer"
        profile = (user.get("links") or {}).get("html") or "https://unsplash.com"
        credit_url = f"{profile}?utm_source=feelgoodnews&utm_medium=referral"
        alt = item.get("alt_description") or item.get("description") or ""
        results.append(
            PhotoResult(
                url=url,
                source="unsplash",
                mode="photo",
                credit_name=f"{name} (Unsplash)",
                credit_url=credit_url,
                photo_id=f"unsplash:{item.get('id')}",
                alt=alt,
            )
        )
    return results


def search_pexels(
    query: str,
    api_key: Optional[str],
    limit: int = 6,
    session: Optional[requests.Session] = None,
) -> List[PhotoResult]:
    """Queries Pexels portrait photography API (optional secondary provider)."""
    if not api_key:
        return []
    http = session or requests
    try:
        resp = http.get(
            "https://api.pexels.com/v1/search",
            params={"query": query, "orientation": "portrait", "per_page": limit},
            headers={"Authorization": api_key, "User-Agent": PHOTO_USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        photos = resp.json().get("photos", [])
    except Exception as exc:
        print(f"⚠️ Pexels API error for '{query}': {exc}")
        return []

    results: List[PhotoResult] = []
    for photo in photos[:limit]:
        src = photo.get("src") or {}
        url = src.get("large2x") or src.get("portrait") or src.get("large")
        if not url:
            continue
        photographer = photo.get("photographer") or "Pexels Contributor"
        results.append(
            PhotoResult(
                url=url,
                source="pexels",
                mode="photo",
                credit_name=f"{photographer} (Pexels)",
                credit_url=photo.get("url") or "https://www.pexels.com",
                photo_id=f"pexels:{photo.get('id')}",
                alt=photo.get("alt") or "",
            )
        )
    return results


def search_wikimedia_commons(
    query: str,
    limit: int = 5,
    session: Optional[requests.Session] = None,
) -> List[PhotoResult]:
    """Queries Wikimedia Commons for freely licensed photography (no API key required)."""
    http = session or requests
    try:
        resp = http.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": limit,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|size|mime",
                "iiurlwidth": 1080,
            },
            headers={"User-Agent": PHOTO_USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        pages = (resp.json().get("query") or {}).get("pages") or {}
    except Exception as exc:
        print(f"⚠️ Wikimedia Commons API error for '{query}': {exc}")
        return []

    results: List[PhotoResult] = []
    for page_id, page in pages.items():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        if (info.get("width") or 0) < 600 or (info.get("height") or 0) < 500:
            continue
        url = info.get("thumburl") or info.get("url")
        if not url:
            continue
        meta = info.get("extmetadata") or {}
        artist_html = (meta.get("Artist") or {}).get("value", "")
        artist = re.sub(r"<[^>]+>", "", artist_html).strip()[:60] or "Wikimedia Commons"
        desc_html = (meta.get("ImageDescription") or {}).get("value", "")
        desc = re.sub(r"<[^>]+>", "", desc_html).strip()[:160]
        title = page.get("title", "").replace("File:", "")
        results.append(
            PhotoResult(
                url=url,
                source="wikimedia",
                mode="photo",
                credit_name=f"{artist} (Wikimedia)",
                credit_url=info.get("descriptionurl") or "https://commons.wikimedia.org",
                photo_id=f"wikimedia:{page_id}",
                alt=f"{title} {desc}".strip(),
            )
        )
    return results


def build_fallback_queries(title: str, category: str) -> List[str]:
    """
    Extracts concrete photographic keywords from a headline when LLM photo_queries
    are absent (e.g., when re-photoing existing v1 JSON files without OpenAI calls).
    """
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", title or "")
    keywords: List[str] = []
    for word in cleaned.split():
        lw = word.lower()
        if len(lw) >= 4 and lw not in QUERY_STOPWORDS and lw not in keywords:
            keywords.append(lw)

    primary = " ".join(keywords[:3]) if keywords else ""
    secondary = " ".join(keywords[:2]) if len(keywords) >= 2 else ""

    category_defaults = {
        "health": "medical research healthcare smiling",
        "environment": "lush green forest nature sunlight",
        "technology": "renewable solar clean technology",
        "human_rights": "diverse community hands together",
        "space": "deep space nebula stars galaxy",
        "culture": "art gallery museum warm light",
        "everyday_heroes": "community volunteers helping smiling",
    }
    norm_cat = (
        (category or "")
        .lower()
        .replace("&", "")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")
    )
    fallback = category_defaults.get(norm_cat, "hopeful sunlight nature community")

    queries: List[str] = []
    for q in (primary, secondary, fallback):
        if q and q not in queries:
            queries.append(q)
    return queries


class SustainablePhotoFetcher:
    """Orchestrates multi-source portrait photo search, deduplication, and relevance ranking."""

    def __init__(
        self,
        registry_path: str = "public/data/used_photo_ids.json",
        unsplash_access_key: Optional[str] = None,
        pexels_api_key: Optional[str] = None,
        llm_client=None,
        llm_model: str = "gpt-4.1-mini",
        session: Optional[requests.Session] = None,
    ):
        self.registry = UsedPhotoRegistry(registry_path)
        self.unsplash_access_key = unsplash_access_key
        self.pexels_api_key = pexels_api_key
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.session = session

    def _pick_best_candidate(
        self,
        candidates: Sequence[PhotoResult],
        title: str,
        visual_subject: str,
    ) -> Optional[PhotoResult]:
        unused = [c for c in candidates if not self.registry.is_used(c.photo_id)]
        if not unused:
            return None

        target = f"{visual_subject} {title}".strip()

        if self.llm_client and len(unused) > 1:
            try:
                numbered = "\n".join(
                    f"{idx}: [{c.source}] {c.alt[:140] or '(no caption)'}"
                    for idx, c in enumerate(unused[:6])
                )
                prompt = (
                    f"Story: {title}\n"
                    f"Desired visual: {visual_subject}\n"
                    f"Candidates:\n{numbered}\n\n"
                    "Return ONLY the integer index (0-based) of the single most relevant photo, "
                    "or -1 if none fit the story."
                )
                resp = self.llm_client.chat.completions.create(
                    model=self.llm_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=10,
                )
                raw = (resp.choices[0].message.content or "").strip()
                match = re.search(r"-?\d+", raw)
                if match:
                    idx = int(match.group(0))
                    if idx == -1:
                        return None
                    if 0 <= idx < len(unused):
                        return unused[idx]
            except Exception as exc:
                print(f"⚠️ Photo rerank fallback to lexical score: {exc}")

        scored = sorted(
            unused,
            key=lambda c: lexical_relevance_score(c, target),
            reverse=True,
        )
        return scored[0]

    def find_photo_for_story(
        self,
        title: str,
        category: str,
        source_name: str = "",
        photo_queries: Optional[List[str]] = None,
        visual_subject: str = "",
        image_mode: str = "photo",
        legacy_ai_fn: Optional[Callable[[], Optional[str]]] = None,
    ) -> PhotoResult:
        """
        Finds a sustainable attributed photograph for a story.
        image_mode:
          - "photo"  (default): Real open-licensed photos -> editorial typography fallback
          - "hybrid": Real photos -> legacy AI fallback if no match -> editorial
          - "ai":     Legacy AI generation only
        """
        if image_mode == "ai":
            ai_url = legacy_ai_fn() if legacy_ai_fn else None
            if ai_url:
                return PhotoResult(url=ai_url, source="ai", mode="ai")
            # Automatic fallback to Unsplash / NASA photography if AI generation fails
            print("ℹ️ AI image generation unavailable — falling back to Unsplash/NASA photo.")
            return self.find_photo_for_story(
                title=title,
                category=category,
                source_name=source_name,
                photo_queries=photo_queries,
                visual_subject=visual_subject,
                image_mode="photo",
                legacy_ai_fn=None,
            )

        queries = [q.strip() for q in (photo_queries or []) if q and q.strip()]
        if not queries:
            queries = build_fallback_queries(title, category)

        norm_cat = (category or "").lower()
        is_space = "space" in norm_cat or "nasa" in (source_name or "").lower()

        for query in queries[:3]:
            candidates: List[PhotoResult] = []
            if is_space:
                candidates.extend(search_nasa_images(query, limit=5, session=self.session))
            if self.unsplash_access_key:
                candidates.extend(
                    search_unsplash(query, self.unsplash_access_key, limit=5, session=self.session)
                )
            if self.pexels_api_key and len(candidates) < 4:
                candidates.extend(
                    search_pexels(query, self.pexels_api_key, limit=5, session=self.session)
                )
            if not candidates:
                candidates.extend(
                    search_wikimedia_commons(query, limit=4, session=self.session)
                )

            chosen = self._pick_best_candidate(candidates, title, visual_subject or query)
            if chosen:
                self.registry.mark_used(chosen.photo_id)
                return chosen

        if image_mode == "hybrid" and legacy_ai_fn:
            ai_url = legacy_ai_fn()
            if ai_url:
                return PhotoResult(url=ai_url, source="ai", mode="ai")

        return PhotoResult(url=None, source="editorial", mode="editorial")

    def save_registry(self) -> None:
        self.registry.save()
