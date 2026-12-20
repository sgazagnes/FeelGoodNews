"""Domain dataclasses shared across FeelGoodNews backend modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional


@dataclass
class NewsArticle:
    title: str
    summary: str
    content: str
    url: str
    source: str
    published: datetime
    category: str
    sentiment_score: float = 0.0
    is_good_news: bool = False
    reasoning: str = ""
    image_url: str = ""
    image_prompt: str = ""
    dedupe_key: str = ""
    photo_data: Optional[Dict[str, Optional[str]]] = None


@dataclass
class PhotoResult:
    url: Optional[str]
    source: str  # "nasa" | "unsplash" | "pexels" | "wikimedia" | "ai" | "editorial"
    mode: str    # "photo" | "ai" | "editorial"
    credit_name: str = ""
    credit_url: str = ""
    photo_id: str = ""
    alt: str = ""

    def to_public_dict(self) -> Dict[str, Optional[str]]:
        data: Dict[str, Optional[str]] = {
            "url": self.url,
            "source": self.source,
            "mode": self.mode,
        }
        if self.credit_name:
            data["credit_name"] = self.credit_name
        if self.credit_url:
            data["credit_url"] = self.credit_url
        return data
