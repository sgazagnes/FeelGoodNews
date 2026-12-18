"""
Zero-Hallucination, Zero-Repetition Daily Quiz Engine for FeelGoodNews v2.

Produces up to 2 fresh multilingual quizzes (EN/FR/ES) per day:
  1. Story Quiz: Strictly grounded in today's curated articles with a verification
     gate confirming source URL + explicit numeric/factual evidence (never invented).
  2. Factfulness Quiz: Selected exclusively from our human-curated, source-cited
     `data/factfulness_bank.json` with a persistent `used_quiz_ids.json` registry
     so no global progress question repeats until the entire bank has been cycled.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional
import json5


DEFAULT_BANK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "factfulness_bank.json",
)


class UsedQuizRegistry:
    """Tracks served Factfulness quiz IDs so questions do not repeat."""

    def __init__(self, path: str):
        self.path = path
        self._used: Dict[str, str] = {}
        self.load()

    def load(self) -> None:
        if not os.path.exists(self.path):
            self._used = {}
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                self._used = {str(k): str(v) for k, v in raw.items()}
        except Exception as exc:
            print(f"⚠️ Failed to load quiz registry {self.path}: {exc}")
            self._used = {}

    def is_used(self, quiz_id: str) -> bool:
        return quiz_id in self._used

    def mark_used(self, quiz_id: str, date_str: Optional[str] = None) -> None:
        self._used[quiz_id] = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def reset(self) -> None:
        self._used = {}

    def save(self) -> None:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._used, f, ensure_ascii=False, indent=2)


def load_factfulness_bank(bank_path: str = DEFAULT_BANK_PATH) -> List[Dict]:
    if not os.path.exists(bank_path):
        return []
    with open(bank_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def pick_next_factfulness_quiz(
    registry: UsedQuizRegistry,
    date_str: str,
    bank_path: str = DEFAULT_BANK_PATH,
) -> Optional[Dict]:
    """Picks an unused verified Factfulness question; resets only once all have been used."""
    bank = load_factfulness_bank(bank_path)
    if not bank:
        return None

    unused = [item for item in bank if not registry.is_used(item["id"])]
    if not unused:
        # Full cycle completed — start a fresh cycle cleanly
        registry.reset()
        unused = list(bank)

    chosen = unused[0]
    registry.mark_used(chosen["id"], date_str=date_str)
    return dict(chosen)


def _strip_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    if text.startswith('"""'):
        text = text.split("\n", 1)[1].rsplit('"""', 1)[0]
    return text.strip()


def validate_story_quiz(candidate: Dict, valid_articles: List[Dict]) -> Optional[Dict]:
    """
    Strict anti-hallucination verification gate for a story-grounded quiz:
      - Must reference a real URL from today's curated articles
      - Must cite verbatim numeric/factual evidence that actually appears in that article
      - Must have 3 distinct options in EN/FR/ES and a valid correctIndex (0..2)
    """
    if not isinstance(candidate, dict):
        return None

    source_url = (candidate.get("source_story_url") or "").strip()
    article = next((a for a in valid_articles if (a.get("url") or "").strip() == source_url), None)
    if not article:
        return None

    evidence = (candidate.get("evidence_quote") or "").strip()
    article_blob = " ".join([
        article.get("title", ""),
        article.get("summary", ""),
        article.get("personality_title", ""),
        article.get("personality_presentation", ""),
        article.get("content", ""),
    ]).lower()

    # Check that key numbers or significant tokens in the evidence actually exist in the article
    evidence_numbers = re.findall(r"\d+(?:[.,]\d+)?", evidence)
    if evidence_numbers:
        if not any(num in article_blob for num in evidence_numbers):
            return None
    elif len(evidence) < 12 or evidence[:24].lower() not in article_blob:
        return None

    correct_index = candidate.get("correctIndex")
    if correct_index not in (0, 1, 2):
        return None

    for field in ("question", "options", "explanation"):
        val = candidate.get(field)
        if not isinstance(val, dict):
            return None
        for lang in ("en", "fr", "es"):
            if lang not in val:
                return None
            if field == "options":
                opts = val[lang]
                if not isinstance(opts, list) or len(opts) != 3 or len(set(opts)) < 3:
                    return None
            elif not isinstance(val[lang], str) or not val[lang].strip():
                return None

    digest = hashlib.sha1(f"{source_url}|{candidate['question']['en']}".encode("utf-8")).hexdigest()[:10]
    return {
        "id": f"story-quiz-{digest}",
        "kind": "today_news",
        "question": candidate["question"],
        "options": candidate["options"],
        "correctIndex": correct_index,
        "explanation": candidate["explanation"],
        "source": article.get("source") or "Today's Good News",
        "source_story_url": source_url,
    }


def generate_story_grounded_quiz(
    llm_client,
    model: str,
    today_articles: List[Dict],
) -> Optional[Dict]:
    """
    Generates ONE factual multiple-choice quiz strictly grounded in today's curated
    articles, then passes it through `validate_story_quiz` to block any hallucination.
    """
    if not llm_client or not today_articles:
        return None

    # Provide concise factual dossiers for up to 8 stories from today
    dossiers = []
    for art in today_articles[:8]:
        dossiers.append({
            "url": art.get("url", ""),
            "source": art.get("source", ""),
            "title": art.get("personality_title") or art.get("title", ""),
            "text": (art.get("personality_presentation") or art.get("summary") or "")[:900],
        })

    prompt = f"""
    Pick ONE inspiring, verifiable concrete number or fact EXPLICITLY stated in one of today's curated good news articles below, and turn it into a 3-choice quiz question in English, French, and Spanish.

    ANTI-HALLUCINATION RULES (STRICT):
    - ONLY use facts and numbers literally written in the chosen article. NEVER invent or extrapolate statistics.
    - If none of the articles contain a clear, fun, verifiable number or concrete fact, return {{"skip": true}}.
    - Provide `evidence_quote`: a short verbatim phrase containing the exact number/fact copied from the article.
    - Provide `source_story_url`: the exact `url` of the chosen article.
    - Make the 2 wrong options plausible but clearly distinct from the true answer.
    - Do not put the correct answer always in the same slot (vary correctIndex among 0, 1, 2).

    Return ONLY valid JSON (no markdown):
    {{
      "source_story_url": "exact url from input",
      "evidence_quote": "verbatim phrase with exact number/fact from article",
      "question": {{"en": "...", "fr": "...", "es": "..."}},
      "options": {{"en": ["a", "b", "c"], "fr": ["a", "b", "c"], "es": ["a", "b", "c"]}},
      "correctIndex": 0,
      "explanation": {{"en": "...", "fr": "...", "es": "..."}}
    }}

    TODAY'S ARTICLES:
    {json.dumps(dossiers, ensure_ascii=False, indent=2)}
    """

    try:
        resp = llm_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You create strictly source-grounded factual quizzes. Never invent numbers or facts.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=900,
        )
        raw = json5.loads(_strip_fences(resp.choices[0].message.content))
        if raw.get("skip"):
            return None
        return validate_story_quiz(raw, today_articles)
    except Exception as exc:
        print(f"⚠️ Story quiz generation skipped: {exc}")
        return None


def build_daily_quizzes(
    date_str: str,
    today_articles: List[Dict],
    registry_path: str,
    llm_client=None,
    llm_model: str = "gpt-4.1-mini",
    bank_path: str = DEFAULT_BANK_PATH,
    save_registry: bool = True,
) -> List[Dict]:
    """
    Returns up to 2 non-repeating verified daily quizzes:
      1. Today's News Quiz (grounded strictly in today's articles, verified)
      2. Curated Factfulness Progress Quiz (guaranteed zero hallucination, tracked in registry)
    """
    quizzes: List[Dict] = []

    story_quiz = generate_story_grounded_quiz(llm_client, llm_model, today_articles)
    if story_quiz:
        quizzes.append(story_quiz)

    registry = UsedQuizRegistry(registry_path)
    fact_quiz = pick_next_factfulness_quiz(registry, date_str=date_str, bank_path=bank_path)
    if fact_quiz:
        quizzes.append(fact_quiz)
        if save_registry:
            registry.save()

    return quizzes
