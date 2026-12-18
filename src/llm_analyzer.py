"""OpenAI LLM sentiment analysis, curation, structured digests, and legacy AI images."""

from __future__ import annotations

import base64
import csv
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO
from typing import Dict, List, Optional
import json5
import requests
from PIL import Image

from src.models import NewsArticle


def _strip_code_fences(text: str) -> str:
    content = (text or "").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    if content.startswith('"""'):
        content = content.split("\n", 1)[1].rsplit('"""', 1)[0]
    return content.strip()


class LLMAnalyzer:
    """Handles LLM interactions for curation, digests, and optional legacy AI images."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        model: str = "gpt-4.1-mini",
        use_dall_e: bool = False,
        cf_api_token: Optional[str] = None,
        cf_account_id: Optional[str] = None,
    ):
        self.model = model
        self.use_dall_e = use_dall_e
        self.client = None
        if openai_api_key:
            from openai import OpenAI

            self.client = OpenAI(api_key=openai_api_key)

        self.cf_api_token = cf_api_token
        self.cf_account_id = cf_account_id

        self._token_rows: List[Dict] = []
        self._token_totals: Dict[str, int] = defaultdict(int)
        self._token_csv_path = "public/data/token_usage.csv"

    def _log_usage(self, stage: str, response, model: Optional[str] = None) -> None:
        usage = getattr(response, "usage", None)
        if not usage:
            return
        pt = getattr(usage, "prompt_tokens", 0) or 0
        ct = getattr(usage, "completion_tokens", 0) or 0
        tt = getattr(usage, "total_tokens", 0) or (pt + ct)
        self._token_rows.append({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "stage": stage,
            "model": model or self.model,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
        })
        self._token_totals["prompt_tokens"] += pt
        self._token_totals["completion_tokens"] += ct
        self._token_totals["total_tokens"] += tt

    def save_token_csv(self, path: Optional[str] = None) -> None:
        path = path or self._token_csv_path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        header = ["timestamp", "stage", "model", "prompt_tokens", "completion_tokens", "total_tokens"]
        need_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            if need_header:
                writer.writeheader()
            for row in self._token_rows:
                writer.writerow(row)
            writer.writerow({
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                "stage": "RUN_TOTAL",
                "model": "",
                "prompt_tokens": self._token_totals["prompt_tokens"],
                "completion_tokens": self._token_totals["completion_tokens"],
                "total_tokens": self._token_totals["total_tokens"],
            })

    def preanalyze_news_sentiment(self, title: str, summary: str) -> int:
        if not self.client:
            return 0
        prompt_system = (
            "You are a strict news filter trained to detect genuinely inspiring, substantive good news "
            "using just the headline and short summary. Return 1 ONLY if it reports a real event, "
            "scientific/medical/environmental breakthrough, cultural milestone, or meaningful grassroots initiative. "
            "Return 0 if it is negative news, politics, celebrity quotes/advice, viral clickbait "
            "('what happened next', 'the part after...'), 'On This Day / Good News in History' roundups, "
            "generic health/lifestyle guides ('X vs Y'), or corporate PR. "
            "Output ONLY 0 or 1."
        )
        prompt_user = f"TITLE: {title}\nSUMMARY: {summary[:120]}"
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt_system},
                {"role": "user", "content": prompt_user},
            ],
            temperature=0.3,
            max_tokens=16,
        )
        self._log_usage("pre_sentiment", response)
        raw = (response.choices[0].message.content or "0").strip()
        return 1 if raw.startswith("1") else 0

    def analyze_news_sentiment(self, title: str, summary: str, content: str) -> Dict:
        prompt_system = """
        You are a news filter trained to detect genuinely **inspiring good news** — stories that make people feel **hopeful, emotionally uplifted, empathetic, or curious**.

        A news article qualifies ONLY if all three apply:
        - Positive real-world impact (tangible benefit to people, communities, culture, science, or environment)
        - Significance & Scope (meaningful beyond private PR, celebrity advice, or viral anecdotes)
        - Substance (focused on a single concrete recent news event with clear context)

        REJECT (is_good_news = false) if ANY apply:
        - "On This Day / Good News in History" or daily roundup / listicle posts
        - Celebrity quotes, personal advice, entertainment, or grief stories
        - Generic health/lifestyle explainers or guides (e.g. "X vs Y", "How to...")
        - Viral social-media clickbait headlines ("what happened next", "you won't believe")
        - Corporate PR stunts, feel-good marketing, or trivial personal anecdotes without wider impact

        Assign exactly ONE **category** from this list:
        - Health (medicine, public health, mental wellbeing, medical breakthroughs)
        - Environment (climate action, conservation, wildlife recovery, renewable energy)
        - Technology (positive innovations, clean tech, accessible tools, scientific breakthroughs)
        - Human Rights (equality, accessibility, freedom, justice, humanitarian progress)
        - Space (astronomy, space exploration, planetary science)
        - Culture & Arts (museums, music, literature, heritage preservation, uplifting cultural initiatives)
        - Everyday Heroes (grassroots community efforts, ordinary people helping neighbors, local kindness, citizen-led solidarity)

        Respond ONLY in valid JSON (no markdown):
        {
          "is_good_news": true/false,
          "sentiment_score": 0.0-1.0,
          "category": "Health | Environment | Technology | Human Rights | Space | Culture & Arts | Everyday Heroes",
          "reasoning": "Brief explanation of your decision",
          "key_positive_elements": ["point1", "point2"],
          "dedupe_key": "<=10-word noun phrase uniquely identifying this story"
        }
        """
        prompt_user = f"TITLE: {title}\nSUMMARY: {summary}\nCONTENT: {content}"
        if not self.client:
            return {"is_good_news": False, "sentiment_score": 0.0, "category": "Everyday Heroes", "reasoning": "No LLM client"}

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt_system},
                {"role": "user", "content": prompt_user},
            ],
            temperature=0.3,
            max_tokens=1000,
        )
        self._log_usage("sentiment", response)
        return json5.loads(_strip_code_fences(response.choices[0].message.content))

    def select_top_articles_with_llm(
        self, category: str, articles: List[NewsArticle], max_selected: int = 4
    ) -> List[NewsArticle]:
        if not self.client or len(articles) <= max_selected:
            return sorted(articles, key=lambda x: x.sentiment_score, reverse=True)[:max_selected]

        candidates = [
            {
                "index": i,
                "title": a.title,
                "summary": a.summary,
                "dedupe_key": a.dedupe_key,
                "sentiment_score": a.sentiment_score,
            }
            for i, a in enumerate(articles)
        ]
        prompt = (
            f'Select the {max_selected} best, non-duplicate, diverse inspiring stories for "{category}". '
            f"Return strictly a JSON array of integer indices.\nCANDIDATES:\n{json.dumps(candidates, indent=2)}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
            )
            self._log_usage("article_selection", response)
            indices = json.loads(_strip_code_fences(response.choices[0].message.content))
            selected = [articles[i] for i in indices if isinstance(i, int) and 0 <= i < len(articles)]
            return selected or sorted(articles, key=lambda x: x.sentiment_score, reverse=True)[:max_selected]
        except Exception as exc:
            print(f"⚠️ LLM selection failed for {category}: {exc}")
            return sorted(articles, key=lambda x: x.sentiment_score, reverse=True)[:max_selected]

    def generate_summary_response(self, article: NewsArticle) -> Optional[Dict]:
        if not self.client:
            return None
        prompt_system = """
        You're a journalist with a talent for warm storytelling and clarity. Write a compelling, structured news summary in simple language understandable by a 12-year-old — no jargon, no generic filler.

        Start each section with bold double asterisks and normal capitalization:
        **Context** – Brief background
        **What happened** – Core story (who, when, how)
        **Impact** – Specific, concrete importance
        **What's next** – Next steps
        **One-sentence takeaway** – Single vivid summary line

        Also provide:
        - A punchy, warm 1-sentence hook (max 25 words) for a mobile vertical story card
        - 3 concrete photography search queries (ordered specific -> broader, visual scenes/nouns only — never abstract words like "breakthrough")
        - A brief visual_subject describing the ideal real photograph
        - Translations of title, hook, and structured text into French and Spanish

        Return ONLY valid JSON (no markdown):
        {
          "title": "English headline",
          "hook": "English 1-sentence hook",
          "text": "Structured English text",
          "title_fr": "French headline",
          "hook_fr": "French 1-sentence hook",
          "text_fr": "Structured French text",
          "title_es": "Spanish headline",
          "hook_es": "Spanish 1-sentence hook",
          "text_es": "Structured Spanish text",
          "photo_queries": ["specific photo scene", "broader visual scene", "fallback subject"],
          "visual_subject": "Concrete description of ideal photograph"
        }
        """
        prompt_user = (
            f"NEWS TITLE: {article.title}\n"
            f"NEWS SUMMARY: {article.summary}\n"
            f"NEWS CONTENT: {article.content}\n"
            f"POSITIVE ELEMENTS: {article.reasoning}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt_system},
                    {"role": "user", "content": prompt_user},
                ],
                temperature=0.6,
                max_tokens=2000,
            )
            self._log_usage("final_summary_en", response)
            return json5.loads(_strip_code_fences(response.choices[0].message.content))
        except Exception as exc:
            print(f"⚠️ Summary generation error: {exc}")
            return None

    def generate_category_summary(self, articles: List[Dict], category: str) -> str:
        if not self.client or not articles:
            return ""
        titles = "\n".join(f"- {a['title']}" for a in articles)
        prompt = (
            f"Summarize today's {category} good news headlines into one concise, warm sentence "
            f"highlighting the main themes without listing titles:\n{titles}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You summarize positive news concisely."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=300,
            )
            self._log_usage("category_summary", response)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            print(f"⚠️ Category summary error: {exc}")
            return ""

    def generate_image_prompt(self, article: NewsArticle) -> str:
        """
        Builds a minimalist editorial gouache/illustration prompt optimized for
        FLUX.1 schnell: pure visual objects/nature, zero text-bearing objects
        (signs/screens/books/banners), zero hands/faces, and no negative phrasing
        that diffusion models misinterpret.
        """
        if not self.client:
            return (
                "Minimalist warm gouache editorial painting of a peaceful sunlit landscape "
                "with soft natural colors, simple organic shapes, calm atmosphere"
            )
        prompt = (
            "Write ONE concise image-generation prompt (1-2 sentences) for FLUX.1 schnell "
            "to illustrate this good news story.\n\n"
            "STRICT VISUAL RULES:\n"
            "- Style: minimalist warm editorial gouache painting or flat modern illustration, soft natural colors, generous calm background\n"
            "- Subject: ONE single concrete visual element from the story — an animal, plant, landscape, celestial body, architecture, or simple everyday object\n"
            "- CRITICAL FOR ZERO TEXT IN IMAGE: NEVER depict signs, banners, books, newspapers, posters, screens, chalkboards, documents, labels, maps, or storefronts — pick a pure visual/nature/object scene instead\n"
            "- CRITICAL FOR SIMPLE ART: NEVER describe human hands, faces, portraits, or crowds (pure objects/nature/animals/landscapes only, or tiny distant silhouettes at most)\n"
            "- CRITICAL FOR FLUX PROMPTING: Describe ONLY what SHOULD appear in the painting. Do NOT write words like 'text', 'words', 'letters', 'humans', or 'hands' even in negation (diffusion models render negated words!)\n\n"
            f"TITLE: {article.title}\n"
            f"SUMMARY: {article.summary}\n\n"
            "Output ONLY the positive visual description."
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You write pure positive visual descriptions for minimalist gouache paintings containing zero signage, paper, screens, or portraits.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=150,
            )
            self._log_usage("image_prompt", response)
            return (response.choices[0].message.content or "").strip()
        except Exception as exc:
            print(f"⚠️ Image prompt error: {exc}")
            return (
                "Minimalist warm gouache editorial painting of a sunlit natural scene, "
                "calm organic shapes, soft earthy palette, peaceful light"
            )

    def generate_image_cf(
        self, prompt: str, article_title: str, output_dir: str = "public"
    ) -> Optional[str]:
        """Generates minimalist artwork via Cloudflare Workers AI REST endpoint (FLUX.1 schnell)."""
        if not self.cf_api_token or not self.cf_account_id:
            return None
        safe_title = re.sub(r"[^\w\s-]", "", article_title).strip()
        safe_title = re.sub(r"[-\s]+", "-", safe_title)[:50]
        images_dir = os.path.join(output_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        filename = os.path.join(images_dir, f"news_image_{safe_title}.png")
        if os.path.exists(filename):
            return filename
        try:
            url = (
                f"https://api.cloudflare.com/client/v4/accounts/"
                f"{self.cf_account_id.strip()}/ai/run/@cf/black-forest-labs/flux-1-schnell"
            )
            response = requests.post(
                url,
                headers={"Authorization": f"Bearer {self.cf_api_token.strip()}"},
                json={"prompt": prompt, "num_steps": 6},
                timeout=45,
            )
            data = response.json()
            if not response.ok or not data.get("success"):
                print(f"⚠️ CF Workers AI error ({response.status_code}): {data}")
                return None

            result = data.get("result") or {}
            image_base64 = result.get("image") or data.get("image")
            if not image_base64:
                print(f"⚠️ CF Workers AI missing image payload: {data}")
                return None

            image_bytes = base64.b64decode(image_base64)
            image = Image.open(BytesIO(image_bytes)).resize((512, 512), Image.LANCZOS)
            image.save(filename, format="PNG", optimize=True)
            print(f"✅ Saved artwork: {filename}")
            return filename
        except Exception as exc:
            print(f"⚠️ CF image error: {exc}")
            return None
