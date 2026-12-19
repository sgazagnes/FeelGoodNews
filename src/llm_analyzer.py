"""OpenAI LLM sentiment analysis, curation, structured digests, and legacy AI images."""

from __future__ import annotations

import base64
import csv
import hashlib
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


_FLUX_NEGATION_PATTERN = re.compile(
    r",?\s*\b(?:no|without|free of|devoid of|avoiding)\s+"
    r"(?:any\s+)?(?:text|words?|letters?|typography|signage|signs?|captions?|labels?|"
    r"signatures?|watermarks?|humans?|people|faces?|hands?|portraits?)\b[^.,;]*",
    re.IGNORECASE,
)


def _sanitize_flux_prompt(prompt: str) -> str:
    """Strips negated visual phrases that diffusion models tend to render literally."""
    cleaned = _FLUX_NEGATION_PATTERN.sub("", prompt or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;])", r"\1", cleaned)
    cleaned = re.sub(r"([.,;])\s*[.,;]+", r"\1", cleaned)
    return cleaned.strip(" ,;\"'")


DEFAULT_CF_IMAGE_MODEL = "@cf/leonardo/phoenix-1.0"
FALLBACK_CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"

ART_STYLES: Dict[str, str] = {
    "painterly_gouache": (
        "Warm editorial gouache painting inspired by hand-painted animated film backgrounds, "
        "rich opaque matte brushwork, dappled natural lighting, atmospheric depth, harmonious earthy colors"
    ),
    "woodblock_riso": (
        "Modern Japanese woodblock and three-color risograph editorial print on warm off-white paper, "
        "crisp carved linework, limited harmonious spot colors, authentic ink grain and print texture"
    ),
    "vintage_poster": (
        "Vintage mid-century travel and NASA poster art, simplified bold iconic silhouettes, "
        "smooth retro screenprint color gradients, crisp clean edges, subtle warm paper texture"
    ),
    "ink_watercolor": (
        "Editorial magazine illustration in delicate black fountain-pen ink linework and transparent "
        "watercolor washes on cold-press cotton paper, airy white space, organic human brushstrokes"
    ),
}

CATEGORY_STYLE_POOLS: Dict[str, List[str]] = {
    "Space": ["painterly_gouache"],
    "Technology": ["woodblock_riso"],
    "Health": ["woodblock_riso"],
    "Environment": ["vintage_poster"],
    "Everyday Heroes": ["ink_watercolor"],
    "Culture & Arts": ["ink_watercolor", "woodblock_riso"],
    "Human Rights": ["ink_watercolor", "vintage_poster"],
}


def pick_art_style(category: str, title: str) -> tuple[str, str]:
    """Deterministically picks a fitting editorial style from the category's curated pool."""
    pool = CATEGORY_STYLE_POOLS.get(category) or list(ART_STYLES.keys())
    digest = int(hashlib.sha256((title or category or "story").encode("utf-8")).hexdigest(), 16)
    style_key = pool[digest % len(pool)]
    return style_key, ART_STYLES[style_key]


DEFAULT_NEGATIVE_PROMPT = (
    "text, words, letters, typography, captions, numbers, labels, watermark, signature, "
    "signage, street signs, banners, posters, books, newspapers, screens, logos, "
    "photorealistic, 3d render, human faces, portraits, close-up hands, fingers, "
    "distorted anatomy, extra wings, extra rotors, deformed aircraft, mangled machinery"
)


class LLMAnalyzer:
    """Handles LLM interactions for curation, digests, and AI artwork generation."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        model: str = "gpt-4.1-mini",
        use_dall_e: bool = False,
        cf_api_token: Optional[str] = None,
        cf_account_id: Optional[str] = None,
        cf_image_model: str = DEFAULT_CF_IMAGE_MODEL,
        cf_fallback_image_model: str = FALLBACK_CF_IMAGE_MODEL,
        max_phoenix_per_run: int = 8,
    ):
        self.model = model
        self.use_dall_e = use_dall_e
        self.cf_image_model = cf_image_model or DEFAULT_CF_IMAGE_MODEL
        self.cf_fallback_image_model = cf_fallback_image_model or FALLBACK_CF_IMAGE_MODEL
        self.max_phoenix_per_run = max_phoenix_per_run
        self._phoenix_used = 0
        self._cf_quota_exhausted = False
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
            "major scientific/medical/environmental breakthrough, cultural milestone, or meaningful grassroots initiative "
            "that an ordinary reader would actually find moving or remarkable. "
            "Return 0 if it is negative news, politics, celebrity quotes/advice, viral clickbait "
            "('what happened next', 'the part after...'), 'On This Day / Good News in History' roundups, "
            "generic health/lifestyle guides ('X vs Y'), routine FDA/regulatory drug approvals of branded medications "
            "(unless it is a landmark first-ever cure or major global vaccine), university PR / student scholarships / "
            "faculty awards or fellowships (e.g. Marshall/Rhodes/Fulbright winners), or corporate PR / funding notices. "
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
        - Routine regulatory or pharma drug approvals (e.g. "FDA approves <BrandName>" or standard label expansions) — allow ONLY landmark first-in-class cures, major global vaccines, or breakthroughs with clear broad human impact
        - University PR, academic awards, scholarships, fellowships, or faculty prizes (e.g. students winning Marshall/Rhodes/Fulbright scholarships, internal campus programs, or researcher honors)
        - Corporate PR stunts, routine startup funding rounds, earnings, or dry institutional announcements without broad emotional or real-world resonance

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
            f'Select the {max_selected} most inspiring, non-duplicate, diverse stories for "{category}". '
            "Apply the Dinner-Table Test: strongly prefer stories an ordinary reader would feel moved by or excited "
            "to share with a friend (tangible human/community impact, remarkable discoveries, ecological wins) over "
            "dry institutional, regulatory, or academic press releases. "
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
        Uses structured 2-step editorial art direction (main_subject -> good_news_action -> scene)
        to keep every illustration tightly anchored to the real story, uplifting without cheesy
        cliches, and styled in matte print/editorial techniques that avoid glossy AI slop.
        """
        _style_key, style_desc = pick_art_style(article.category, article.title)
        if not self.client:
            return f"A quiet sunlit coastal valley with a clear winding river and clean open sky. {style_desc}."
        excerpt = (article.content or article.summary or "")[:1500]
        prompt = (
            "You are the art director of an acclaimed print magazine (like The New Yorker, Quanta, or Monocle) "
            "commissioning ONE single editorial illustration for this good news story.\n\n"
            "STEP 1 — ANCHOR DIRECTLY TO THE STORY:\n"
            "- Identify the EXACT concrete central subject of the headline/article (e.g., a spiked flu virus, "
            "leaping river salmon, a jaguar crossing a forest corridor, a deep-space telescope, a solar rooftop, "
            "a ceramic subway mosaic, a healthy golden retriever).\n"
            "- Identify ONE clear visual action or contrast that makes the positive news feel uplifting "
            "(e.g., the flu virus dissolving into clear open air; salmon leaping upstream through open rapids; "
            "a cracked cell repairing into crisp healthy structure; two forest canopies reconnecting).\n\n"
            "ANTI-AI-SLOP RULES (CRITICAL):\n"
            "- NEVER substitute generic Hallmark clichés (butterflies, glowing orbs, magic sparkles, floating hearts, "
            "lightbulbs, generic sunrises, seedlings in hands, empty spiderwebs) unless they are literally in the story!\n"
            "- NEVER use cheesy AI-slop buzzwords ('vibrant', 'shimmering', 'ethereal', 'magical', 'stunning', 'dreamy', 'infusing warmth'). "
            "Use vivid, concrete visual details of texture, shape, clean symmetrical geometry (especially for vehicles, aircraft, or spacecraft), foreground/background depth, and natural light.\n"
            "- Write ONE rich, extended concrete visual sentence (35–45 words) featuring the main subject, tangible foreground and background setting details, and directional lighting with calm open space.\n\n"
            "ZERO-TEXT & HUMAN RULES:\n"
            "- NEVER include ANY object that carries written language in real life (no signs, subway boards, banners, "
            "protest placards, storefronts, plaques, medals, books, newspapers, posters, screens, chalkboards, documents, "
            "labels, maps, or packaging).\n"
            "- NEVER describe close-up human faces, portraits, or hands (tiny distant figures/silhouettes only if needed).\n"
            "- Do NOT mention any art medium or style in 'scene' (the editorial print style is appended automatically).\n"
            "- Pure positive phrasing: NEVER write words like 'text', 'words', 'letters', 'sign', 'signature', 'humans', "
            "or 'hands' even in negation.\n\n"
            f"CATEGORY: {article.category}\n"
            f"TITLE: {article.title}\n"
            f"SUMMARY: {article.summary}\n"
            f"CONTENT: {excerpt}\n\n"
            "Return ONLY valid JSON (no markdown):\n"
            "{\n"
            '  "main_subject": "Exact concrete subject from the story",\n'
            '  "good_news_action": "Visual action showing the positive outcome",\n'
            '  "scene": "One rich extended 35-45 word concrete visual sentence depicting main_subject + good_news_action with clean geometry, foreground/background depth, and directional lighting"\n'
            "}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a disciplined print magazine art director. You anchor illustrations strictly "
                            "to the real concrete subject of the story, ban generic cliches and glossy AI buzzwords, "
                            "and never include signage, paper, screens, or close-up faces/hands."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=220,
            )
            self._log_usage("image_prompt", response)
            raw = _strip_code_fences(response.choices[0].message.content or "")
            scene = ""
            try:
                parsed = json5.loads(raw)
                scene = (parsed.get("scene") or "").strip()
            except Exception:
                scene = raw.strip()
            scene = _sanitize_flux_prompt(scene)
            if not scene:
                scene = "A clear sunlit valley with a winding river and open sky"
            scene = scene.rstrip(".")
            return f"{scene}. {style_desc}."
        except Exception as exc:
            print(f"⚠️ Image prompt error: {exc}")
            return f"A clear sunlit valley with a winding river and open sky. {style_desc}."

    def _call_cf_image_model(self, target_model: str, prompt: str) -> tuple[Optional[bytes], bool]:
        """Calls a single Cloudflare Workers AI image model. Returns (image_bytes, quota_exhausted)."""
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{self.cf_account_id.strip()}/ai/run/{target_model}"
        )
        headers = {"Authorization": f"Bearer {self.cf_api_token.strip()}"}

        if "flux-2-" in target_model:
            files = {
                "prompt": (None, prompt),
                "width": (None, "512"),
                "height": (None, "512"),
            }
            response = requests.post(url, headers=headers, files=files, timeout=60)
        elif "phoenix" in target_model:
            response = requests.post(
                url,
                headers=headers,
                json={
                    "prompt": prompt,
                    "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    "width": 512,
                    "height": 512,
                    "num_steps": 15,
                },
                timeout=60,
            )
        elif "lucid-origin" in target_model:
            response = requests.post(
                url,
                headers=headers,
                json={
                    "prompt": prompt,
                    "width": 512,
                    "height": 512,
                    "num_steps": 15,
                },
                timeout=60,
            )
        else:
            response = requests.post(
                url,
                headers=headers,
                json={"prompt": prompt},
                timeout=60,
            )

        content_type = (response.headers.get("content-type") or "").lower()
        if not response.ok:
            print(f"⚠️ CF Workers AI error ({response.status_code}) [{target_model}]: {response.text[:300]}")
            return None, response.status_code == 429

        if content_type.startswith("image/"):
            return response.content, False

        data = response.json()
        if not data.get("success", True):
            print(f"⚠️ CF Workers AI error [{target_model}]: {data}")
            return None, False
        result = data.get("result") or {}
        image_base64 = result.get("image") or data.get("image")
        if not image_base64:
            print(f"⚠️ CF Workers AI missing image payload [{target_model}]: {data}")
            return None, False
        return base64.b64decode(image_base64), False

    def generate_image_cf(
        self,
        prompt: str,
        article_title: str,
        output_dir: str = "public",
        overwrite: bool = False,
        model: Optional[str] = None,
    ) -> Optional[str]:
        """
        Generates artwork via Cloudflare Workers AI with free-tier budget awareness:
        - Uses Leonardo Phoenix 1.0 (with native negative_prompt) for up to `max_phoenix_per_run`
          images per run (~5,440 Neurons for 8 images).
        - Automatically switches to FLUX.2 klein 4B (~190 Neurons/img) for remaining stories so the
          full daily edition stays inside Cloudflare's 10,000 free Neurons/day pool.
        - Also falls back from Phoenix to FLUX.2 klein 4B on transient errors, and short-circuits
          to Unsplash/NASA if Cloudflare's daily 429 limit is reached.
        """
        if not self.cf_api_token or not self.cf_account_id:
            return None
        if self._cf_quota_exhausted and not model:
            return None

        safe_title = re.sub(r"[^\w\s-]", "", article_title).strip()
        safe_title = re.sub(r"[-\s]+", "-", safe_title)[:50]
        images_dir = os.path.join(output_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        filename = os.path.join(images_dir, f"news_image_{safe_title}.png")
        if os.path.exists(filename) and not overwrite:
            return filename

        # Pick primary model (respecting explicit override or daily Phoenix cap)
        if model:
            candidate_models = [model.strip()]
        else:
            primary = (self.cf_image_model or DEFAULT_CF_IMAGE_MODEL).strip()
            fallback = (self.cf_fallback_image_model or FALLBACK_CF_IMAGE_MODEL).strip()
            if "phoenix" in primary and self._phoenix_used >= self.max_phoenix_per_run:
                candidate_models = [fallback]
            elif primary != fallback:
                candidate_models = [primary, fallback]
            else:
                candidate_models = [primary]

        for target_model in candidate_models:
            try:
                image_bytes, quota_hit = self._call_cf_image_model(target_model, prompt)
                if quota_hit:
                    self._cf_quota_exhausted = True
                    return None
                if image_bytes:
                    image = Image.open(BytesIO(image_bytes))
                    if image.size != (512, 512):
                        image = image.resize((512, 512), Image.LANCZOS)
                    image.save(filename, format="PNG", optimize=True)
                    if "phoenix" in target_model:
                        self._phoenix_used += 1
                    print(f"✅ Saved artwork [{target_model.split('/')[-1]}]: {filename}")
                    return filename
            except Exception as exc:
                print(f"⚠️ CF image error [{target_model}]: {exc}")

        return None
