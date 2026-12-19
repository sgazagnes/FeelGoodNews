import json
import os
import sys
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Settings, canonicalize_category, load_dotenv_file
from src.feed_writer import build_v2_feed_document, write_dual_outputs
from src.llm_analyzer import LLMAnalyzer, _sanitize_flux_prompt
from src.photo_fetcher import (
    SustainablePhotoFetcher,
    UsedPhotoRegistry,
    build_fallback_queries,
    search_pexels,
    search_unsplash,
)
from src.quiz_generator import (
    UsedQuizRegistry,
    build_daily_quizzes,
    pick_next_factfulness_quiz,
    validate_story_quiz,
)
from preview_photos import find_latest_date, render_preview_html


def _mock_response(payload, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_dotenv_loader_respects_existing_env(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "UNSPLASH_ACCESS_KEY=from_dotenv\nOPENAI_API_KEY='from_dotenv_openai'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "from_ci_secret")
    monkeypatch.delenv("UNSPLASH_ACCESS_KEY", raising=False)

    settings = Settings.from_env(dotenv_path=str(env_file))
    assert settings.unsplash_access_key == "from_dotenv"
    assert settings.openai_api_key == "from_ci_secret"


def test_fallback_queries_strip_journalistic_fluff():
    queries = build_fallback_queries(
        "Scientists reveal how coral reef restoration helps marine turtles",
        "Environment",
    )
    assert len(queries) >= 2
    assert "scientists" not in queries[0].lower()
    assert "coral" in queries[0].lower()


def test_used_photo_registry_deduplicates_and_persists(tmp_path):
    reg_path = str(tmp_path / "used_photo_ids.json")
    reg = UsedPhotoRegistry(reg_path)
    assert not reg.is_used("unsplash:123")
    reg.mark_used("unsplash:123")
    reg.save()

    reloaded = UsedPhotoRegistry(reg_path)
    assert reloaded.is_used("unsplash:123")
    assert not reloaded.is_used("unsplash:999")


def test_search_pexels_formats_portrait_and_attribution():
    session = MagicMock()
    session.get.return_value = _mock_response({
        "photos": [
            {
                "id": 4242,
                "photographer": "Clara Moreau",
                "url": "https://www.pexels.com/photo/4242",
                "alt": "Community volunteers planting oak saplings in sunlight",
                "src": {
                    "large2x": "https://images.pexels.com/photos/4242/pexels-photo-4242.jpeg"
                },
            }
        ]
    })

    results = search_pexels("community volunteers planting trees", api_key="test-key", session=session)
    assert len(results) == 1
    assert results[0].source == "pexels"
    assert results[0].photo_id == "pexels:4242"
    assert "Clara Moreau" in results[0].credit_name
    assert session.get.call_args.kwargs["params"]["orientation"] == "portrait"


def test_search_unsplash_includes_utm_attribution():
    session = MagicMock()
    session.get.return_value = _mock_response({
        "results": [
            {
                "id": "abc123",
                "alt_description": "Astronomer looking at starry night sky",
                "urls": {"regular": "https://images.unsplash.com/photo-abc123"},
                "user": {
                    "name": "Alex Rivera",
                    "links": {"html": "https://unsplash.com/@alexrivera"},
                },
            }
        ]
    })

    results = search_unsplash("starry night sky", access_key="test-key", session=session)
    assert len(results) == 1
    assert results[0].source == "unsplash"
    assert "utm_source=feelgoodnews" in results[0].credit_url


def test_space_story_prioritizes_nasa_and_never_repeats(tmp_path):
    session = MagicMock()
    session.get.return_value = _mock_response({
        "collection": {
            "items": [
                {
                    "data": [
                        {
                            "nasa_id": "JWST-001",
                            "title": "Carina Nebula Star Nursery",
                            "description": "Deep space star forming clouds captured by Webb",
                            "center": "GSFC",
                        }
                    ],
                    "links": [
                        {"href": "https://images-assets.nasa.gov/image/JWST-001/thumb.jpg", "render": "image"}
                    ],
                },
                {
                    "data": [
                        {
                            "nasa_id": "JWST-002",
                            "title": "Spiral Galaxy Core",
                            "description": "Bright distant galaxy observed in infrared",
                            "center": "STScI",
                        }
                    ],
                    "links": [
                        {"href": "https://images-assets.nasa.gov/image/JWST-002/thumb.jpg", "render": "image"}
                    ],
                },
            ]
        }
    })

    fetcher = SustainablePhotoFetcher(
        registry_path=str(tmp_path / "used.json"),
        session=session,
    )

    first = fetcher.find_photo_for_story(
        title="Webb spots star nursery in Carina Nebula",
        category="Space",
        source_name="NASA",
        photo_queries=["Carina Nebula star nursery"],
        visual_subject="Carina Nebula star forming clouds",
    )
    assert first.source == "nasa"
    assert first.photo_id == "nasa:JWST-001"

    second = fetcher.find_photo_for_story(
        title="Another galaxy discovery",
        category="Space",
        source_name="NASA",
        photo_queries=["Carina Nebula star nursery"],
        visual_subject="spiral galaxy",
    )
    assert second.photo_id == "nasa:JWST-002"


def test_photo_fallback_modes(tmp_path):
    session = MagicMock()
    session.get.return_value = _mock_response({"query": {"pages": {}}})

    fetcher = SustainablePhotoFetcher(
        registry_path=str(tmp_path / "used.json"),
        session=session,
    )

    editorial = fetcher.find_photo_for_story(
        title="Quiet library opens evening hours",
        category="Culture & Arts",
        photo_queries=["quiet evening library"],
        image_mode="photo",
    )
    assert editorial.mode == "editorial"
    assert editorial.url is None

    hybrid = fetcher.find_photo_for_story(
        title="Quiet library opens evening hours",
        category="Culture & Arts",
        photo_queries=["quiet evening library"],
        image_mode="hybrid",
        legacy_ai_fn=lambda: "public/images/legacy_ai.png",
    )
    assert hybrid.mode == "ai"
    assert hybrid.url == "public/images/legacy_ai.png"


def test_dual_output_is_slim_and_v1_backward_compatible(tmp_path):
    assert canonicalize_category("Everyday Heroes") == ("Everyday Heroes", "everyday_heroes")
    assert canonicalize_category("Culture & Arts") == ("Culture & Arts", "culture")
    assert canonicalize_category("Other") == ("Everyday Heroes", "everyday_heroes")

    sample_results = {
        "Health": [
            {
                "title": "Raw Title",
                "summary": "Raw summary",
                "content": "HUGE RAW SCRAPED ARTICLE CONTENT " * 200,
                "url": "https://example.com/health-1",
                "source": "ScienceDaily",
                "published": "2026-12-18",
                "sentiment_score": 0.91,
                "reasoning": "Huge medical benefit",
                "category": "Health",
                "personality_title": "Needle-free patch works",
                "personality_presentation": "**Context** – Test context.\n\n**Impact** – Big impact.",
                "personality_title_fr": "Patch sans aiguille",
                "personality_presentation_fr": "**Contexte** – Test.",
                "personality_title_es": "Parche sin aguja",
                "personality_presentation_es": "**Contexto** – Test.",
                "hook": "Painless skin patch expands access.",
                "hook_fr": "Un patch indolore facilite l'accès.",
                "hook_es": "Un parche indoloro facilita el acceso.",
                "image_url": "https://images.unsplash.com/photo-1",
                "image_prompt": "",
                "photo": {
                    "url": "https://images.unsplash.com/photo-1",
                    "source": "unsplash",
                    "mode": "photo",
                    "credit_name": "Jane Doe (Unsplash)",
                },
            }
        ],
        "Everyday Heroes": [
            {
                "title": "Neighbors build free library",
                "summary": "Summary",
                "content": "RAW CONTENT " * 100,
                "url": "https://example.com/hero-1",
                "source": "Positive News",
                "published": "2026-12-18",
                "sentiment_score": 0.95,
                "reasoning": "Grassroots solidarity",
                "category": "Everyday Heroes",
                "personality_title": "Neighbors build free library",
                "personality_presentation": "**Context** – Local carpenters teamed up.",
                "personality_title_fr": "Des voisins créent une bibliothèque",
                "personality_presentation_fr": "**Contexte** – Entraide locale.",
                "personality_title_es": "Vecinos crean biblioteca",
                "personality_presentation_es": "**Contexto** – Ayuda local.",
                "hook": "120 oak desks turned into free book boxes.",
                "hook_fr": "120 pupitres transformés en boîtes à livres.",
                "hook_es": "120 pupitres convertidos en bibliotecas.",
                "image_url": "",
                "image_prompt": "",
                "photo": {"url": None, "source": "editorial", "mode": "editorial"},
            }
        ],
    }

    summaries = {
        "health": {"en": "Health summary", "fr": "Résumé santé", "es": "Resumen salud"},
        "everyday_heroes": {"en": "Heroes summary", "fr": "Résumé héros", "es": "Resumen héroes"},
    }

    written = write_dual_outputs(
        output_dir=str(tmp_path),
        date_str="2026-12-18",
        personality=None,
        results_by_category=sample_results,
        category_summaries=summaries,
    )

    assert os.path.exists(written["v1_health"])
    assert os.path.exists(written["v1_other"])
    assert os.path.exists(written["v2_dated"])
    assert os.path.exists(written["v2_latest"])
    assert os.path.exists(written["index"])
    assert os.path.exists(written["robots"])
    assert os.path.exists(written["sitemap"])

    index_html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "com.simongazagnes.feelgoodnews" in index_html
    assert "Needle-free patch works" in index_html
    assert "Neighbors build free library" in index_html

    with open(written["v2_dated"], "r", encoding="utf-8") as f:
        v2_data = json.load(f)

    assert v2_data["version"] == 2
    assert len(v2_data["stories"]) == 2
    for story in v2_data["stories"]:
        assert "content" not in story
        assert "photo" in story
        assert "hook" in story


def test_preview_helpers_and_html_generation(tmp_path):
    (tmp_path / "2026-06-01_health.json").write_text("{}", encoding="utf-8")
    (tmp_path / "2026-06-03_space.json").write_text("{}", encoding="utf-8")
    assert find_latest_date(str(tmp_path)) == "2026-06-03"

    out_html = tmp_path / "staging" / "preview.html"
    render_preview_html(
        "2026-06-03",
        [
            {
                "category": "Space",
                "title": "Webb reveals star nursery",
                "queries": ["star nursery nebula"],
                "old_image_url": "",
                "new_photo": {
                    "url": "https://images.unsplash.com/photo-space",
                    "source": "unsplash",
                    "credit_name": "Alex (Unsplash)",
                },
            }
        ],
        str(out_html),
    )
    html_text = out_html.read_text(encoding="utf-8")
    assert "Webb reveals star nursery" in html_text
    assert "Alex (Unsplash)" in html_text


def test_story_quiz_validator_blocks_hallucinations():
    articles = [
        {
            "url": "https://example.com/climate-fund",
            "source": "UN News",
            "title": "UN fund sends $84 million to 5 countries",
            "personality_presentation": "**What happened** – Five countries received $84 million for climate resilience.",
        }
    ]

    # Hallucinated number (999 not in article) -> MUST be rejected
    hallucinated_num = {
        "source_story_url": "https://example.com/climate-fund",
        "evidence_quote": "999 countries received aid",
        "question": {"en": "How many?", "fr": "Combien ?", "es": "¿Cuántos?"},
        "options": {"en": ["1", "5", "999"], "fr": ["1", "5", "999"], "es": ["1", "5", "999"]},
        "correctIndex": 2,
        "explanation": {"en": "999", "fr": "999", "es": "999"},
    }
    assert validate_story_quiz(hallucinated_num, articles) is None

    # Hallucinated URL -> MUST be rejected
    hallucinated_url = {**hallucinated_num, "source_story_url": "https://fake.example/x", "evidence_quote": "5 countries"}
    assert validate_story_quiz(hallucinated_url, articles) is None

    # Grounded article fact -> MUST pass
    valid = {
        "source_story_url": "https://example.com/climate-fund",
        "evidence_quote": "Five countries received $84 million",
        "question": {
            "en": "How much did the UN climate resilience fund just send to five countries?",
            "fr": "Quel montant le fonds climat de l'ONU vient-il d'envoyer à cinq pays ?",
            "es": "¿Cuánto envió el fondo climático de la ONU a cinco países?",
        },
        "options": {
            "en": ["$12 million", "$84 million", "$500 million"],
            "fr": ["12 M$", "84 M$", "500 M$"],
            "es": ["12 M$", "84 M$", "500 M$"],
        },
        "correctIndex": 1,
        "explanation": {
            "en": "Five countries received the first $84 million tranche for local climate resilience.",
            "fr": "Cinq pays ont reçu la première tranche de 84 millions de dollars.",
            "es": "Cinco países recibieron los primeros 84 millones de dólares.",
        },
    }
    verified = validate_story_quiz(valid, articles)
    assert verified is not None
    assert verified["kind"] == "today_news"
    assert verified["source"] == "UN News"


def test_factfulness_quiz_never_repeats_until_bank_exhausted(tmp_path):
    reg = UsedQuizRegistry(str(tmp_path / "used_quiz_ids.json"))
    seen = set()
    for day in range(1, 25):
        q = pick_next_factfulness_quiz(reg, date_str=f"2026-12-{day:02d}")
        assert q is not None
        assert q["id"] not in seen
        seen.add(q["id"])
    assert len(seen) == 24
    reg.save()

    # 25th call cleanly starts a fresh cycle
    next_q = pick_next_factfulness_quiz(reg, date_str="2027-01-01")
    assert next_q is not None


def test_sanitize_flux_prompt_removes_negated_nouns():
    raw = (
        "Detailed editorial painting of a luminous cosmic web weaving through a spiral galaxy, "
        "no text or artist signature, without human hands, warm atmospheric glow."
    )
    cleaned = _sanitize_flux_prompt(raw)
    assert "cosmic web" in cleaned
    assert "warm atmospheric glow" in cleaned
    assert "text" not in cleaned.lower()
    assert "signature" not in cleaned.lower()
    assert "hands" not in cleaned.lower()


def test_generate_image_cf_sends_valid_payloads_per_model(tmp_path, monkeypatch):
    import base64
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (16, 16), (120, 180, 140)).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    calls = []

    def fake_post(url, headers=None, json=None, files=None, timeout=None):
        calls.append({"url": url, "json": json, "files": files})
        resp = MagicMock()
        resp.ok = True
        resp.status_code = 200
        resp.headers = {"content-type": "application/json"}
        resp.json.return_value = {"success": True, "result": {"image": encoded}}
        return resp

    monkeypatch.setattr("src.llm_analyzer.requests.post", fake_post)
    analyzer = LLMAnalyzer(cf_api_token="tok", cf_account_id="acc123", max_phoenix_per_run=1)

    # 1. First default call uses Leonardo Phoenix 1.0 (with native negative_prompt)
    out1 = analyzer.generate_image_cf("Warm drawing of coral reef", "Coral Recovery 1", output_dir=str(tmp_path))
    assert out1 is not None and os.path.exists(out1)
    assert calls[0]["url"].endswith("@cf/leonardo/phoenix-1.0")
    assert calls[0]["json"]["prompt"] == "Warm drawing of coral reef"
    assert "text" in calls[0]["json"]["negative_prompt"]
    assert "extra wings" in calls[0]["json"]["negative_prompt"]

    # 2. Once Phoenix cap is reached (1/1), next call automatically switches to FLUX.2 klein 4B (multipart)
    out2 = analyzer.generate_image_cf("Warm drawing of coral reef", "Coral Recovery 2", output_dir=str(tmp_path))
    assert out2 is not None and os.path.exists(out2)
    assert calls[1]["url"].endswith("@cf/black-forest-labs/flux-2-klein-4b")
    assert calls[1]["json"] is None
    assert calls[1]["files"]["prompt"] == (None, "Warm drawing of coral reef")
    assert calls[1]["files"]["width"] == (None, "512")

    # 3. Legacy flux-1-schnell sends JSON without num_steps
    out3 = analyzer.generate_image_cf(
        "Warm drawing of coral reef",
        "Coral Recovery Schnell",
        output_dir=str(tmp_path),
        model="@cf/black-forest-labs/flux-1-schnell",
    )
    assert out3 is not None and os.path.exists(out3)
    assert calls[2]["json"] == {"prompt": "Warm drawing of coral reef"}

