"""Translation helpers preserving markdown bold markers."""

from __future__ import annotations

import re


def protect_bold_sections(text: str) -> str:
    return re.sub(r"\*\*(.*?)\*\*", r"<b> \1 </b>", text)


def restore_bold_sections(text: str) -> str:
    return re.sub(r"<b> (.*?) </b>", r"**\1**", text)


def translate_text_deepl(text: str, deepl_key: str, target_lang: str = "FR") -> str:
    if not deepl_key:
        raise ValueError("DEEPL_API_KEY not set")
    import deepl

    translator = deepl.Translator(deepl_key)
    protected = protect_bold_sections(text)
    result = translator.translate_text(protected, target_lang=target_lang)
    return restore_bold_sections(result.text)


def translate_text_google(text: str, target_lang: str, source_lang: str = "en") -> str:
    from deep_translator import GoogleTranslator

    protected = protect_bold_sections(text)
    translator = GoogleTranslator(source=source_lang, target=target_lang.lower())
    translated = translator.translate(protected)
    return restore_bold_sections(translated)
