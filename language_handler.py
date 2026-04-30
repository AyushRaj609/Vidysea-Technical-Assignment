"""
Language Handler + Translation Pipeline
Manages language detection, selective translation, and bilingual page processing.

Supports:
  - Japanese (Waseda) — structured field translation only
  - Indonesian (UGM) — full structured-field translation
  - Icelandic (Akureyri) — programme name translation only
  - German (TUM) — detail-page gap filling
  - Nepali (Tribhuvan) — minimal translation, high null tolerance
"""

from __future__ import annotations
import itertools
import re
import logging
import os
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)
cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "university_scraper")


# ─────────────────────────────────────────────
#  Language Detector
# ─────────────────────────────────────────────

class LanguageDetector:
    """
    Lightweight language detection.
    Falls back to script-range heuristics before calling langdetect.
    """

    # Script ranges for fast pre-detection
    CJK_RANGE = re.compile(r'[\u3000-\u9fff\uac00-\ud7af]')
    HIRAGANA = re.compile(r'[\u3040-\u309f]')
    KATAKANA = re.compile(r'[\u30a0-\u30ff]')
    KANJI = re.compile(r'[\u4e00-\u9faf]')
    ARABIC = re.compile(r'[\u0600-\u06ff]')
    DEVANAGARI = re.compile(r'[\u0900-\u097f]')
    LATIN = re.compile(r'[a-zA-Z]')

    def detect(self, text: str) -> str:
        """Returns ISO 639-1 code. Falls back to 'en' if uncertain."""
        if not text or len(text) < 20:
            return "en"

        sample = text[:500]

        # Fast script-based detection
        if self.HIRAGANA.search(sample) or self.KATAKANA.search(sample):
            return "ja"

        if self.KANJI.search(sample):
            # Could be Japanese or Chinese — check for hiragana/katakana
            return "ja" if (self.HIRAGANA.search(text) or self.KATAKANA.search(text)) else "zh"

        if self.DEVANAGARI.search(sample):
            return "ne"  # Nepali (or Hindi — context-dependent)

        # Check for Indonesian signals (common Indonesian function words)
        id_signals = ["dan", "atau", "yang", "dengan", "untuk", "dari", "pada", "ini", "itu"]
        words = text.lower().split()[:50]
        id_count = sum(1 for w in words if w in id_signals)
        if id_count >= 3:
            return "id"

        # Icelandic signals
        is_chars = re.compile(r'[ÁáÉéÍíÓóÚúÝýÞþÆæÖöÐð]')
        if is_chars.search(sample) and self.LATIN.search(sample):
            return "is"

        return "en"  # Default

    def detect_page_languages(self, html: str) -> list[str]:
        """
        Detect all languages present in an HTML page.
        Checks: lang attribute, content sections, text samples.
        """
        langs = set()

        # Check HTML lang attribute
        lang_attr = re.search(r'<html[^>]+lang=["\']([^"\']+)["\']', html, re.IGNORECASE)
        if lang_attr:
            langs.add(lang_attr.group(1).split("-")[0].lower())

        # Check content divs with lang
        div_langs = re.findall(r'lang=["\']([^"\']+)["\']', html, re.IGNORECASE)
        for lang in div_langs:
            langs.add(lang.split("-")[0].lower())

        # Detect from text content
        text = re.sub(r"<[^>]+>", " ", html)
        detected = self.detect(text)
        langs.add(detected)

        return list(langs)


# ─────────────────────────────────────────────
#  External Translator Wrapper (uliontse/translators)
# ─────────────────────────────────────────────

class Translator:
    def __init__(self, search_engines=None):
        self.default_search_engine = "bing"
        if search_engines is None:
            search_engines = ["bing", "google"]
        import translators as ts

        self.ts = ts
        self.search_engines = search_engines
        self.models = {"low_mem": None, "high_mem": None, "ultra_mem": None}
        self.model = self.get_or_load_model(low_memory=False)
        self.search_engine_cycle = itertools.cycle(self.search_engines)

    @staticmethod
    def download_model(name: str, accuracy: bool = False) -> str:
        """
        Download the language detection model.

        Args:
            name (str): The name of the model file.
            accuracy (bool, optional): If True, download the high accuracy model. Defaults to False.

        Returns:
            str: The path to the downloaded model.
        """
        import requests
        from huggingface_hub import hf_hub_download

        if accuracy:
            target_path = hf_hub_download(
                repo_id="facebook/fasttext-language-identification",
                filename=name,
                cache_dir=cache_dir,
            )
        else:
            target_path = os.path.join(cache_dir, "models--facebook--fasttext-language-detection", name)
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            if not os.path.exists(target_path):
                url = f"https://dl.fbaipublicfiles.com/fasttext/supervised-models/{name}"
                with open(target_path, "wb") as fp:
                    response = requests.get(url, timeout=45)
                    fp.write(response.content)
        return target_path

    def get_or_load_model(self, low_memory: bool = False, accuracy: bool = False):
        """
        Load or download the language detection model.

        Args:
            low_memory (bool, optional): If True, load the low memory model. Defaults to False.
            accuracy (bool, optional): If True, load the high accuracy model. Defaults to False.

        Returns:
            fasttext.FastText._FastText | None: The loaded FastText model.
        """
        try:
            import fasttext
        except Exception as exc:
            logger.warning(f"[Translation] fasttext unavailable, language confidence disabled: {exc}")
            return None

        if low_memory:
            if self.models["low_mem"] is None:
                model_path = self.download_model("lid.176.ftz", accuracy=accuracy)
                self.models["low_mem"] = fasttext.load_model(model_path)
            return self.models["low_mem"]

        if accuracy:
            if self.models["ultra_mem"] is None:
                model_path = self.download_model("model.bin")
                self.models["ultra_mem"] = fasttext.load_model(model_path)
            return self.models["ultra_mem"]

        if self.models["high_mem"] is None:
            model_path = self.download_model("lid.176.bin")
            self.models["high_mem"] = fasttext.load_model(model_path)
        return self.models["high_mem"]

    def detect_language(self, text: str) -> Tuple[str, float]:
        if not self.model:
            return "auto", 0.0
        labels, scores = self.model.predict(text.replace("\n", " "))
        label = labels[0].split("__")[2][:2]
        score = min(float(scores[0]), 1.0) * 100
        return label, score

    def generate_translation(self, text: str, src_lang: str, tgt_lang: str) -> str:
        """
        Generate translation from source language to target language.

        Args:
            text (str): The text to be translated.
            src_lang (str): The source language code.
            tgt_lang (str): The target language code.

        Returns:
            str: The translated text.
        """
        search_engine = next(self.search_engine_cycle)
        try:
            return self.ts.translate_text(
                text,
                translator=search_engine,
                from_language=src_lang,
                to_language=tgt_lang,
            )
        except Exception as exc:
            logger.warning(f"[Translation] Error with {search_engine}: {exc}")
            return self.ts.translate_text(
                text,
                translator=self.default_search_engine,
                from_language=src_lang,
                to_language=tgt_lang,
            )


# ─────────────────────────────────────────────
#  Translation Manager
# ─────────────────────────────────────────────

@dataclass
class TranslationRequest:
    source_lang: str
    target_lang: str = "en"
    fields: dict[str, str] = None   # {field_name: text_to_translate}
    context: str = ""               # University name for context


class TranslationManager:
    """
    Manages selective translation of structured fields.

    Philosophy:
      - ONLY translate specific schema-mapped fields
      - DO NOT translate entire prose blocks
      - Preserve original text in source_captured_data
      - Mark translated=True and original_language in schema record

    Backends:
      - translators (uliontse/translators multi-service translation)
      - translate-python (default lightweight online translation)
      - Groq API (context-aware structured field translation)
      - Google Cloud Translation (fallback)
    """

    # Fields that should be translated (others kept as-is or null)
    TRANSLATABLE_FIELDS = {
        "program.name",
        "program.description",
        "program.requirements",
        "admissions.eligibility",
        "basic_info.description",
        "academics.all_programmes_list.bachelors",
        "academics.all_programmes_list.masters",
    }

    def __init__(self, backend: str = "translate", model: str = "llama-3.3-70b-versatile", api_key: str = ""):
        self.backend = backend
        self.model = model
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self._cache: dict[str, str] = {}  # Simple in-memory cache
        self._translators_client: Optional[Translator] = None

    @classmethod
    def from_config(cls, config: dict, task_type: str = "hard_translation") -> "TranslationManager":
        translation_cfg = config.get("translation", {})
        effective = config.get("llm_routing_effective", {}).get("translation", {})
        if task_type == "cheap_translation":
            model = effective.get("cheap_model", translation_cfg.get("model", "llama-3.1-8b-instant"))
        else:
            model = effective.get("hard_language_model", translation_cfg.get("model", "llama-3.3-70b-versatile"))
        return cls(
            backend=translation_cfg.get("backend", "translate"),
            model=model,
            api_key=translation_cfg.get("api_key", ""),
        )

    async def translate_fields(self, request: TranslationRequest) -> dict[str, str]:
        """
        Translate a dict of {field_name: text} from source_lang to English.
        Returns {field_name: translated_text}.
        """
        if not request.fields:
            return {}

        # Filter to translatable fields only
        to_translate = {
            k: v for k, v in request.fields.items()
            if k in self.TRANSLATABLE_FIELDS and v and request.source_lang != "en"
        }

        if not to_translate:
            return {}

        cache_key = f"{request.source_lang}:{hash(str(sorted(to_translate.items())))}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self.backend == "translators":
            result = await self._translate_with_translators(to_translate, request)
        elif self.backend == "translate":
            result = await self._translate_with_translate_python(to_translate, request)
        elif self.backend == "groq":
            result = await self._translate_with_groq(to_translate, request)
        elif self.backend == "google":
            result = await self._translate_with_google(to_translate, request)
        else:
            result = {k: v for k, v in to_translate.items()}  # Pass-through

        self._cache[cache_key] = result
        return result

    async def _translate_with_groq(self, fields: dict[str, str], request: TranslationRequest) -> dict[str, str]:
        """
        Use Groq API for context-aware structured field translation.
        """
        import json

        fields_json = json.dumps(fields, ensure_ascii=False)
        prompt = f"""You are translating structured university data fields from {request.source_lang} to English.
University: {request.context}

Translate ONLY the field values below. Return a JSON object with the same keys.
Rules:
- Keep degree abbreviations (B.Tech, M.Sc, Ph.D) as-is
- Translate department/programme names faithfully
- For Japanese: use standard academic English terms
- For Indonesian: preserve formal academic register
- Return ONLY valid JSON, no explanation

Fields to translate:
{fields_json}"""

        # In production:
        # from groq import AsyncGroq
        # client = AsyncGroq(api_key=self.api_key)
        # response = await client.chat.completions.create(
        #     model=self.model,
        #     temperature=0.1,
        #     response_format={"type": "json_object"},
        #     messages=[{"role": "user", "content": prompt}],
        # )
        # text = response.choices[0].message.content.strip()
        # return json.loads(text)

        logger.info(f"[Translation] Would translate {len(fields)} fields from {request.source_lang}")
        return {k: f"[TRANSLATED: {v[:30]}]" for k, v in fields.items()}

    async def _translate_with_google(self, fields: dict[str, str], request: TranslationRequest) -> dict[str, str]:
        """Google Cloud Translation fallback."""
        # from google.cloud import translate_v2 as translate
        # client = translate.Client()
        # results = {}
        # for key, text in fields.items():
        #     result = client.translate(text, target_language="en", source_language=request.source_lang)
        #     results[key] = result["translatedText"]
        # return results
        return {k: f"[GOOGLE_TRANSLATED: {v[:30]}]" for k, v in fields.items()}

    async def _translate_with_translate_python(self, fields: dict[str, str], request: TranslationRequest) -> dict[str, str]:
        """
        Use translate-python package (sync API) with async wrapper.
        """
        return await self._run_translate_python(fields, request)

    async def _translate_with_translators(self, fields: dict[str, str], request: TranslationRequest) -> dict[str, str]:
        import asyncio

        def _translate_sync() -> dict[str, str]:
            if self._translators_client is None:
                self._translators_client = Translator(search_engines=["bing", "google"])
            translated: dict[str, str] = {}
            source_lang = request.source_lang if request.source_lang and request.source_lang != "auto" else "auto"
            target_lang = request.target_lang or "en"
            for key, text in fields.items():
                if not text:
                    continue
                try:
                    translated[key] = self._translators_client.generate_translation(text, source_lang, target_lang)
                except Exception as exc:
                    logger.warning(f"[Translation] translators failed for {key}: {exc}")
                    translated[key] = text
            return translated

        return await asyncio.to_thread(_translate_sync)

    async def _run_translate_python(self, fields: dict[str, str], request: TranslationRequest) -> dict[str, str]:
        import asyncio

        def _translate_sync() -> dict[str, str]:
            from translate import Translator

            translator = Translator(
                from_lang=(request.source_lang or "autodetect"),
                to_lang=(request.target_lang or "en"),
            )
            translated: dict[str, str] = {}
            for key, text in fields.items():
                if not text:
                    continue
                try:
                    translated[key] = translator.translate(text)
                except Exception as exc:
                    logger.warning(f"[Translation] translate-python failed for {key}: {exc}")
                    translated[key] = text
            return translated

        return await asyncio.to_thread(_translate_sync)


# ─────────────────────────────────────────────
#  Bilingual Page Handler (UGM-specific)
# ─────────────────────────────────────────────

class BilingualPageHandler:
    """
    Handles pages with mixed Indonesian/English content (UGM).

    Strategy:
    1. Parse English sections for direct schema mapping (no translation cost)
    2. Parse Indonesian sections for fields missing from English
    3. Translate only the gap fields from Indonesian
    4. Merge with priority: EN source > translated ID source
    """

    def __init__(self, translator: TranslationManager):
        self.translator = translator
        self.detector = LanguageDetector()

    async def process(self, parsed: dict, profile) -> dict:
        """
        Process a bilingual page and return merged schema candidates.
        """
        section_tree = parsed.get("section_tree", [])
        en_candidates = {}
        id_candidates = {}

        for section in section_tree:
            lang = self.detector.detect(" ".join(section.get("paragraphs", [])))
            section_candidates = self._extract_from_section(section, profile.currency)

            if lang == "en":
                en_candidates.update(section_candidates)
            elif lang == "id":
                id_candidates.update(section_candidates)

        # Identify gaps in EN candidates that ID has
        gap_fields = {k: v for k, v in id_candidates.items() if k not in en_candidates}

        # Translate gap fields
        if gap_fields:
            request = TranslationRequest(
                source_lang="id",
                fields=gap_fields,
                context=profile.name,
            )
            translated = await self.translator.translate_fields(request)
            en_candidates.update(translated)

        return en_candidates

    def _extract_from_section(self, section: dict, currency: str) -> dict:
        """Basic field extraction from a section."""
        from html_parser import EntityExtractor
        entity_extractor = EntityExtractor()

        text = " ".join(section.get("paragraphs", []))
        entities = entity_extractor.extract(text, currency)
        candidates = {}

        fees = entities.get("fees", [])
        if fees:
            candidates["financials.tuition_international"] = fees[0].get("amount")

        return candidates


# ─────────────────────────────────────────────
#  Language-Aware Program Name Normalizer
# ─────────────────────────────────────────────

class ProgramNameNormalizer:
    """
    Normalize program names across languages into English schema form.
    Handles: Japanese romanization, Indonesian degree translation,
             German academic titles, Icelandic program names.
    """

    # Common non-English degree equivalents
    DEGREE_TRANSLATIONS = {
        # Indonesian
        "sarjana": "bachelor",
        "sarjana teknik": "bachelor of engineering",
        "magister": "master",
        "magister teknik": "master of engineering",
        "doktor": "doctor",
        # German
        "bachelor of science": "bachelor of science",
        "master of science": "master of science",
        "diplom-ingenieur": "diploma in engineering",
        # Japanese (romaji common forms)
        "学士": "bachelor",
        "修士": "master",
        "博士": "doctor",
        # Icelandic
        "grunnnám": "bachelor's programme",
        "meistaranám": "master's programme",
        "doktorsnám": "doctoral programme",
    }

    def normalize(self, name: str, source_lang: str = "en") -> str:
        """
        Normalize a program name to English display form.
        """
        if not name:
            return ""

        name_lower = name.lower().strip()

        # Check lookup table
        for foreign, english in self.DEGREE_TRANSLATIONS.items():
            if name_lower.startswith(foreign.lower()):
                return name[len(foreign):].strip()

        return name.strip()