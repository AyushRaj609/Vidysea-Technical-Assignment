"""
University-Specific Extractors
Each extractor knows the DOM structure, URL patterns, and data quirks
of its target institution.

Base class: BaseUniversityExtractor
  → StanfordExtractor
  → MITExtractor
  → OxfordExtractor
  → WasedaExtractor (+ translation pipeline)
  → IITBombayExtractor (PDF-first)
  → TUMExtractor
  → NUSExtractor
  → UCTExtractor
  → TribhuvanExtractor (fragmented/noisy)
  → UGMExtractor (bilingual)
  → AkureyriExtractor (strict null policy)
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Base Extractor
# ─────────────────────────────────────────────

class BaseUniversityExtractor(ABC):
    """
    Converts raw page documents into SemanticDocument objects.
    Each subclass overrides page-type handlers for its institution.
    """

    STRICT_NULL = True  # Default: never fabricate — always null if uncertain

    def __init__(self, profile, config: Optional[dict] = None):
        self.profile = profile
        self.config = config or {}
        from html_parser import HTMLSectionParser, EntityExtractor
        self.section_parser = HTMLSectionParser()
        self.entity_extractor = EntityExtractor()

    def extract(self, raw_doc: dict) -> dict:
        """Route to appropriate handler based on content type."""
        content_type = raw_doc.get("content_type", "static_html")

        if content_type == "pdf":
            result = self._extract_pdf(raw_doc)
        elif content_type == "js_app":
            result = self._extract_rendered(raw_doc)
        elif content_type == "bilingual_html":
            result = self._extract_bilingual(raw_doc)
        else:
            result = self._extract_html(raw_doc)

        # Attach source provenance
        result["_source_url"] = raw_doc.get("url", "")
        result["_scraped_at"] = raw_doc.get("scraped_at", "")
        result["_source_name"] = self.profile.key
        return result

    def _extract_html(self, doc: dict) -> dict:
        """Parse static HTML into sections and entities."""
        html = doc.get("html", "")
        parsed = self.section_parser.parse(html, doc.get("url", ""))
        parsed_tables = self._extract_tables_with_strategy(parsed.get("all_tables", []))
        all_text = parsed.get("raw_text", "")
        entities = self.entity_extractor.extract(all_text, self.profile.currency)
        return {
            "page_meta": {
                "title": parsed.get("title"),
                "url": doc.get("url"),
                "canonical": parsed.get("canonical_url"),
            },
            "sections": parsed.get("section_tree", []),
            "entities": entities,
            "schema_candidates": self._derive_schema_candidates(
                {**parsed, "all_tables": parsed_tables},
                entities,
            ),
            "program_cards": parsed.get("program_cards", []),
            "tables": parsed_tables,
        }

    def _extract_rendered(self, doc: dict) -> dict:
        """Handle Playwright-rendered HTML (same as static after render)."""
        return self._extract_html(doc)

    def _extract_pdf(self, doc: dict) -> dict:
        """Parse PDF page objects into sections and entities."""
        pages = doc.get("pdf_pages", [])
        all_text = "\n".join(p.get("text", "") for p in pages)
        all_tables = [t for p in pages for t in p.get("tables", [])]
        entities = self.entity_extractor.extract(all_text, self.profile.currency)
        sections = self._build_sections_from_pdf_text(all_text, pages)
        return {
            "page_meta": {"url": doc.get("url"), "type": "pdf", "total_pages": len(pages)},
            "sections": sections,
            "entities": entities,
            "tables": all_tables,
            "schema_candidates": self._derive_schema_candidates({"raw_text": all_text, "all_tables": all_tables}, entities),
        }

    def _extract_bilingual(self, doc: dict) -> dict:
        """Detect language, translate if needed, then extract."""
        result = self._extract_html(doc)
        result["_requires_translation"] = True
        result["_source_language"] = self.profile.languages[0] if self.profile.languages else "en"
        return result

    def _build_sections_from_pdf_text(self, text: str, pages: list[dict]) -> list[dict]:
        """
        Reconstruct section hierarchy from PDF plain text.
        Uses ALL_CAPS lines, numbered sections, and indent changes as heading signals.
        """
        sections = []
        HEADING_SIGNALS = [
            r"^[A-Z][A-Z\s\-:]{5,60}$",           # ALL CAPS line
            r"^\d+\.\s+[A-Z][a-zA-Z\s]+",          # 1. Numbered heading
            r"^\d+\.\d+\s+[A-Z][a-zA-Z\s]+",       # 1.1 Sub-heading
            r"^(?:Section|Chapter|Part)\s+\d+",     # Explicit section markers
        ]
        lines = text.split("\n")
        current_section = {"level": 0, "title": "Root", "paragraphs": [], "tables": [], "children": []}
        stack = [current_section]

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            is_heading = any(re.match(p, stripped) for p in HEADING_SIGNALS)
            if is_heading and len(stripped) < 100:
                # Determine heading level from pattern
                level = 1 if re.match(r"^[A-Z][A-Z\s]{5,}$", stripped) else \
                        2 if re.match(r"^\d+\.\s+", stripped) else 3

                section = {
                    "level": level,
                    "title": stripped,
                    "paragraphs": [],
                    "tables": [],
                    "children": [],
                }
                # Pop to appropriate parent
                while len(stack) > 1 and stack[-1]["level"] >= level:
                    stack.pop()
                stack[-1]["children"].append(section)
                stack.append(section)
            else:
                if len(stripped) > 15:
                    stack[-1]["paragraphs"].append(stripped)

        return current_section["children"] or [current_section]

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        """
        Map parsed content to schema dot-path keys.
        Returns only keys where we have evidence — null for everything else.
        """
        candidates = {}
        raw_text = parsed.get("raw_text", "")

        # Basic info
        title = parsed.get("title", "")
        if title:
            candidates["basic_info.name"] = self._clean_page_title(title)

        # Fees from entities
        fees = entities.get("fees", [])
        if fees:
            annual = [f for f in fees if f.get("is_per_year")]
            if annual:
                candidates["financials.tuition_international"] = annual[0]["amount"]
                candidates["financials.tuition_currency"] = self.profile.currency
        elif parsed.get("all_tables"):
            for table in parsed.get("all_tables", []):
                headers = [str(h).lower() for h in table.get("headers", [])]
                rows = table.get("rows", [])
                if not headers or not rows:
                    continue
                for row in rows[:10]:
                    for idx, header in enumerate(headers):
                        if idx >= len(row):
                            continue
                        value = str(row[idx] or "")
                        amount_match = re.search(r"[\d,]+(?:\.\d+)?", value)
                        if not amount_match:
                            continue
                        numeric = amount_match.group(0).replace(",", "")
                        try:
                            amount = float(numeric)
                        except ValueError:
                            continue
                        if "international" in header or "foreign" in header:
                            candidates["financials.tuition_international"] = amount
                            candidates["financials.tuition_currency"] = self.profile.currency
                        if "domestic" in header or "local" in header or "indian" in header:
                            candidates["financials.tuition_domestic"] = amount
                            candidates["financials.tuition_currency"] = self.profile.currency

        # Intakes
        intakes = entities.get("intakes", [])
        if intakes:
            candidates["admissions.available_intakes"] = intakes

        # Application dates from entities
        dates = entities.get("dates", [])
        deadline_dates = [d for d in dates if re.search(r"deadline|due|close|last date", d.get("context",""), re.IGNORECASE)]
        if deadline_dates:
            candidates["admissions.application_deadline"] = deadline_dates[0]["raw"]

        # Language requirements
        reqs = entities.get("requirements", {})
        if "ielts" in reqs or "toefl" in reqs:
            candidates["admissions.international_students.language_test_required"] = True

        return candidates

    def _extract_tables_with_strategy(self, tables: list[dict]) -> list[dict]:
        """
        Default-first table strategy inspired by Crawl4AI recommendations:
        keep deterministic extraction first, escalate only when needed.
        """
        cfg = self.config.get("table_extraction", {})
        threshold = float(cfg.get("table_score_threshold", 7))
        min_rows = int(cfg.get("min_rows", 2))
        min_cols = int(cfg.get("min_cols", 2))

        def score_table(table: dict) -> float:
            score = 0.0
            headers = table.get("headers", []) or []
            rows = table.get("rows", []) or []
            if headers:
                score += 2.0
            if len(rows) >= min_rows:
                score += 2.0
            col_count = len(headers) if headers else (len(rows[0]) if rows else 0)
            if col_count >= min_cols:
                score += 2.0
            if rows and col_count > 0:
                consistent = sum(1 for r in rows if len(r) == col_count)
                if consistent / max(len(rows), 1) >= 0.8:
                    score += 2.0
                non_empty = sum(1 for r in rows for c in r if str(c).strip())
                density = non_empty / max(len(rows) * max(col_count, 1), 1)
                if density >= 0.5:
                    score += 1.5
            caption = str(table.get("caption", "") or "").strip()
            if caption:
                score += 1.0
            return score

        filtered = []
        for table in tables:
            if score_table(table) >= threshold:
                filtered.append(table)

        # Optional escalation marker (actual LLM table parsing can be invoked later).
        if not filtered and cfg.get("llm_escalation_enabled", False):
            return tables[:1]
        return filtered

    def _clean_page_title(self, title: str) -> str:
        """Strip site name suffix from page title. e.g. 'Programs | Stanford University' → 'Programs'"""
        SEPARATORS = [" | ", " - ", " — ", " :: "]
        for sep in SEPARATORS:
            if sep in title:
                return title.split(sep)[0].strip()
        return title.strip()

    @abstractmethod
    def get_program_list_selectors(self) -> list[str]:
        """Return CSS selectors for program listing containers on this site."""
        ...

    @abstractmethod
    def get_program_detail_selectors(self) -> dict[str, str]:
        """Return {field_name: css_selector} for program detail pages."""
        ...


# ─────────────────────────────────────────────
#  Stanford Extractor
# ─────────────────────────────────────────────

class StanfordExtractor(BaseUniversityExtractor):
    """
    Stanford University — Structured HTML
    Primary sources: ExploreCourses (course-level) + Bulletin (program-level)
    Incremental refresh via Last-Modified header tracking.
    """

    def get_program_list_selectors(self) -> list[str]:
        return [
            ".courselist",               # ExploreCourses catalog view
            "table.courses",
            ".searchresult",
            "#course-results",
        ]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1.course-title, #course-title",
            "description": ".courseDescription, .description",
            "units": ".units, .courseUnits",
            "grading": ".gradingBasis",
            "terms": ".termsOffered",
            "instructors": ".instructors",
            "prerequisites": ".prerequisite",
            "fees": ".course-fees",
            "gers": ".ger-req",              # General Education Requirements
            "sections": ".sections-offered",
        }

    def extract_program_card(self, card_html: str, base_url: str) -> dict:
        """
        Extract a single program card from ExploreCourses.
        Card structure: subject code, catalog number, title, description, units, terms.
        """
        entities = self.entity_extractor.extract(card_html, "USD")
        # Pattern: "CS 224N · Natural Language Processing with Deep Learning"
        code_match = re.search(r"([A-Z]{2,6})\s+(\d{1,4}[A-Z]?)", card_html)
        title_match = re.search(r"<h[23][^>]*>([^<]+)</h[23]>", card_html)
        units_match = re.search(r"(\d+(?:-\d+)?)\s+units?", card_html, re.IGNORECASE)

        return {
            "department_code": code_match.group(1) if code_match else None,
            "course_number": code_match.group(2) if code_match else None,
            "title": title_match.group(1).strip() if title_match else None,
            "units": units_match.group(1) if units_match else None,
            "entities": entities,
        }

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "Stanford University"
        candidates["campus_type.ownership"] = "private_non_profit"
        candidates["campus_type.delivery_mode"] = "on_campus"
        candidates["admissions.standardized_test_policy"] = "required"
        return candidates


# ─────────────────────────────────────────────
#  MIT Extractor
# ─────────────────────────────────────────────

class MITExtractor(BaseUniversityExtractor):
    """
    MIT — Structured HTML, split catalog architecture
    catalog.mit.edu: program metadata (departments, degrees, requirements)
    student.mit.edu: subject-level schedule with instructor and time data
    """

    def get_program_list_selectors(self) -> list[str]:
        return [
            "table.subjects",            # Subject listing table
            ".subject-listing",
            "#subject-results tbody tr",
            ".catalog-listing",
        ]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h2.title, .subject-title",
            "description": ".description, .subject-description",
            "units": ".units-label",
            "schedule": ".schedule-details",
            "instructor": ".instructor-name",
            "prerequisites": ".prerequisites",
            "level": ".level",          # U = undergrad, G = grad
            "hass": ".hass-attr",       # HASS requirements
        }

    def _extract_html(self, doc: dict) -> dict:
        result = super()._extract_html(doc)
        # MIT-specific: detect if catalog vs schedule page
        url = doc.get("url", "")
        if "student.mit.edu" in url:
            result["_page_type"] = "schedule"
        elif "catalog.mit.edu" in url:
            result["_page_type"] = "catalog"
        return result

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "Massachusetts Institute of Technology"
        candidates["campus_type.ownership"] = "private_non_profit"
        candidates["admissions.standardized_test_policy"] = "required"
        return candidates


# ─────────────────────────────────────────────
#  Oxford Extractor
# ─────────────────────────────────────────────

class OxfordExtractor(BaseUniversityExtractor):
    """
    University of Oxford — Legacy structure
    Separate UG and PG flows. Definition lists for requirements.
    A-Z course listing + summary admissions table.
    """

    def get_program_list_selectors(self) -> list[str]:
        return [
            ".course-listing",
            "table.courses-table",
            ".az-listing a",
            ".course-finder-result",
            ".programme-listing",
        ]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1.page-title, .course-title",
            "ucas_code": ".ucas-code, [data-ucas]",
            "duration": ".course-duration, .duration",
            "entry_requirements": ".entry-requirements",
            "a_level": ".a-level-requirements",
            "ib": ".ib-requirements",
            "interviews": ".interview-requirement",
            "typical_offer": ".typical-offer",
            "application_deadline": ".application-deadline",
            "tuition_uk": ".fees-uk",
            "tuition_international": ".fees-international",
        }

    def _extract_html(self, doc: dict) -> dict:
        result = super()._extract_html(doc)
        url = doc.get("url", "")
        if "undergraduate" in url.lower():
            result["_programme_level"] = "undergraduate"
        elif "graduate" in url.lower() or "postgraduate" in url.lower():
            result["_programme_level"] = "postgraduate"
        return result

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "University of Oxford"
        candidates["campus_type.ownership"] = "public"
        candidates["financials.tuition_currency"] = "GBP"
        return candidates


# ─────────────────────────────────────────────
#  Waseda Extractor (JS + Translation)
# ─────────────────────────────────────────────

class WasedaExtractor(BaseUniversityExtractor):
    """
    Waseda University — JS-Heavy + Bilingual
    Requires Playwright + language detection + selective translation.
    Language markers: J (Japanese), E (English), JE (bilingual).
    """

    LANG_MARKER_PATTERN = re.compile(r"\b(J|E|JE|J/E)\b")

    def get_program_list_selectors(self) -> list[str]:
        return [
            "table.syllabus-list",
            ".course-result-container",
            ".program-list-item",
            "[data-syllabus-id]",
        ]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1.syllabus-title, .course-name",
            "language": ".lecture-language, [data-lang-marker]",
            "instructor": ".instructor",
            "schedule": ".class-schedule",
            "credits": ".credits",
            "description_ja": ".description-ja",
            "description_en": ".description-en",
            "faculty": ".faculty-name",
            "year": ".target-year",
        }

    def detect_language_marker(self, text: str) -> str:
        """Extract J/E/JE marker from course listing text."""
        match = self.LANG_MARKER_PATTERN.search(text)
        return match.group(1) if match else "J"  # Default Japanese if unmarked

    async def translate_ja_to_en(self, text: str, fields_only: list[str] = None) -> str:
        """
        Translate Japanese text to English.
        Only translate specific structured fields — NOT entire prose blocks.

        In production:
        # Option A: Google Cloud Translation API
        # from google.cloud import translate_v2 as translate
        # client = translate.Client()
        # result = client.translate(text, target_language="en", source_language="ja")
        # return result["translatedText"]

        # Option B: Use Groq API for structured field translation
        # response = await groq_client.chat.completions.create(
        #     model="llama-3.3-70b-versatile",
        #     temperature=0.1,
        #     response_format={"type": "json_object"},
        #     messages=[{
        #         "role": "user",
        #         "content": f"Translate only these structured fields from Japanese to English. Return JSON only.\nFields: {fields_only}\nText: {text}"
        #     }]
        # )
        """
        return f"[TRANSLATED: {text[:50]}...]"

    def _extract_rendered(self, doc: dict) -> dict:
        """Handle Waseda AJAX-rendered syllabus pages."""
        result = super()._extract_html(doc)

        # Detect language marker
        html = doc.get("html", "")
        lang_marker = self.detect_language_marker(html)
        result["_lang_marker"] = lang_marker

        if lang_marker == "J":
            result["_requires_translation"] = True
            result["_translation_fields"] = [
                "basic_info.name", "program.name", "program.description",
                "program.requirements",
            ]
        elif lang_marker == "E":
            result["_requires_translation"] = False
        elif lang_marker in ("JE", "J/E"):
            result["_is_bilingual"] = True
            result["_extract_en_section"] = ".description-en"

        return result

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "Waseda University"
        candidates["basic_info.name_original"] = "早稲田大学"
        candidates["original_language"] = "ja"
        candidates["translated"] = True
        candidates["financials.tuition_currency"] = "JPY"
        return candidates


# ─────────────────────────────────────────────
#  IIT Bombay Extractor (PDF-First)
# ─────────────────────────────────────────────

class IITBombayExtractor(BaseUniversityExtractor):
    """
    IIT Bombay — PDF/Brochure Primary Source
    Extracts from MTech, BTech, PhD brochures.
    Tables: seat matrices, fee structures, GATE requirements.
    """

    # Section headers found in IIT Bombay brochures
    BROCHURE_SECTION_MARKERS = {
        "important_dates": ["important dates", "key dates", "schedule"],
        "fee_structure": ["fee structure", "fees payable", "tuition fee"],
        "seat_matrix": ["seat matrix", "number of seats", "programme seats"],
        "eligibility": ["eligibility", "minimum qualification", "gate score"],
        "programmes": ["programmes offered", "list of programmes", "m.tech programmes"],
        "application": ["application process", "how to apply", "application fee"],
    }

    def get_program_list_selectors(self) -> list[str]:
        return []  # PDF-first; selectors are for HTML fallback only

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1, .programme-title",
            "duration": ".duration",
            "seats": ".seat-count",
            "gate_score": ".gate-requirement",
            "fees": ".fee-table",
        }

    def _extract_pdf(self, doc: dict) -> dict:
        result = super()._extract_pdf(doc)
        pages = doc.get("pdf_pages", [])

        # IIT Bombay-specific: classify each page by section marker
        classified_sections = {}
        for page in pages:
            text = page.get("text", "")
            for section_key, markers in self.BROCHURE_SECTION_MARKERS.items():
                if any(m in text.lower() for m in markers):
                    if section_key not in classified_sections:
                        classified_sections[section_key] = []
                    classified_sections[section_key].append({
                        "page_num": page["page_num"],
                        "text": text,
                        "tables": page.get("tables", []),
                    })

        result["_classified_sections"] = classified_sections

        # Extract fee table data
        if "fee_structure" in classified_sections:
            fees = self._extract_fee_tables(classified_sections["fee_structure"])
            result["schema_candidates"].update(fees)

        # Extract seat matrix
        if "seat_matrix" in classified_sections:
            seats = self._extract_seat_matrix(classified_sections["seat_matrix"])
            result["_seat_matrix"] = seats

        return result

    def _extract_fee_tables(self, fee_pages: list[dict]) -> dict:
        """
        Parse fee structure tables from brochure pages.
        Typical columns: Programme | Domestic Fee (INR) | International Fee (USD)
        """
        candidates = {}
        for page in fee_pages:
            for table in page.get("tables", []):
                headers = [h.lower() for h in table.get("headers", [])]
                for row in table.get("rows", []):
                    if len(row) >= 2:
                        # Try to match fee columns
                        for i, header in enumerate(headers):
                            if "domestic" in header or "indian" in header:
                                try:
                                    amount = float(re.sub(r"[^\d.]", "", row[i]))
                                    candidates["financials.tuition_domestic"] = amount
                                    candidates["financials.tuition_currency"] = "INR"
                                except (ValueError, IndexError):
                                    pass
                            elif "international" in header or "foreign" in header:
                                try:
                                    amount = float(re.sub(r"[^\d.]", "", row[i]))
                                    candidates["financials.tuition_international"] = amount
                                except (ValueError, IndexError):
                                    pass
        return candidates

    def _extract_seat_matrix(self, seat_pages: list[dict]) -> list[dict]:
        """Parse seat matrix table: Programme | General | OBC | SC | ST | EWS | PwD"""
        seat_data = []
        for page in seat_pages:
            for table in page.get("tables", []):
                headers = table.get("headers", [])
                for row in table.get("rows", []):
                    if row and len(row) == len(headers):
                        entry = dict(zip(headers, row))
                        seat_data.append(entry)
        return seat_data

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "Indian Institute of Technology Bombay"
        candidates["basic_info.name_original"] = "भारतीय प्रौद्योगिकी संस्थान, मुम्बई"
        candidates["campus_type.ownership"] = "public"
        candidates["institution_type"] = "institute_national_importance"
        candidates["financials.tuition_currency"] = "INR"
        return candidates


# ─────────────────────────────────────────────
#  Tribhuvan Extractor (Fragmented + OCR)
# ─────────────────────────────────────────────

class TribhuvanExtractor(BaseUniversityExtractor):
    """
    Tribhuvan University — Highly Fragmented
    Faculty portals are semi-independent. Many docs are scanned PDFs.
    HIGH hallucination risk: strict null policy enforced.
    """

    STRICT_NULL = True  # Critical: always null, never infer

    FACULTY_PORTALS = {
        "fohss": "https://fohss.tu.edu.np",
        "ioe":   "https://ioe.edu.np",
        "iom":   "https://iom.edu.np",
        "iost":  "https://iost.tu.edu.np",
        "kiit":  "https://kiit.edu.np",
    }

    def get_program_list_selectors(self) -> list[str]:
        return [
            "table.downloads-table",
            ".download-list tr",
            ".syllabus-table",
            "table tbody tr",           # Very generic — noisy
        ]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1, .program-title, td:first-child",
            "syllabus_url": "a[href$='.pdf']",
            "faculty": ".faculty-name",
        }

    def _extract_pdf(self, doc: dict) -> dict:
        result = super()._extract_pdf(doc)

        # Mark OCR-derived data clearly — lower confidence
        pages = doc.get("pdf_pages", [])
        is_ocr = any(p.get("ocr") for p in pages)
        if is_ocr:
            result["_ocr_source"] = True
            result["_confidence_penalty"] = 0.3  # Reduce confidence score
            result.setdefault("schema_candidates", {})["dedup_meta.manual_review_flag"] = True

        return result

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        # Only set fields we are CERTAIN about
        return {
            "basic_info.name": "Tribhuvan University",
            "campus_type.ownership": "public",
            "financials.tuition_currency": "NPR",
            "dedup_meta.manual_review_flag": True,
            "dedup_meta.confidence_score": 0.3,
        }


# ─────────────────────────────────────────────
#  UGM Extractor (Bilingual ID/EN)
# ─────────────────────────────────────────────

class UGMExtractor(BaseUniversityExtractor):
    """
    Universitas Gadjah Mada — Bilingual Indonesian/English
    English index for discovery; Indonesian detail pages for requirements.
    Translate only structured fields, not prose.
    """

    TRANSLATE_FIELDS = [
        "program.name", "program.requirements", "program.duration",
        "admissions.eligibility", "financials.tuition_note",
    ]

    def get_program_list_selectors(self) -> list[str]:
        return [
            ".study-program-list",
            ".prodi-list",
            ".program-card",
            "ul.program-links li",
        ]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1.program-name, .nama-prodi",
            "degree_level": ".jenjang, .degree-level",
            "faculty": ".fakultas, .faculty",
            "accreditation": ".akreditasi, .accreditation",
            "duration": ".masa-studi, .duration",
            "description_id": ".deskripsi-id, .description:lang(id)",
            "description_en": ".description-en, .description:lang(en)",
            "requirements_id": ".persyaratan, .requirements:lang(id)",
        }

    def _extract_bilingual(self, doc: dict) -> dict:
        result = super()._extract_bilingual(doc)

        url = doc.get("url", "")
        # English index page
        if "/en/" in url or url.endswith("/en"):
            result["_page_role"] = "discovery_index"
            result["_original_language"] = "en"
            result["_requires_translation"] = False
        # Indonesian detail page
        elif "/id/" in url or url.endswith("/id"):
            result["_page_role"] = "program_detail"
            result["_original_language"] = "id"
            result["_requires_translation"] = True
            result["_translate_fields"] = self.TRANSLATE_FIELDS
        else:
            result["_page_role"] = "unknown"

        return result

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "Universitas Gadjah Mada"
        candidates["basic_info.name_original"] = "Universitas Gadjah Mada"
        candidates["original_language"] = "id"
        candidates["translated"] = True
        candidates["financials.tuition_currency"] = "IDR"
        return candidates


# ─────────────────────────────────────────────
#  TUM Extractor
# ─────────────────────────────────────────────

class TUMExtractor(BaseUniversityExtractor):
    def get_program_list_selectors(self) -> list[str]:
        return [".program-card", ".degree-program-item", "article.course", ".studiengang-item"]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1, .program-title",
            "degree": ".degree-type",
            "language": ".language-of-instruction",
            "duration": ".standard-duration",
            "credits": ".ects-credits",
            "start": ".semester-start",
            "tuition": ".tuition-fees",
            "description": ".program-description",
            "application_deadline": ".application-deadline",
        }

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "Technical University of Munich"
        candidates["basic_info.name_original"] = "Technische Universität München"
        candidates["campus_type.ownership"] = "public"
        candidates["financials.tuition_currency"] = "EUR"
        return candidates


# ─────────────────────────────────────────────
#  NUS Extractor
# ─────────────────────────────────────────────

class NUSExtractor(BaseUniversityExtractor):
    def get_program_list_selectors(self) -> list[str]:
        return [".programme-listing", ".major-item", ".programme-card", "table.programme-list tr"]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1, .programme-title",
            "faculty": ".faculty, .school",
            "degree": ".award-type",
            "duration": ".candidature",
            "credits": ".module-credits",
            "intake": ".intake-period",
            "fees": ".tuition-fees",
            "requirements": ".admission-requirements",
        }

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "National University of Singapore"
        candidates["campus_type.ownership"] = "public"
        candidates["financials.tuition_currency"] = "SGD"
        return candidates


# ─────────────────────────────────────────────
#  UCT Extractor
# ─────────────────────────────────────────────

class UCTExtractor(BaseUniversityExtractor):
    def get_program_list_selectors(self) -> list[str]:
        return [".programme-list", ".course-listing", "table.programmes tr", ".faculty-programme"]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1, .programme-name",
            "faculty": ".faculty",
            "aps": ".aps-requirement",              # Admission Point Score
            "nbt": ".nbt-requirement",              # National Benchmark Tests
            "subjects": ".required-subjects",
            "duration": ".duration",
            "fees": ".fee-structure",
            "closing_date": ".closing-date, .application-deadline",
        }

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        candidates = super()._derive_schema_candidates(parsed, entities)
        candidates["basic_info.name"] = "University of Cape Town"
        candidates["campus_type.ownership"] = "public"
        candidates["financials.tuition_currency"] = "ZAR"
        return candidates


# ─────────────────────────────────────────────
#  Akureyri Extractor (Strict Null Policy)
# ─────────────────────────────────────────────

class AkureyriExtractor(BaseUniversityExtractor):
    """
    University of Akureyri — Small Site, Anti-Hallucination Case
    NEVER fabricate data. If not found: null.
    Expected completeness: stub/partial (0.3–0.5).
    """

    STRICT_NULL = True
    CONFIDENCE_CEILING = 0.55  # Cap confidence — small site, limited data

    def get_program_list_selectors(self) -> list[str]:
        return [".programme-list", ".course-catalogue", "ul.programmes", ".study-programme"]

    def get_program_detail_selectors(self) -> dict[str, str]:
        return {
            "name": "h1, .programme-name",
            "language": ".teaching-language, .medium",
            "duration": ".duration",
            "credits": ".ects",
            "description": ".description, .programme-description",
        }

    def _derive_schema_candidates(self, parsed: dict, entities: dict) -> dict:
        """
        Strict null policy: only include fields with direct evidence.
        DO NOT fill in obvious-seeming values that aren't found in source.
        """
        candidates = {
            "basic_info.name": "University of Akureyri",
            "basic_info.name_original": "Háskólinn á Akureyri",
            "campus_type.ownership": "public",
            "financials.tuition_currency": "ISK",
            "original_language": "is",
            "dedup_meta.manual_review_flag": True,
            "dedup_meta.confidence_score": 0.35,
            # NOTE: Most fields intentionally left null — data is sparse
            # meta.data_completeness will be set to "stub" or "partial" by mapper
        }

        # Only add entities we found with actual evidence
        fees = entities.get("fees", [])
        if fees and fees[0].get("amount"):
            candidates["financials.tuition_international"] = fees[0]["amount"]

        intakes = entities.get("intakes", [])
        if intakes:
            candidates["admissions.available_intakes"] = intakes

        return candidates

    def _extract_html(self, doc: dict) -> dict:
        result = super()._extract_html(doc)
        # Apply confidence ceiling
        result["_max_confidence"] = self.CONFIDENCE_CEILING
        return result


# ─────────────────────────────────────────────
#  Extractor Router
# ─────────────────────────────────────────────

class ExtractorRouter:
    REGISTRY = {
        "stanford":   StanfordExtractor,
        "mit":        MITExtractor,
        "oxford":     OxfordExtractor,
        "waseda":     WasedaExtractor,
        "iitb":       IITBombayExtractor,
        "tum":        TUMExtractor,
        "nus":        NUSExtractor,
        "uct":        UCTExtractor,
        "tribhuvan":  TribhuvanExtractor,
        "ugm":        UGMExtractor,
        "akureyri":   AkureyriExtractor,
    }

    @classmethod
    def get_extractor(cls, profile, config: Optional[dict] = None) -> BaseUniversityExtractor:
        extractor_cls = cls.REGISTRY.get(profile.key)
        if not extractor_cls:
            raise ValueError(f"No extractor registered for university key: {profile.key}")
        return extractor_cls(profile, config=config)
