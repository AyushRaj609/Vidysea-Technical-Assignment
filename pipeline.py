"""
Multi-Regional University Extraction Pipeline
Orchestrates crawling, extraction, normalization, and schema mapping
across 11 architecturally diverse universities.
"""

from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pathlib import Path
import json
import yaml
import os
import re
import sqlite3
import tempfile
from dotenv import load_dotenv

try:
    from agno.agent import Agent as AgnoAgent  # type: ignore
except Exception:  # pragma: no cover
    AgnoAgent = object

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  Enums and Constants
# ─────────────────────────────────────────────

class SourceType(str, Enum):
    STRUCTURED_HTML   = "structured_html"    # Stanford, MIT, Oxford, TUM, NUS, Akureyri
    JS_HEAVY          = "js_heavy"           # Waseda
    PDF_BROCHURE      = "pdf_brochure"       # IIT Bombay, Tribhuvan
    BILINGUAL         = "bilingual"          # UGM (Bahasa + English)
    FRAGMENTED_PORTAL = "fragmented_portal"  # Tribhuvan (mixed)
    PROSPECTUS_DRIVEN = "prospectus_driven"  # UCT


class RenderStrategy(str, Enum):
    PLAIN_HTTP  = "plain_http"        # Static HTML, no JS needed
    HEADLESS    = "headless_browser"  # Playwright for JS-rendered pages
    PDF_PARSER  = "pdf_parser"        # PDF extraction pipeline
    HYBRID      = "hybrid"           # HTTP first, fallback to headless


class SourceTier(int, Enum):
    """Schema-defined source priority ladder."""
    UNIVERSITY_SITE   = 1  # Ground truth — never overwritten
    ACCREDITATION     = 2  # DEQAR, CRICOS, NAAC
    RANKINGS          = 3  # QS, THE, ARWU
    GOVERNMENT        = 4  # IPEDS, UCAS, PDDikti
    AGGREGATORS       = 5  # StudyPortals, UniPage


# ─────────────────────────────────────────────
#  University Profile Registry
# ─────────────────────────────────────────────

@dataclass
class UniversityProfile:
    """
    Static configuration for each target university.
    Drives crawler selection, language handling, and extractor routing.
    """
    key: str                           # Internal identifier
    name: str                          # Official English name
    country_code3: str                 # ISO 3166-1 alpha-3 lowercase
    country_id: str                    # ISO 3166-1 alpha-2
    country: str
    state: str
    city: str
    continent: str
    website: str
    source_type: SourceType
    render_strategy: RenderStrategy
    languages: list[str]               # Primary source languages (ISO 639-1)
    seed_urls: list[str]               # Entry points for crawl graph
    program_list_urls: list[str]       # Direct program listing pages
    pdf_entry_points: list[str]        # For PDF-first sources
    requires_translation: bool
    hallucination_risk: str            # "low" | "medium" | "high"
    crawl_notes: str
    extractor_class: str               # Python class name to instantiate
    currency: str                      # ISO 4217
    timezone: str

    # Freshness controls
    refresh_interval_days: int = 30
    incremental_refresh: bool = False  # True = can do delta crawls

    # Identity
    slug: str = ""

    def fp2(self) -> str:
        """Compute geo-based fingerprint matching schema _id format."""
        nc = self.name.lower().replace(",","").replace(".","")
        return f"{self.country_code3}|{self.state.lower()}|{self.city.lower()}|{nc}"


UNIVERSITY_REGISTRY: dict[str, UniversityProfile] = {

    "stanford": UniversityProfile(
        key="stanford",
        name="Stanford University",
        country_code3="usa", country_id="US",
        country="United States", state="California", city="Stanford",
        continent="North America",
        website="https://www.stanford.edu",
        source_type=SourceType.STRUCTURED_HTML,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["en"],
        seed_urls=[
            "https://explorecourses.stanford.edu",
            "https://bulletin.stanford.edu",
            "https://www.stanford.edu/programs/",
        ],
        program_list_urls=[
            "https://explorecourses.stanford.edu/search?view=catalog&q=&filter-departmentcode-MATH=on",
            "https://bulletin.stanford.edu/programs",
        ],
        pdf_entry_points=[],
        requires_translation=False,
        hallucination_risk="low",
        crawl_notes=(
            "Highly structured. ExploreCourses has Catalog & Schedule views, refreshes daily. "
            "Use subject/cat-number pagination. Bulletin has canonical program metadata. "
            "Incremental: track Last-Modified header per subject page."
        ),
        extractor_class="StanfordExtractor",
        currency="USD",
        timezone="America/Los_Angeles",
        refresh_interval_days=7,
        incremental_refresh=True,
        slug="stanford-university",
    ),

    "mit": UniversityProfile(
        key="mit",
        name="Massachusetts Institute of Technology",
        country_code3="usa", country_id="US",
        country="United States", state="Massachusetts", city="Cambridge",
        continent="North America",
        website="https://www.mit.edu",
        source_type=SourceType.STRUCTURED_HTML,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["en"],
        seed_urls=[
            "https://student.mit.edu/catalog/index.cgi",
            "https://student.mit.edu/catalog/help.html",
            "https://catalog.mit.edu",
        ],
        program_list_urls=[
            "https://student.mit.edu/catalog/index.cgi",
            "https://catalog.mit.edu/schools/",
        ],
        pdf_entry_points=[],
        requires_translation=False,
        hallucination_risk="low",
        crawl_notes=(
            "Split across catalog, subject listing, and schedule pages. "
            "Subject Listing searchable by name/number/description/term/instructor. "
            "Schedule URLs embedded inside subject descriptions — must capture linked class pages. "
            "Use catalog.mit.edu for program-level metadata; student.mit.edu for course-level."
        ),
        extractor_class="MITExtractor",
        currency="USD",
        timezone="America/New_York",
        refresh_interval_days=14,
        slug="massachusetts-institute-of-technology",
    ),

    "oxford": UniversityProfile(
        key="oxford",
        name="University of Oxford",
        country_code3="gbr", country_id="GB",
        country="United Kingdom", state="England", city="Oxford",
        continent="Europe",
        website="https://www.ox.ac.uk",
        source_type=SourceType.STRUCTURED_HTML,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["en"],
        seed_urls=[
            "https://www.ox.ac.uk/admissions/undergraduate/courses/course-listing",
            "https://www.ox.ac.uk/admissions/graduate/courses/courses-listing",
            "https://www.graduate.ox.ac.uk/courses",
        ],
        program_list_urls=[
            "https://www.ox.ac.uk/admissions/undergraduate/courses/course-listing",
            "https://www.ox.ac.uk/admissions/graduate/courses/courses-listing",
        ],
        pdf_entry_points=[],
        requires_translation=False,
        hallucination_risk="low",
        crawl_notes=(
            "Legacy structure with separate UG and PG flows. "
            "UG listing: A-Z view + admissions requirements summary table. "
            "PG: keyword filtering + course finder widget (check if JS; may need headless). "
            "Per-program pages have UCAS codes, typical offers, and test requirements — capture all."
        ),
        extractor_class="OxfordExtractor",
        currency="GBP",
        timezone="Europe/London",
        refresh_interval_days=30,
        slug="university-of-oxford",
    ),

    "waseda": UniversityProfile(
        key="waseda",
        name="Waseda University",
        country_code3="jpn", country_id="JP",
        country="Japan", state="Tokyo", city="Shinjuku",
        continent="Asia",
        website="https://www.waseda.jp",
        source_type=SourceType.JS_HEAVY,
        render_strategy=RenderStrategy.HEADLESS,
        languages=["ja", "en"],
        seed_urls=[
            "https://www.waseda.jp/top/en/academics/programs",
            "https://www.waseda.jp/top/academics",  # Japanese root
            "https://www.waseda.jp/fpse/gsps/en/students/program",
        ],
        program_list_urls=[
            "https://www.waseda.jp/top/en/academics/programs",
        ],
        pdf_entry_points=[],
        requires_translation=True,
        hallucination_risk="medium",
        crawl_notes=(
            "Web Syllabus Search is AJAX-heavy — use Playwright with wait_for_selector. "
            "Language markers: J=Japanese only, E=English only, JE=bilingual. "
            "Filter by lang marker before sending to translator. "
            "Domestic programs often Japanese-only; international/English-taught programs have EN pages. "
            "Warn: course lists may change mid-year — always record scraped_at."
        ),
        extractor_class="WasedaExtractor",
        currency="JPY",
        timezone="Asia/Tokyo",
        refresh_interval_days=30,
        slug="waseda-university",
    ),

    "iitb": UniversityProfile(
        key="iitb",
        name="Indian Institute of Technology Bombay",
        country_code3="ind", country_id="IN",
        country="India", state="Maharashtra", city="Mumbai",
        continent="Asia",
        website="https://www.iitb.ac.in",
        source_type=SourceType.PDF_BROCHURE,
        render_strategy=RenderStrategy.PDF_PARSER,
        languages=["en"],
        seed_urls=[
            "https://www.iitb.ac.in/newacadhome/",
            "https://www.iitb.ac.in/admissions/",
        ],
        program_list_urls=[
            "https://www.iitb.ac.in/newacadhome/",
        ],
        pdf_entry_points=[
            "https://www.iitb.ac.in/newacadhome/MTECH_BROUCHURE2025-26.pdf",
            "https://www.iitb.ac.in/newacadhome/toPHD.jsp",  # PhD info page with PDF links
            "https://www.iitb.ac.in/admissions/",           # Harvest all PDF links from here
        ],
        requires_translation=False,
        hallucination_risk="medium",
        crawl_notes=(
            "PRIMARY source = downloadable PDF brochures. "
            "PDFs include: important dates, eligibility, fees, application instructions, program rules. "
            "Pipeline: discover PDF links from admissions pages → download → extract with pdfplumber. "
            "Preserve section boundaries, page numbers, and tables as structured sub-docs. "
            "GATE scores, CGPA requirements, and seat matrices are typically in table format. "
            "Cross-check HTML pages for current-year fee updates."
        ),
        extractor_class="IITBombayExtractor",
        currency="INR",
        timezone="Asia/Kolkata",
        refresh_interval_days=60,
        slug="indian-institute-of-technology-bombay",
    ),

    "tum": UniversityProfile(
        key="tum",
        name="Technical University of Munich",
        country_code3="deu", country_id="DE",
        country="Germany", state="Bavaria", city="Munich",
        continent="Europe",
        website="https://www.tum.de",
        source_type=SourceType.STRUCTURED_HTML,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["de", "en"],
        seed_urls=[
            "https://www.tum.de/en/studies/application/bachelors-degree-programs",
            "https://www.tum.de/en/studies/degree-programs",
            "https://www.tum.de/en/studies/application/masters-degree-programs",
        ],
        program_list_urls=[
            "https://www.tum.de/en/studies/application/bachelors-degree-programs",
            "https://www.tum.de/en/studies/application/masters-degree-programs",
        ],
        pdf_entry_points=[],
        requires_translation=True,  # Some program detail pages are German-first
        hallucination_risk="low",
        crawl_notes=(
            "Large program inventory — enumerate program cards from listing pages, then drill into detail. "
            "Bachelor and master pages explicitly point to degree-program overview pages. "
            "Many programs offered in English — flag language_of_instruction per program. "
            "German detail pages exist for programs not fully translated — use DE→EN translation only for missing fields. "
            "Check TUMonline for course-level data (separate system)."
        ),
        extractor_class="TUMExtractor",
        currency="EUR",
        timezone="Europe/Berlin",
        refresh_interval_days=30,
        slug="technical-university-of-munich",
    ),

    "nus": UniversityProfile(
        key="nus",
        name="National University of Singapore",
        country_code3="sgp", country_id="SG",
        country="Singapore", state="Central Region", city="Singapore",
        continent="Asia",
        website="https://www.nus.edu.sg",
        source_type=SourceType.STRUCTURED_HTML,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["en"],
        seed_urls=[
            "https://www.nus.edu.sg/oam/undergraduate-programmes",
            "https://nusbulletin.nus.edu.sg",
            "https://www.nus.edu.sg/admissions/graduate",
        ],
        program_list_urls=[
            "https://www.nus.edu.sg/oam/undergraduate-programmes",
            "https://www.nus.edu.sg/admissions/graduate/graduate-programmes-by-coursework",
        ],
        pdf_entry_points=[],
        requires_translation=False,
        hallucination_risk="low",
        crawl_notes=(
            "Faculty/pathway crawler: UG page organizes by majors, second majors, minors, faculties, A-Z. "
            "Graduate: dedicated program search + overview. "
            "Cross-link faculty pages into program hubs. "
            "NUS Bulletin has authoritative course-level data — treat as Tier 1 source. "
            "Check for module credit requirements per major."
        ),
        extractor_class="NUSExtractor",
        currency="SGD",
        timezone="Asia/Singapore",
        refresh_interval_days=30,
        slug="national-university-of-singapore",
    ),

    "uct": UniversityProfile(
        key="uct",
        name="University of Cape Town",
        country_code3="zaf", country_id="ZA",
        country="South Africa", state="Western Cape", city="Cape Town",
        continent="Africa",
        website="https://www.uct.ac.za",
        source_type=SourceType.PROSPECTUS_DRIVEN,
        render_strategy=RenderStrategy.HYBRID,
        languages=["en"],
        seed_urls=[
            "https://www.uct.ac.za/apply/how-to-apply",
            "https://www.uct.ac.za/apply/undergraduate",
            "https://www.uct.ac.za/apply/postgraduate",
            "https://www.news.uct.ac.za/news/videos/applications-admissions/",
        ],
        program_list_urls=[
            "https://www.uct.ac.za/apply/undergraduate",
            "https://www.uct.ac.za/apply/postgraduate",
        ],
        pdf_entry_points=[
            # Prospectus PDF — URL changes annually, must be discovered from admissions page
            "https://www.uct.ac.za/apply/undergraduate",  # Harvest prospectus PDF link dynamically
        ],
        requires_translation=False,
        hallucination_risk="medium",
        crawl_notes=(
            "Prospectus-first: undergraduate prospectus contains all UG programmes. "
            "Also links faculty handbooks and application material. "
            "Key dates: UG applications for 2027 open April, close 31 July 2026. "
            "Discover prospectus PDF link dynamically from admissions page each cycle. "
            "Also monitor news.uct.ac.za for admissions-cycle announcements. "
            "Cross-check faculty handbook PDFs for programme-specific entry requirements."
        ),
        extractor_class="UCTExtractor",
        currency="ZAR",
        timezone="Africa/Johannesburg",
        refresh_interval_days=60,
        slug="university-of-cape-town",
    ),

    "tribhuvan": UniversityProfile(
        key="tribhuvan",
        name="Tribhuvan University",
        country_code3="npl", country_id="NP",
        country="Nepal", state="Bagmati Province", city="Kathmandu",
        continent="Asia",
        website="https://tribhuvan-university.edu.np",
        source_type=SourceType.FRAGMENTED_PORTAL,
        render_strategy=RenderStrategy.HYBRID,
        languages=["en", "ne"],  # Nepali
        seed_urls=[
            "https://tribhuvan-university.edu.np",
            "https://fohss.tu.edu.np/downloads",
            "https://ioe.edu.np",  # Institute of Engineering
        ],
        program_list_urls=[
            "https://tribhuvan-university.edu.np/faculties",
            "https://fohss.tu.edu.np/downloads?category=14",
        ],
        pdf_entry_points=[
            "https://fohss.tu.edu.np/downloads?category=14",  # Syllabus tables with PDF links
            "https://ioe.edu.np/syllabus",
        ],
        requires_translation=True,  # Some Nepali content
        hallucination_risk="high",
        crawl_notes=(
            "FRAGMENTED: data buried in scanned PDF notices and non-standard HTML tables. "
            "Pipeline: directory discovery → harvest all PDF links → download → OCR if scanned → extract. "
            "Table reconstruction from noisy pages required — use camelot/tabula with fallback to regex. "
            "Faculty portals are semi-independent (FOHSS, IOE, etc.) — crawl each separately. "
            "Many syllabi are only in PDF calendars and brochures. "
            "HIGH hallucination risk: if data is absent, store null — do NOT infer/fabricate. "
            "Flag manual_review_flag=true for all records until human-verified."
        ),
        extractor_class="TribhuvanExtractor",
        currency="NPR",
        timezone="Asia/Kathmandu",
        refresh_interval_days=90,
        slug="tribhuvan-university",
    ),

    "ugm": UniversityProfile(
        key="ugm",
        name="Universitas Gadjah Mada",
        country_code3="idn", country_id="ID",
        country="Indonesia", state="Special Region of Yogyakarta", city="Yogyakarta",
        continent="Asia",
        website="https://ugm.ac.id",
        source_type=SourceType.BILINGUAL,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["id", "en"],  # Bahasa Indonesia primary
        seed_urls=[
            "https://ugm.ac.id/en/prodi/",         # English program index
            "https://ugm.ac.id/id/prodi/",          # Indonesian detail pages
            "https://ugm.ac.id/en/study/",
        ],
        program_list_urls=[
            "https://ugm.ac.id/en/prodi/",
            "https://ugm.ac.id/id/prodi/",
        ],
        pdf_entry_points=[],
        requires_translation=True,
        hallucination_risk="medium",
        crawl_notes=(
            "BILINGUAL PIPELINE REQUIRED. "
            "English index: broad program list — use for discovery and basic metadata. "
            "Indonesian detail pages: program-specific requirements, duration, fees, entry criteria. "
            "Pipeline: detect language per page (langdetect) → translate ID→EN only for schema-needed fields. "
            "Preserve original_language='id', translated=true for translated records. "
            "Do NOT translate descriptive prose — translate only structured data fields. "
            "PDDikti (government portal) is secondary source for accreditation and enrollment data."
        ),
        extractor_class="UGMExtractor",
        currency="IDR",
        timezone="Asia/Jakarta",
        refresh_interval_days=60,
        slug="universitas-gadjah-mada",
    ),

    "akureyri": UniversityProfile(
        key="akureyri",
        name="University of Akureyri",
        country_code3="isl", country_id="IS",
        country="Iceland", state="Northeastern Region", city="Akureyri",
        continent="Europe",
        website="https://www.unak.is",
        source_type=SourceType.STRUCTURED_HTML,
        render_strategy=RenderStrategy.PLAIN_HTTP,
        languages=["is", "en"],  # Icelandic primary, English available
        seed_urls=[
            "https://www.unak.is/english",
            "https://www.unak.is/english/studies/",
            "https://ugla.unak.is",  # Course catalogue system
        ],
        program_list_urls=[
            "https://www.unak.is/english/studies/",
        ],
        pdf_entry_points=[],
        requires_translation=True,  # Many programme names are Icelandic-only
        hallucination_risk="high",
        crawl_notes=(
            "SMALL SITE — DO NOT HALLUCINATE. "
            "Most programmes taught in Icelandic — explicitly noted on site. "
            "English site links to 'Curriculum & course catalogue' but catalogue has many Icelandic names. "
            "STRICT NULL POLICY: if a field cannot be found with high confidence, store null. "
            "Do not force 150-parameter schema when data is absent. "
            "Record stays as stub/partial — this is expected and correct. "
            "confidence_score should reflect actual data quality (likely 0.3-0.5). "
            "manual_review_flag=true always for this institution."
        ),
        extractor_class="AkureyriExtractor",
        currency="ISK",
        timezone="Atlantic/Reykjavik",
        refresh_interval_days=90,
        slug="university-of-akureyri",
    ),
}


# ─────────────────────────────────────────────
#  Semantic Document Model
# ─────────────────────────────────────────────

@dataclass
class PageSection:
    """
    Represents a semantic section within a crawled page.
    Preserves document hierarchy before schema mapping.
    """
    level: int          # Heading level (1=H1, 2=H2, 3=H3, 0=root)
    title: str
    paragraphs: list[str] = field(default_factory=list)
    tables: list[dict]  = field(default_factory=list)   # [{headers, rows}]
    lists: list[str]    = field(default_factory=list)
    children: list["PageSection"] = field(default_factory=list)
    source_element: str = ""  # CSS selector or XPath of origin


@dataclass
class RawPageDocument:
    """
    Raw crawled page stored BEFORE normalization.
    Matches schema's sources[].source_captured_data philosophy:
    "Nothing from the source should be lost."
    """
    url: str
    scraped_at: str                           # ISO 8601
    content_type: str                         # "html" | "pdf" | "json"
    original_language: str                    # ISO 639-1
    title: str
    meta_description: str
    section_tree: list[PageSection]           # Full heading hierarchy
    raw_html: Optional[str] = None            # Preserved for reprocessing
    pdf_pages: Optional[list[dict]] = None    # For PDF sources: {page_num, text, tables}
    http_status: int = 200
    last_modified: Optional[str] = None       # HTTP header value
    page_number: Optional[int] = None         # For PDF: page number
    source_name: str = ""                     # Which portal this came from


@dataclass
class SemanticDocument:
    """
    Four-layer semantic object derived from RawPageDocument.
    Layer 1: Page metadata
    Layer 2: Section tree (title → h1/h2/h3 → paragraphs → lists → tables)
    Layer 3: Named entities (programs, fees, dates, requirements)
    Layer 4: Schema candidates (validated field→value pairs ready for normalization)
    """
    page_meta: dict
    sections: list[PageSection]
    entities: dict[str, Any]              # Named entities by type
    schema_candidates: dict[str, Any]     # dot-path keys → candidate values
    confidence: float = 0.0
    requires_human_review: bool = False
    translation_applied: bool = False
    source_language: str = "en"


# ─────────────────────────────────────────────
#  Agent Contracts (Agno-style orchestration)
# ─────────────────────────────────────────────

@dataclass
class AgentPayload:
    """Typed handoff payload across orchestrated agents."""
    university_key: str
    profile: UniversityProfile
    raw_documents: list[dict] = field(default_factory=list)
    semantic_documents: list[dict] = field(default_factory=list)
    record: Optional[dict] = None
    evidence: dict[str, list[dict]] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)


class CrawlAgent(AgnoAgent):
    """Discovery and retrieval agent."""

    def __init__(self, config: dict):
        self.config = config

    @staticmethod
    def _normalize_domain(value: str) -> str:
        cleaned = re.sub(r"^https?://", "", (value or "").strip().lower())
        cleaned = re.sub(r"^www\.", "", cleaned)
        return cleaned.split("/")[0]

    async def run(self, payload: AgentPayload) -> AgentPayload:
        from crawler_router import CrawlerRouter
        from discovery import DuckDuckGoDiscovery

        discovery_cfg = self.config.get("discovery", {})
        discovered_urls: list[str] = []
        if discovery_cfg.get("enabled", False):
            query_decomp_cfg = discovery_cfg.get("query_decomposition", {})
            trusted_cfg = self.config.get("trusted_sources", {})
            trusted_domains = trusted_cfg.get("domains", [])
            ddg_cfg = discovery_cfg.get("ddg", {})
            websearcher_cfg = discovery_cfg.get("websearcher", {})
            tier1_domains = sorted(
                {
                    self._normalize_domain(url)
                    for url in (payload.profile.seed_urls + payload.profile.program_list_urls)
                    if self._normalize_domain(url)
                }
            )
            trusted_allowlist = sorted({self._normalize_domain(d) for d in trusted_domains if d})
            allowed_domains = sorted(set(tier1_domains + trusted_allowlist))
            base_queries = discovery_cfg.get(
                "query_templates",
                [
                    "{name} programs site:{domain}",
                    "{name} admissions site:{domain}",
                    "{name} course catalog site:{domain}",
                    "{name} syllabus pdf site:{domain}",
                ],
            )
            queries: list[str] = []
            # Tier 1 should remain the primary search intent.
            for domain in tier1_domains[:2]:
                for template in base_queries:
                    queries.append(template.format(name=payload.profile.name, domain=domain))
            if query_decomp_cfg.get("enabled", False):
                for family, templates in (query_decomp_cfg.get("templates", {}) or {}).items():
                    normalized_family = family
                    if family == "international_students":
                        normalized_family = "admissions.international_students"
                    family_domains = tier1_domains[:1]
                    configured_domains = trusted_cfg.get("family_domains", {}).get(normalized_family) or trusted_cfg.get("family_domains", {}).get(family)
                    if configured_domains:
                        family_domains = [
                            self._normalize_domain(domain)
                            for domain in configured_domains
                            if self._normalize_domain(domain)
                        ]
                    for domain in family_domains:
                        for template in templates:
                            queries.append(template.format(name=payload.profile.name, domain=domain))
            discovery = DuckDuckGoDiscovery(
                max_results_per_query=int(discovery_cfg.get("max_results_per_query", 8)),
                fallback_provider=str(discovery_cfg.get("fallback_provider", "") or ""),
                ddg_cooldown_seconds=float(ddg_cfg.get("cooldown_seconds", 1.0)),
                max_queries_per_domain_batch=int(ddg_cfg.get("max_queries_per_domain_batch", 8)),
                websearcher_config=websearcher_cfg,
            )
            discovered_urls = discovery.discover_urls(payload.profile.name, allowed_domains, queries)
            runtime_store = self.config.setdefault("_runtime_discovery", {})
            runtime_store[payload.profile.key] = discovered_urls

        router = CrawlerRouter(payload.profile, self.config)
        payload.raw_documents = await router.crawl()
        if discovered_urls:
            payload.coverage["discovered_urls"] = len(discovered_urls)
        return payload


class ExtractAgent(AgnoAgent):
    """Semantic extraction and field-candidate generation agent."""

    def __init__(self, config: dict):
        self.config = config

    async def run(self, payload: AgentPayload) -> AgentPayload:
        from university_extractors import ExtractorRouter
        from llm_recovery import NullFieldRecoveryEngine

        extractor = ExtractorRouter.get_extractor(payload.profile, config=self.config)
        payload.semantic_documents = [extractor.extract(doc) for doc in payload.raw_documents]
        payload.semantic_documents = self._apply_target_playbook(payload.profile.key, payload.semantic_documents)

        # Build evidence map used by validation and reporting.
        evidence: dict[str, list[dict]] = {}
        for doc in payload.semantic_documents:
            src = doc.get("_source_url", "")
            scraped_at = doc.get("_scraped_at")
            for field, value in doc.get("schema_candidates", {}).items():
                if value is None:
                    continue
                evidence.setdefault(field, []).append(
                    {"url": src, "scraped_at": scraped_at, "value": value}
                )

        # Null-aware structured recovery: strict JSON schema first, compound fallback.
        recovery_cfg = self.config.get("null_recovery", {})
        if recovery_cfg.get("enabled", False):
            merged_keys = set(evidence.keys())
            target_fields = recovery_cfg.get("target_fields", [])
            missing_fields = [f for f in target_fields if f not in merged_keys]
            if len(missing_fields) >= int(recovery_cfg.get("trigger_min_missing_fields", 1)):
                engine = NullFieldRecoveryEngine(self.config)
                recovered = await asyncio.to_thread(
                    engine.recover_fields,
                    payload.profile,
                    payload.semantic_documents,
                    missing_fields,
                )
                recovery_meta = dict(engine.last_recovery_meta or {})
                if recovered:
                    if payload.semantic_documents:
                        payload.semantic_documents[0].setdefault("schema_candidates", {}).update(recovered)
                    provider = recovery_meta.get("provider", "llm")
                    for field, value in recovered.items():
                        evidence.setdefault(field, []).append(
                            {
                                "url": f"llm://{provider}/{payload.profile.key}",
                                "scraped_at": datetime.now(timezone.utc).isoformat(),
                                "value": value,
                            }
                        )
                    payload.coverage["llm_recovered_fields"] = len(recovered)
                payload.coverage["llm_recovery"] = recovery_meta
        payload.evidence = evidence
        return payload

    def _apply_target_playbook(self, key: str, docs: list[dict]) -> list[dict]:
        """
        University-specific extraction guardrails to reduce false positives.
        """
        for doc in docs:
            candidates = doc.setdefault("schema_candidates", {})
            url = (doc.get("_source_url") or "").lower()
            if key in {"stanford", "mit", "oxford", "tum", "nus"}:
                if "admission" in url or "apply" in url:
                    candidates.setdefault("status", "active")
            elif key in {"iitb", "uct"}:
                if doc.get("page_meta", {}).get("type") == "pdf":
                    candidates.setdefault("admissions.program_dates_independent", True)
            elif key == "tribhuvan":
                candidates["dedup_meta.manual_review_flag"] = True
                candidates.setdefault("dedup_meta.confidence_score", 0.3)
            elif key == "waseda":
                candidates.setdefault("original_language", "ja")
                if doc.get("_lang_marker") == "J":
                    candidates["translated"] = True
            elif key == "ugm":
                if doc.get("_original_language") == "id":
                    candidates["translated"] = True
                    candidates["original_language"] = "id"
            elif key == "akureyri":
                # Small-site anti-hallucination: keep conservative confidence baseline.
                candidates.setdefault("dedup_meta.manual_review_flag", True)
                candidates.setdefault("dedup_meta.confidence_score", 0.35)
        return docs


class VerifyAgent(AgnoAgent):
    """Schema mapping, QA gating, and report synthesis agent."""

    def __init__(self, config: dict, run_id: str):
        self.config = config
        self.run_id = run_id

    async def run(self, payload: AgentPayload) -> AgentPayload:
        from schema_mapper import SchemaMapper, QAPass

        mapper = SchemaMapper(payload.profile, self.run_id, config=self.config)
        record = mapper.map(payload.semantic_documents, evidence=payload.evidence)
        record = QAPass.run(record, payload.profile)
        pre_verify_coverage = dict(payload.coverage or {})

        qa_issues = record.get("_qa_issues", [])
        guard_cfg = self.config.get("hallucination_guard", {})
        high_risk_max = guard_cfg.get("high_risk_max_completeness", 0.65)
        confidence_threshold = guard_cfg.get("confidence_threshold", 0.4)
        fail_on_manual_review = bool(guard_cfg.get("fail_on_manual_review", False))
        completeness = record.get("data_completeness_score", 0.0)
        confidence = record.get("dedup_meta", {}).get("confidence_score", 0.0)

        gate_failures = [issue for issue in qa_issues if issue != "HIGH_HALLUCINATION_RISK: manual review required"]
        if fail_on_manual_review and "HIGH_HALLUCINATION_RISK: manual review required" in qa_issues:
            gate_failures.append("HIGH_HALLUCINATION_RISK: manual review required")
        if payload.profile.hallucination_risk == "high" and completeness > high_risk_max:
            gate_failures.append("HIGH_RISK_COMPLETENESS_TOO_HIGH")
        if confidence < confidence_threshold and payload.profile.hallucination_risk != "high":
            gate_failures.append("CONFIDENCE_BELOW_THRESHOLD")

        payload.record = record
        coverage = {
            "university_key": payload.university_key,
            "documents_crawled": len(payload.raw_documents),
            "documents_extracted": len(payload.semantic_documents),
            "evidence_fields": len(payload.evidence),
            "completeness_score": completeness,
            "confidence_score": confidence,
            "manual_review_flag": record.get("dedup_meta", {}).get("manual_review_flag", False),
            "quality_gate_passed": len(gate_failures) == 0,
            "quality_gate_failures": gate_failures,
            "model_routing": self.config.get("llm_routing_effective", self.config.get("llm_routing", {})),
        }
        for key, value in pre_verify_coverage.items():
            coverage.setdefault(key, value)
        payload.coverage = coverage
        return payload


class UniversityPipeline:
    """
    Main orchestrator. Runs all 11 universities through the tiered pipeline:

    Phase 1: Discovery — build URL graph per domain
    Phase 2: Classification — identify source type per URL
    Phase 3: Render — fetch with appropriate strategy
    Phase 4: Extract — parse into SemanticDocument
    Phase 5: Normalize — map to schema with strict nulls
    Phase 6: QA — confidence scoring, conflict resolution, manual flags
    """

    def __init__(self, config: dict, run_id: str = ""):
        self.config = config
        self.run_id = run_id or f"extract_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self.results: dict[str, dict] = {}
        self.crawl_agent = CrawlAgent(config)
        self.extract_agent = ExtractAgent(config)
        self.verify_agent = VerifyAgent(config, self.run_id)

    async def run(self, university_keys: Optional[list[str]] = None) -> dict:
        """Run pipeline for selected (or all) universities."""
        targets = university_keys or list(UNIVERSITY_REGISTRY.keys())

        # Recommended processing order (from architecture analysis):
        # 1. Stanford, MIT, Oxford — harden generic HTML extractor
        # 2. TUM, NUS — large catalog pagination
        # 3. Waseda — JS rendering
        # 4. IIT Bombay — PDF ingestion
        # 5. Tribhuvan — noisy PDF/table recovery
        # 6. UGM — bilingual translation
        # 7. UCT — prospectus/news discovery
        # 8. Akureyri — hallucination test case (always last)
        ordered = self._order_by_complexity(targets)

        logger.info(f"Pipeline {self.run_id} starting — {len(ordered)} universities")

        max_concurrent = self.config.get("pipeline", {}).get("max_concurrent_universities", 3)
        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_one(key: str):
            profile = UNIVERSITY_REGISTRY[key]
            logger.info(f"[{key.upper()}] Starting extraction — strategy={profile.render_strategy.value}")
            async with semaphore:
                try:
                    result = await self._process_university(profile)
                    self.results[key] = result
                    logger.info(
                        f"[{key.upper()}] ✓ Completed — completeness={result.get('data_completeness_score', 0):.2f}"
                    )
                except Exception as e:
                    logger.error(f"[{key.upper()}] ✗ Failed: {e}")
                    self._write_failed_university_output(profile, str(e))
                    self.results[key] = {"error": str(e), "key": key}

        await asyncio.gather(*(run_one(key) for key in ordered))

        return self.results

    async def _process_university(self, profile: UniversityProfile) -> dict:
        payload = AgentPayload(university_key=profile.key, profile=profile)
        payload = await self.crawl_agent.run(payload)
        payload = await self.extract_agent.run(payload)
        payload = await self.verify_agent.run(payload)
        self._write_university_outputs(profile.key, payload)
        if not payload.coverage.get("quality_gate_passed", False):
            failures = ", ".join(payload.coverage.get("quality_gate_failures", []))
            raise ValueError(f"quality gates failed: {failures}")
        return payload.record or {}

    def _order_by_complexity(self, keys: list[str]) -> list[str]:
        """Process simple HTML sites first to harden extractors before complex sources."""
        priority = [
            "stanford", "mit", "oxford",  # Phase A: HTML extractors
            "tum", "nus",                  # Phase B: Large catalogs
            "waseda",                      # Phase C: JS rendering
            "iitb",                        # Phase D: PDF ingestion
            "tribhuvan",                   # Phase E: Noisy PDFs
            "ugm",                         # Phase F: Bilingual
            "uct",                         # Phase G: Prospectus
            "akureyri",                    # Phase H: Hallucination test (always last)
        ]
        ordered = [k for k in priority if k in keys]
        remaining = [k for k in keys if k not in ordered]
        return ordered + remaining

    def _write_university_outputs(self, key: str, payload: AgentPayload) -> None:
        output_dir = Path(self.config.get("pipeline", {}).get("output_dir", "output")) / self.run_id / key
        output_dir.mkdir(parents=True, exist_ok=True)

        record_path = output_dir / "record.json"
        evidence_path = output_dir / "evidence.json"
        coverage_path = output_dir / "coverage_report.json"

        with record_path.open("w", encoding="utf-8") as f:
            json.dump(payload.record or {}, f, ensure_ascii=False, indent=2)
        with evidence_path.open("w", encoding="utf-8") as f:
            json.dump(payload.evidence, f, ensure_ascii=False, indent=2)
        with coverage_path.open("w", encoding="utf-8") as f:
            json.dump(payload.coverage, f, ensure_ascii=False, indent=2)
        self._write_university_record_file(key, payload)
        self._write_to_storage(key, payload)

    def _write_failed_university_output(self, profile: UniversityProfile, error: str) -> None:
        payload = AgentPayload(university_key=profile.key, profile=profile)
        payload.record = {
            "_id": f"{profile.key}:{self.run_id}",
            "basic_info": {
                "name": profile.name,
                "website": profile.seed_urls[0] if profile.seed_urls else "",
            },
            "extraction_error": error,
        }
        payload.evidence = []
        payload.coverage = {
            "quality_gate_passed": False,
            "quality_gate_failures": [error],
            "completeness_score": 0.0,
            "manual_review_flag": True,
            "field_coverage": {},
        }
        self._write_university_outputs(profile.key, payload)

    def _write_to_storage(self, key: str, payload: AgentPayload) -> None:
        storage_cfg = self.config.get("storage", {})
        backend = str(storage_cfg.get("backend", "json")).strip().lower()
        if backend == "json":
            self._write_to_local_json(key, payload)
            return
        if backend == "sqlite":
            self._write_to_sqlite(key, payload)
            return
        if backend == "both":
            self._write_to_local_json(key, payload)
            self._write_to_sqlite(key, payload)
            return
        logger.warning(f"Unknown storage backend '{backend}', skipping persisted index write.")

    def _write_university_record_file(self, key: str, payload: AgentPayload) -> None:
        storage_cfg = self.config.get("storage", {})
        base = Path(storage_cfg.get("per_university_json_dir", "./output/universities_json"))
        base.mkdir(parents=True, exist_ok=True)
        target = base / f"{key}.json"
        row = {
            "id": (payload.record or {}).get("_id") or f"{key}:{self.run_id}",
            "university_key": key,
            "run_id": self.run_id,
            "record": payload.record or {},
            "evidence": payload.evidence or {},
            "coverage": payload.coverage or {},
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=str(base)) as tf:
            tf.write(json.dumps(row, ensure_ascii=False, indent=2))
            tmp_name = tf.name
        Path(tmp_name).replace(target)

    def _write_to_local_json(self, key: str, payload: AgentPayload) -> None:
        storage_cfg = self.config.get("storage", {})
        json_path = Path(storage_cfg.get("json_path", "./output/university_data.json"))
        write_mode = storage_cfg.get("write_mode", "upsert")
        json_path.parent.mkdir(parents=True, exist_ok=True)

        record = payload.record or {}
        coverage = payload.coverage or {}
        evidence = payload.evidence or {}
        row_id = record.get("_id") or f"{key}:{self.run_id}"

        row = {
            "id": row_id,
            "university_key": key,
            "run_id": self.run_id,
            "record": record,
            "evidence": evidence,
            "coverage": coverage,
            "quality_gate_passed": bool(coverage.get("quality_gate_passed", False)),
            "completeness_score": float(coverage.get("completeness_score", 0.0) or 0.0),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        if json_path.exists():
            try:
                existing = json.loads(json_path.read_text(encoding="utf-8"))
                rows = existing if isinstance(existing, list) else []
            except Exception:
                rows = []
        else:
            rows = []

        index = {item.get("id"): i for i, item in enumerate(rows) if isinstance(item, dict)}
        if row_id in index:
            if write_mode != "insert_only":
                rows[index[row_id]] = row
        else:
            rows.append(row)

        serialized = json.dumps(rows, ensure_ascii=False, indent=2)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=str(json_path.parent)) as tf:
            tf.write(serialized)
            tmp_name = tf.name
        Path(tmp_name).replace(json_path)

    def _write_to_sqlite(self, key: str, payload: AgentPayload) -> None:
        storage_cfg = self.config.get("storage", {})
        db_path = Path(storage_cfg.get("sqlite_path", "./output/university_data.db"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        table = storage_cfg.get("table", "universities")
        write_mode = storage_cfg.get("write_mode", "upsert")

        record = payload.record or {}
        coverage = payload.coverage or {}
        evidence = payload.evidence or {}

        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    id TEXT PRIMARY KEY,
                    university_key TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    coverage_json TEXT NOT NULL,
                    quality_gate_passed INTEGER NOT NULL,
                    completeness_score REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            payload_row = (
                record.get("_id") or f"{key}:{self.run_id}",
                key,
                self.run_id,
                json.dumps(record, ensure_ascii=False),
                json.dumps(evidence, ensure_ascii=False),
                json.dumps(coverage, ensure_ascii=False),
                1 if coverage.get("quality_gate_passed", False) else 0,
                float(coverage.get("completeness_score", 0.0) or 0.0),
                datetime.now(timezone.utc).isoformat(),
            )

            if write_mode == "insert_only":
                conn.execute(
                    f"""
                    INSERT OR IGNORE INTO {table}
                    (id, university_key, run_id, record_json, evidence_json, coverage_json, quality_gate_passed, completeness_score, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    payload_row,
                )
            else:
                conn.execute(
                    f"""
                    INSERT INTO {table}
                    (id, university_key, run_id, record_json, evidence_json, coverage_json, quality_gate_passed, completeness_score, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        university_key=excluded.university_key,
                        run_id=excluded.run_id,
                        record_json=excluded.record_json,
                        evidence_json=excluded.evidence_json,
                        coverage_json=excluded.coverage_json,
                        quality_gate_passed=excluded.quality_gate_passed,
                        completeness_score=excluded.completeness_score,
                        updated_at=excluded.updated_at
                    """,
                    payload_row,
                )


def load_config(path: str = "pipeline_config.yaml") -> dict:
    # Ensure .env variables are available before config resolution/model routing.
    load_dotenv(override=False)

    def _resolve_env(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: _resolve_env(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_resolve_env(v) for v in value]
        if isinstance(value, str):
            match = re.fullmatch(r"\$\{([A-Z0-9_]+)\}", value.strip())
            if match:
                return os.getenv(match.group(1), "")
        return value

    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    config = _resolve_env(config)

    # Build effective model routing from live Groq model availability.
    try:
        from model_router import GroqModelRouter

        api_key = config.get("translation", {}).get("api_key") or os.getenv("GROQ_API_KEY", "")
        router = GroqModelRouter(api_key=api_key)
        config["llm_routing_effective"] = router.build_runtime_routing(config.get("llm_routing", {}))
    except Exception as exc:  # pragma: no cover
        logger.warning(f"Unable to build runtime model routing: {exc}")
        config.setdefault("llm_routing_effective", config.get("llm_routing", {}))

    return config
