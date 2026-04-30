"""
HTML Semantic Parser
Converts raw HTML into a structured PageSection tree and named entity map.

Pipeline:
  HTML → BeautifulSoup DOM → Heading tree → Section objects → Entity extraction

Handles:
  - Standard heading hierarchies (h1–h6)
  - Table extraction and normalization
  - List item capture
  - Program card patterns (div-based, card-based layouts)
  - Fee tables, date tables, admission tables
  - Definition lists (dt/dd) — common in Oxford, UCT
"""

from __future__ import annotations
import re
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)
from bs4 import BeautifulSoup, Tag


# ─────────────────────────────────────────────
#  Section Tree Builder
# ─────────────────────────────────────────────

class HTMLSectionParser:
    """
    Parses HTML into a hierarchical section tree.
    Structure: title → h1/h2/h3 → paragraphs/lists/tables
    """

    HEADING_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6"]

    # Noise patterns to strip before processing
    NOISE_SELECTORS = [
        "nav", "header", "footer", ".nav", ".header", ".footer",
        ".cookie-banner", ".gdpr", ".breadcrumb", "#menu",
        ".skip-link", "script", "style", "noscript", ".advertisement",
    ]

    def parse(self, html: str, base_url: str = "") -> dict:
        """
        Parse HTML into structured output.
        Returns: {title, meta, section_tree, tables, links, raw_text}
        """
        soup = BeautifulSoup(html or "", "lxml")
        for selector in self.NOISE_SELECTORS:
            for node in soup.select(selector):
                node.decompose()
        return {
            "title": self._extract_title(html),
            "meta_description": self._extract_meta(html, "description"),
            "meta_keywords": self._extract_meta(html, "keywords"),
            "og_title": self._extract_meta(html, "og:title"),
            "canonical_url": self._extract_canonical(html),
            "section_tree": self._build_section_tree_from_soup(soup),
            "all_tables": self._extract_tables_from_soup(soup),
            "all_lists": self._extract_lists_from_soup(soup),
            "program_cards": self._extract_program_cards_from_soup(soup, base_url),
            "definition_lists": self._extract_definition_lists_from_soup(soup),
            "links": [a.get("href") for a in soup.find_all("a", href=True)],
            "raw_text": soup.get_text(" ", strip=True),
        }

    def _mock_parse(self, html: str, base_url: str) -> dict:
        """Structural placeholder showing exact output shape."""
        return {
            "title": self._extract_title(html),
            "meta_description": self._extract_meta(html, "description"),
            "meta_keywords": self._extract_meta(html, "keywords"),
            "og_title": self._extract_meta(html, "og:title"),
            "canonical_url": self._extract_canonical(html),
            "section_tree": self._build_section_tree_from_html(html),
            "all_tables": self._extract_tables(html),
            "all_lists": self._extract_lists(html),
            "program_cards": self._extract_program_cards(html),
            "definition_lists": self._extract_definition_lists(html),
            "links": [],
            "raw_text": re.sub(r"<[^>]+>", " ", html),
        }

    def _build_section_tree_from_soup(self, soup: BeautifulSoup) -> list[dict]:
        """
        Build heading-based section tree.

        In production with BeautifulSoup:

        sections = []
        stack = []  # [(level, section_dict)]

        for element in soup.body.descendants:
            if isinstance(element, Tag):
                if element.name in self.HEADING_TAGS:
                    level = int(element.name[1])
                    section = {
                        "level": level,
                        "title": element.get_text(strip=True),
                        "paragraphs": [],
                        "tables": [],
                        "lists": [],
                        "children": [],
                    }
                    # Pop stack to find parent
                    while stack and stack[-1][0] >= level:
                        stack.pop()
                    if stack:
                        stack[-1][1]["children"].append(section)
                    else:
                        sections.append(section)
                    stack.append((level, section))

                elif element.name == "p" and stack:
                    text = element.get_text(strip=True)
                    if len(text) > 20:  # Filter noise
                        stack[-1][1]["paragraphs"].append(text)

                elif element.name in ("ul", "ol") and stack:
                    items = [li.get_text(strip=True) for li in element.find_all("li")]
                    stack[-1][1]["lists"].extend(items)

                elif element.name == "table" and stack:
                    table = self._parse_table_element(element)
                    if table:
                        stack[-1][1]["tables"].append(table)

        return sections
        """
        body = soup.body or soup
        sections = []
        stack: list[tuple[int, dict]] = []

        for element in body.descendants:
            if not isinstance(element, Tag):
                continue
            tag_name = element.name.lower()
            if tag_name in self.HEADING_TAGS:
                level = int(tag_name[1])
                title = element.get_text(" ", strip=True)
                if not title:
                    continue
                section = {"level": level, "title": title, "paragraphs": [], "tables": [], "lists": [], "children": []}
                while stack and stack[-1][0] >= level:
                    stack.pop()
                if stack:
                    stack[-1][1]["children"].append(section)
                else:
                    sections.append(section)
                stack.append((level, section))
            elif tag_name == "p" and stack:
                text = element.get_text(" ", strip=True)
                if len(text) > 20:
                    stack[-1][1]["paragraphs"].append(text)
            elif tag_name in ("ul", "ol") and stack:
                items = [li.get_text(" ", strip=True) for li in element.find_all("li")]
                stack[-1][1]["lists"].extend([i for i in items if i])
            elif tag_name == "table" and stack:
                table = self._parse_table_element(element)
                if table:
                    stack[-1][1]["tables"].append(table)

        return sections

    def _parse_table_element(self, table_element: Tag) -> Optional[dict]:
        """
        Parse a <table> element into {headers, rows} structure.

        In production with BeautifulSoup:
        headers = []
        rows = []

        # Try thead first for headers
        thead = table_element.find("thead")
        if thead:
            headers = [th.get_text(strip=True) for th in thead.find_all(["th", "td"])]
        else:
            # First row as header fallback
            first_row = table_element.find("tr")
            if first_row:
                headers = [cell.get_text(strip=True) for cell in first_row.find_all(["th", "td"])]

        # Body rows
        tbody = table_element.find("tbody") or table_element
        for tr in tbody.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
            if cells and cells != headers:
                rows.append(cells)

        if not headers and not rows:
            return None

        return {"headers": headers, "rows": rows, "row_count": len(rows)}
        """
        headers = []
        rows = []
        thead = table_element.find("thead")
        if thead:
            first_row = thead.find("tr")
            if first_row:
                headers = [cell.get_text(" ", strip=True) for cell in first_row.find_all(["th", "td"])]
        if not headers:
            first_row = table_element.find("tr")
            if first_row:
                headers = [cell.get_text(" ", strip=True) for cell in first_row.find_all(["th", "td"])]

        tbody = table_element.find("tbody") or table_element
        for tr in tbody.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["td", "th"])]
            if cells and cells != headers:
                rows.append(cells)

        if not headers and not rows:
            return None
        return {"headers": headers, "rows": rows, "row_count": len(rows)}

    def _extract_tables_from_soup(self, soup: BeautifulSoup) -> list[dict]:
        tables = []
        for table in soup.find_all("table"):
            parsed = self._parse_table_element(table)
            if parsed:
                tables.append(parsed)
        return tables

    def _extract_lists_from_soup(self, soup: BeautifulSoup) -> list[list[str]]:
        lists = []
        for lst in soup.find_all(["ul", "ol"]):
            items = [li.get_text(" ", strip=True) for li in lst.find_all("li")]
            if items:
                lists.append(items)
        return lists

    def _extract_program_cards_from_soup(self, soup: BeautifulSoup, base_url: str) -> list[dict]:
        """
        Extract program cards from div/article-based layouts.
        Common patterns: .program-card, .course-item, article.course, [data-program]

        In production:
        cards = []
        CARD_SELECTORS = [
            ".program-card", ".course-card", ".programme-item",
            "article.program", "[data-program-id]", ".study-program",
            ".degree-program", ".course-listing-item",
        ]
        for selector in CARD_SELECTORS:
            elements = soup.select(selector)
            for el in elements:
                card = {
                    "title": el.get_text("h2, h3, .title, .name", strip=True),
                    "description": el.get_text(".description, p", strip=True),
                    "url": el.find("a", href=True)["href"] if el.find("a", href=True) else None,
                    "metadata": {
                        attr: el.get(attr)
                        for attr in el.attrs
                        if attr.startswith("data-")
                    },
                }
                cards.append(card)
        return cards
        """
        cards = []
        card_selectors = [
            ".program-card", ".course-card", ".programme-item",
            "article.program", "[data-program-id]", ".study-program",
            ".degree-program", ".course-listing-item",
        ]
        seen = set()
        for selector in card_selectors:
            for el in soup.select(selector):
                title_node = el.select_one("h1, h2, h3, .title, .name")
                desc_node = el.select_one(".description, p")
                link_node = el.find("a", href=True)
                title = title_node.get_text(" ", strip=True) if title_node else ""
                if not title:
                    continue
                key = (title.lower(), link_node.get("href") if link_node else None)
                if key in seen:
                    continue
                seen.add(key)
                cards.append(
                    {
                        "title": title,
                        "description": desc_node.get_text(" ", strip=True) if desc_node else "",
                        "url": link_node.get("href") if link_node else None,
                        "metadata": {k: v for k, v in el.attrs.items() if str(k).startswith("data-")},
                    }
                )
        return cards

    def _extract_definition_lists_from_soup(self, soup: BeautifulSoup) -> list[dict]:
        """
        Extract <dl><dt>key</dt><dd>value</dd></dl> structures.
        Common in Oxford (subject requirements), UCT (programme details).
        Returns list of {key: value} dicts.

        In production:
        dls = []
        for dl in soup.find_all("dl"):
            kv = {}
            for dt in dl.find_all("dt"):
                dd = dt.find_next_sibling("dd")
                if dd:
                    kv[dt.get_text(strip=True)] = dd.get_text(strip=True)
            if kv:
                dls.append(kv)
        return dls
        """
        dls = []
        for dl in soup.find_all("dl"):
            kv = {}
            for dt in dl.find_all("dt"):
                dd = dt.find_next_sibling("dd")
                if dd:
                    key = dt.get_text(" ", strip=True)
                    val = dd.get_text(" ", strip=True)
                    if key and val:
                        kv[key] = val
            if kv:
                dls.append(kv)
        return dls

    def _extract_title(self, html: str) -> str:
        m = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
        return m.group(1).strip() if m else ""

    def _extract_meta(self, html: str, name: str) -> str:
        pattern = rf'<meta[^>]+(?:name|property)=["\'](?:{re.escape(name)})["\'][^>]+content=["\']([^"\']+)["\']'
        m = re.search(pattern, html, re.IGNORECASE)
        return m.group(1).strip() if m else ""

    def _extract_canonical(self, html: str) -> str:
        m = re.search(r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\']([^"\']+)["\']', html, re.IGNORECASE)
        return m.group(1).strip() if m else ""


# ─────────────────────────────────────────────
#  Named Entity Extractor
# ─────────────────────────────────────────────

class EntityExtractor:
    """
    Extracts named entities from text and section trees.
    Produces typed entities that feed into schema_candidates.
    """

    # Fee patterns by currency context
    FEE_PATTERNS = {
        "USD": [
            r"\$\s*[\d,]+(?:\.\d+)?(?:\s*(?:per year|per annum|annually|/year|p\.a\.))?",
            r"USD\s*[\d,]+(?:\.\d+)?",
        ],
        "GBP": [r"£\s*[\d,]+(?:\.\d+)?(?:\s*per year)?", r"GBP\s*[\d,]+"],
        "EUR": [r"€\s*[\d,]+(?:\.\d+)?", r"EUR\s*[\d,]+"],
        "JPY": [r"¥\s*[\d,]+", r"JPY\s*[\d,]+", r"[\d,]+\s*円"],
        "INR": [r"₹\s*[\d,]+(?:\.\d+)?", r"INR\s*[\d,]+", r"Rs\.?\s*[\d,]+"],
        "IDR": [r"Rp\.?\s*[\d,]+", r"IDR\s*[\d,]+"],
        "ZAR": [r"R\s*[\d,]+(?:\.\d+)?", r"ZAR\s*[\d,]+"],
        "SGD": [r"S\$\s*[\d,]+(?:\.\d+)?", r"SGD\s*[\d,]+"],
    }

    # Date patterns
    DATE_PATTERNS = [
        r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b",
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b",
        r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b",
        r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b",
    ]

    # Duration patterns
    DURATION_PATTERNS = [
        r"(\d+(?:\.\d+)?)\s+(?:year|years)",
        r"(\d+)\s+(?:semester|semesters|term|terms)",
        r"(\d+)\s+(?:credit hours|credits|ECTS)",
    ]

    # Requirement patterns
    REQUIREMENT_KEYWORDS = {
        "ielts": r"IELTS\s*(?:score\s+of\s+)?(\d+(?:\.\d+)?)",
        "toefl": r"TOEFL\s*(?:iBT\s+)?(\d+)",
        "gre": r"GRE\s*(?:score\s+of\s+)?(\d+)",
        "gmat": r"GMAT\s*(?:score\s+of\s+)?(\d+)",
        "gate": r"GATE\s*(?:score\s+of\s+)?(\d+)?",
        "cgpa": r"CGPA\s*(?:of\s+)?(\d+(?:\.\d+)?)\s*/\s*10",
    }

    def extract(self, text: str, currency_hint: str = "USD") -> dict:
        """
        Extract all typed entities from text.
        Returns: {fees, dates, durations, requirements, program_names, rankings}
        """
        return {
            "fees": self._extract_fees(text, currency_hint),
            "dates": self._extract_dates(text),
            "durations": self._extract_durations(text),
            "requirements": self._extract_requirements(text),
            "intakes": self._extract_intakes(text),
            "program_names": self._extract_program_names(text),
        }

    def _extract_fees(self, text: str, currency: str = "USD") -> list[dict]:
        fees = []
        patterns = self.FEE_PATTERNS.get(currency, []) + self.FEE_PATTERNS.get("USD", [])
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                raw = match.group(0)
                amount_match = re.search(r"[\d,]+(?:\.\d+)?", raw)
                if not amount_match:
                    continue
                numeric = re.sub(r"[^\d.]", "", amount_match.group(0).replace(",", ""))
                if not numeric:
                    continue
                try:
                    amount = float(numeric)
                except ValueError:
                    continue
                context = text[max(0, match.start()-60):match.end()+60].strip()
                fees.append({
                    "raw": raw,
                    "amount": amount,
                    "currency_hint": currency,
                    "context": context,
                    "is_per_year": bool(re.search(r"per year|per annum|annually|/year", context, re.IGNORECASE)),
                })
        return fees

    def _extract_dates(self, text: str) -> list[dict]:
        dates = []
        MONTHS = {
            "january": 1, "february": 2, "march": 3, "april": 4,
            "may": 5, "june": 6, "july": 7, "august": 8,
            "september": 9, "october": 10, "november": 11, "december": 12,
        }
        for pattern in self.DATE_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = text[max(0, match.start()-40):match.end()+40]
                dates.append({
                    "raw": match.group(0),
                    "context": context.strip(),
                })
        return dates

    def _extract_durations(self, text: str) -> list[dict]:
        durations = []
        for pattern in self.DURATION_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                durations.append({
                    "raw": match.group(0),
                    "value": float(match.group(1)),
                    "unit": re.search(r"(year|semester|credit|ECTS)", match.group(0), re.IGNORECASE).group(1).lower(),
                })
        return durations

    def _extract_requirements(self, text: str) -> dict:
        reqs = {}
        for req_name, pattern in self.REQUIREMENT_KEYWORDS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    reqs[req_name] = float(match.group(1)) if match.group(1) else True
                except (IndexError, ValueError):
                    reqs[req_name] = True
        return reqs

    def _extract_intakes(self, text: str) -> list[str]:
        """Detect intake seasons from text."""
        intakes = set()
        if re.search(r"\b(fall|autumn|september|august)\b", text, re.IGNORECASE):
            intakes.add("fall")
        if re.search(r"\b(spring|january|february)\b", text, re.IGNORECASE):
            intakes.add("spring")
        if re.search(r"\bsummer\b", text, re.IGNORECASE):
            intakes.add("summer")
        if re.search(r"\bwinter\b", text, re.IGNORECASE):
            intakes.add("winter")
        return sorted(intakes)

    def _extract_program_names(self, text: str) -> list[str]:
        """
        Extract likely program names from text.
        Heuristic: lines starting with degree keywords followed by "in" or "of".
        """
        DEGREE_PREFIXES = [
            r"Bachelor(?:s)?(?: of| in| Science| Arts)?",
            r"Master(?:s)?(?: of| in| Science| Arts)?",
            r"Doctor(?:ate)?(?: of| in)?",
            r"Ph\.?D\.? (?:in|of)",
            r"B\.?(?:Sc|Tech|Eng|A|Com)\.? (?:in|of)?",
            r"M\.?(?:Sc|Tech|Eng|A|Com|Phil)\.? (?:in|of)?",
            r"Diploma (?:in|of)",
            r"Certificate (?:in|of)",
            r"Sarjana",        # Indonesian undergraduate
            r"Magister",       # Indonesian master
            r"Kandidát",       # Some European systems
        ]
        names = []
        combined = "|".join(f"(?:{p})" for p in DEGREE_PREFIXES)
        for match in re.finditer(rf"({combined})\s+([A-Z][^.!?\n]{{5,60}})", text):
            names.append(match.group(0).strip())
        return list(dict.fromkeys(names))  # Deduplicate preserving order
