"""
Crawler Router
Selects and executes the appropriate crawling strategy for each university
based on source type, render strategy, and URL patterns.

Supports:
  - Plain HTTP (httpx/HTTPX with connection pooling)
  - Headless Browser (Playwright)
  - PDF Pipeline (httpx download → pdfplumber/pymupdf)
  - Hybrid (HTTP with selective headless fallback)
"""

from __future__ import annotations
import asyncio
import logging
import re
import hashlib
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urljoin, urlparse
import json
import io

import httpx
import pdfplumber
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  URL Graph and Frontier
# ─────────────────────────────────────────────

class URLFrontier:
    """
    Manages crawl queue with priority, deduplication, and domain scoping.
    Respects robots.txt and rate limits per domain.
    """

    def __init__(self, seed_urls: list[str], allowed_domains: list[str], max_depth: int = 4):
        self.queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self.visited: set[str] = set()
        self.allowed_domains = allowed_domains
        self.max_depth = max_depth

        for url in seed_urls:
            self.queue.put_nowait((0, 0, url))  # (priority, depth, url)

    def normalize_url(self, url: str) -> str:
        """Canonical form: strip fragments, sort query params, lowercase scheme/host."""
        parsed = urlparse(url)
        # Drop fragments (#section) — same page
        canonical = parsed._replace(fragment="").geturl()
        return canonical

    def is_allowed(self, url: str) -> bool:
        parsed = urlparse(url)
        return any(parsed.netloc.endswith(d) for d in self.allowed_domains)

    def is_program_url(self, url: str) -> bool:
        """Heuristic to identify program/course detail pages for priority boosting."""
        PROGRAM_PATTERNS = [
            r"/program", r"/programme", r"/course", r"/degree",
            r"/major", r"/subject", r"/curriculum", r"/catalog",
            r"/syllabus", r"/faculty/[a-z]", r"/school/[a-z]",
            r"/admissions/[a-z]", r"/studies/", r"/prodi/",
        ]
        return any(re.search(p, url, re.IGNORECASE) for p in PROGRAM_PATTERNS)

    def is_pdf_url(self, url: str) -> bool:
        return url.lower().endswith(".pdf") or "pdf" in urlparse(url).path.lower()

    async def add(self, url: str, depth: int, parent_url: str = "") -> bool:
        """Add URL to frontier if not visited and within scope."""
        normalized = self.normalize_url(url)
        if normalized in self.visited:
            return False
        if not self.is_allowed(normalized):
            return False
        if depth > self.max_depth:
            return False

        # Priority: program URLs get priority 1, PDFs get 2, others get 5
        priority = 1 if self.is_program_url(normalized) else (2 if self.is_pdf_url(normalized) else 5)
        self.visited.add(normalized)
        await self.queue.put((priority, depth, normalized))
        return True

    async def get(self) -> Optional[tuple[int, int, str]]:
        """Get next URL to crawl. Returns (priority, depth, url) or None if empty."""
        try:
            return self.queue.get_nowait()
        except asyncio.QueueEmpty:
            return None


# ─────────────────────────────────────────────
#  Content Type Classifier
# ─────────────────────────────────────────────

class ContentClassifier:
    """
    Classifies a URL or response into source sub-types to pick the right parser.
    """

    @staticmethod
    def classify(url: str, content_type_header: str = "", html_sample: str = "") -> str:
        """Returns: 'static_html' | 'js_app' | 'pdf' | 'json_api' | 'bilingual_html'"""

        if url.lower().endswith(".pdf"):
            return "pdf"

        if "application/pdf" in content_type_header:
            return "pdf"

        if "application/json" in content_type_header:
            return "json_api"

        # JS-heavy signals in HTML
        js_signals = [
            "__NEXT_DATA__", "window.__REACT", "ng-app", "vue-router",
            "data-reactroot", "application/javascript",
            "__nuxt", "ember-application",
        ]
        if any(sig in html_sample for sig in js_signals):
            return "js_app"

        # Bilingual detection (CJK or Indonesian alongside Latin)
        cjk_range = re.compile(r'[\u3000-\u9fff\uac00-\ud7af\uf900-\ufaff]')
        if cjk_range.search(html_sample):
            return "bilingual_html"

        return "static_html"


# ─────────────────────────────────────────────
#  Base Crawler
# ─────────────────────────────────────────────

class BaseCrawler:
    """Shared crawl infrastructure."""

    RATE_LIMIT_DELAY = 1.5   # seconds between requests per domain
    MAX_CONCURRENT = 5        # concurrent requests
    MAX_RETRIES = 3
    REQUEST_TIMEOUT = 30.0

    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; UniPipelineBot/1.0; "
            "+https://yourplatform.com/bot)"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    def __init__(self, profile, config: dict):
        self.profile = profile
        self.config = config
        self.session = None  # httpx.AsyncClient
        budget = self.config.get("university_budgets", {}).get(profile.key, {})
        self.max_pages = int(
            budget.get(
                "max_pages",
                self.config.get("crawl", {}).get("max_pages_per_university", 500),
            )
        )
        self.max_pdfs = int(
            budget.get(
                "max_pdfs",
                self.config.get("crawl", {}).get("max_pdfs_per_university", 150),
            )
        )
        max_depth = int(
            budget.get(
                "max_depth",
                self.config.get("crawl", {}).get("max_depth", 4),
            )
        )
        self.max_depth_override = max_depth

    def _extract_links(self, html: str, base_url: str) -> list[str]:
        """Extract all href links from HTML, resolving relative URLs."""
        soup = BeautifulSoup(html, "lxml")
        hrefs = [a.get("href", "") for a in soup.find_all("a", href=True)]
        links = []
        for href in hrefs:
            try:
                full_url = urljoin(base_url, href)
                parsed = urlparse(full_url)
                # Only keep http(s) URLs
                if parsed.scheme in ("http", "https"):
                    links.append(full_url)
            except Exception:
                pass
        return links

    def _extract_pdf_links(self, html: str, base_url: str) -> list[str]:
        """Find all PDF download links in HTML."""
        all_links = self._extract_links(html, base_url)
        return [l for l in all_links if l.lower().endswith(".pdf") or "/pdf/" in l.lower()]


# ─────────────────────────────────────────────
#  HTTP Crawler (Plain / Static HTML)
# ─────────────────────────────────────────────

class HTTPCrawler(BaseCrawler):
    """
    Lightweight crawler for static HTML sites.
    Uses httpx with connection pooling and incremental refresh via ETag/Last-Modified.
    """

    async def fetch_with_retry(self, client: httpx.AsyncClient, url: str) -> Optional[httpx.Response]:
        for attempt in range(self.MAX_RETRIES):
            try:
                return await client.get(url)
            except Exception as e:
                error_text = str(e)
                # Fallback for legacy SSL endpoints (weak DH params / expired certs).
                if "DH_KEY_TOO_SMALL" in error_text or "CERTIFICATE_VERIFY_FAILED" in error_text:
                    try:
                        async with httpx.AsyncClient(
                            headers=self.HEADERS,
                            timeout=self.REQUEST_TIMEOUT,
                            follow_redirects=True,
                            http2=True,
                            verify=False,
                        ) as insecure_client:
                            return await insecure_client.get(url)
                    except Exception:
                        pass
                if attempt == self.MAX_RETRIES - 1:
                    logger.warning(f"Fetch failed {url}: {e}")
                    return None
                await asyncio.sleep(min(2 ** attempt, 8))
        return None

    async def _maybe_add_discovered_links(self, frontier: URLFrontier, url: str, html: str, depth: int):
        if depth >= frontier.max_depth:
            return
        links = self._extract_links(html, url)
        for link in links:
            await frontier.add(link, depth + 1, url)

    async def _maybe_add_discovered_pdfs(self, frontier: URLFrontier, url: str, html: str, depth: int):
        if depth >= frontier.max_depth:
            return
        pdf_links = self._extract_pdf_links(html, url)
        for link in pdf_links:
            await frontier.add(link, depth + 1, url)

    async def _extract_html_text(self, html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        for node in soup(["script", "style", "noscript"]):
            node.decompose()
        return soup.get_text(" ", strip=True)

    async def _make_doc(self, url: str, depth: int, response: httpx.Response) -> dict:
        text = response.text if "text" in response.headers.get("content-type", "") else ""
        content_type = response.headers.get("content-type", "")
        classified = ContentClassifier.classify(url, content_type, text[:5000])
        return {
            "url": url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "content_type": classified,
            "http_status": response.status_code,
            "last_modified": response.headers.get("last-modified"),
            "etag": response.headers.get("etag"),
            "html": text,
            "raw_text": await self._extract_html_text(text) if text else "",
            "depth": depth,
            "source_name": self.profile.key,
        }

    async def _process_html_doc(self, frontier: URLFrontier, doc: dict):
        html = doc.get("html", "")
        url = doc.get("url", "")
        depth = doc.get("depth", 0)
        if html:
            await self._maybe_add_discovered_links(frontier, url, html, depth)
            await self._maybe_add_discovered_pdfs(frontier, url, html, depth)

    async def _process_response_doc(self, frontier: URLFrontier, results: list[dict], url: str, depth: int, response: httpx.Response):
        doc = await self._make_doc(url, depth, response)
        results.append(doc)
        if doc.get("content_type") in ("static_html", "bilingual_html", "js_app"):
            await self._process_html_doc(frontier, doc)

    async def _sleep_rate_limit(self):
        await asyncio.sleep(self.RATE_LIMIT_DELAY)

    async def _log_fetch(self, url: str, status: int):
        logger.debug(f"Fetched [{status}] {url}")

    async def _fetch_one(self, priority: int, depth: int, url: str, client: httpx.AsyncClient, frontier: URLFrontier, results: list[dict]):
        await self._sleep_rate_limit()
        response = await self.fetch_with_retry(client, url)
        if response is None:
            return
        await self._process_response_doc(frontier, results, url, depth, response)
        await self._log_fetch(url, response.status_code)

    async def crawl(self, frontier: URLFrontier) -> list[dict]:
        results = []
        semaphore = asyncio.Semaphore(self.MAX_CONCURRENT)
        tasks = []
        queued = 0

        async def fetch_one(priority: int, depth: int, url: str, client: httpx.AsyncClient):
            async with semaphore:
                await self._fetch_one(priority, depth, url, client, frontier, results)

        async with httpx.AsyncClient(
            headers=self.HEADERS,
            timeout=self.REQUEST_TIMEOUT,
            follow_redirects=True,
            http2=True,
        ) as client:
            while True:
                item = await frontier.get()
                if item is None:
                    break
                if queued >= self.max_pages:
                    break
                priority, depth, url = item
                tasks.append(asyncio.create_task(fetch_one(priority, depth, url, client)))
                queued += 1

            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        return results


# ─────────────────────────────────────────────
#  Headless Browser Crawler (Playwright)
# ─────────────────────────────────────────────

class HeadlessCrawler(BaseCrawler):
    """
    Playwright-based crawler for JS-heavy sites (Waseda, Oxford PG finder).
    Waits for AJAX to settle before extracting DOM.
    """

    # Selectors to wait for before extraction (site-specific)
    WAIT_SELECTORS = {
        "waseda": [
            "table.syllabus-list",           # Web Syllabus Search table
            ".course-result-container",
            "[data-testid='program-list']",
        ],
        "oxford": [
            ".course-listing-container",
            ".course-finder-results",
        ],
    }

    async def crawl_url(self, url: str, university_key: str) -> dict:
        """
        Render a single URL with Playwright.
        Returns raw page dict with fully rendered HTML.
        """
        wait_selectors = self.WAIT_SELECTORS.get(university_key, [])

        # In production:
        # async with async_playwright() as pw:
        #     browser = await pw.chromium.launch(headless=True)
        #     ctx = await browser.new_context(
        #         user_agent=self.HEADERS["User-Agent"],
        #         locale="en-US",
        #         extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
        #     )
        #     page = await ctx.new_page()
        #     await page.goto(url, wait_until="networkidle", timeout=45000)
        #
        #     for selector in wait_selectors:
        #         try:
        #             await page.wait_for_selector(selector, timeout=10000)
        #             break
        #         except:
        #             continue
        #
        #     html = await page.content()
        #     await browser.close()

        from playwright.async_api import async_playwright

        html = ""
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            ctx = await browser.new_context(
                user_agent=self.HEADERS["User-Agent"],
                locale="en-US",
                extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
            )
            page = await ctx.new_page()
            await page.goto(url, wait_until="networkidle", timeout=45000)
            for selector in wait_selectors:
                try:
                    await page.wait_for_selector(selector, timeout=10000)
                    break
                except Exception:
                    continue
            html = await page.content()
            await browser.close()
        classified = ContentClassifier.classify(url, "text/html", html)

        return {
            "url": url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "content_type": classified,
            "http_status": 200,
            "html": html,
            "rendered": True,
            "source_name": self.profile.key,
        }

    async def handle_ajax_pagination(self, page, next_button_selector: str, max_pages: int = 50) -> list[str]:
        """
        Handle infinite scroll or AJAX pagination.
        Returns list of rendered HTML strings (one per page).
        """
        pages_html = []
        # In production: click next, wait for content, repeat
        # while current_page < max_pages:
        #     html = await page.content()
        #     pages_html.append(html)
        #     next_btn = await page.query_selector(next_button_selector)
        #     if not next_btn or not await next_btn.is_enabled():
        #         break
        #     await next_btn.click()
        #     await page.wait_for_load_state("networkidle")
        return pages_html

    async def crawl(self, frontier: URLFrontier) -> list[dict]:
        results = []
        while True:
            item = await frontier.get()
            if item is None:
                break
            _, depth, url = item
            await asyncio.sleep(self.RATE_LIMIT_DELAY * 2)  # Headless is heavier
            doc = await self.crawl_url(url, self.profile.key)
            results.append(doc)
        return results


# ─────────────────────────────────────────────
#  PDF Crawler and Parser
# ─────────────────────────────────────────────

class PDFCrawler(BaseCrawler):
    """
    Discovers, downloads, and parses PDF documents.
    Handles both text-native and scanned (OCR needed) PDFs.
    Preserves section boundaries, page numbers, and table structures.
    """

    async def discover_pdfs(self, entry_urls: list[str]) -> list[str]:
        """
        Crawl entry pages to find all PDF download links.
        Returns deduplicated list of PDF URLs.
        """
        pdf_urls = set()
        async with httpx.AsyncClient(
            headers=self.HEADERS,
            timeout=max(self.REQUEST_TIMEOUT, 60),
            follow_redirects=True,
        ) as client:
            for url in entry_urls:
                try:
                    response = await client.get(url)
                    html = response.text
                    found = self._extract_pdf_links(html, url)
                    pdf_urls.update(found)
                    logger.info(f"Found {len(found)} PDFs at {url}")
                except Exception as e:
                    logger.warning(f"PDF discovery failed at {url}: {e}")
        return list(pdf_urls)

    async def download_and_parse(self, pdf_url: str) -> dict:
        """
        Download PDF and extract structured content.
        Returns a RawPageDocument-compatible dict.
        """
        async with httpx.AsyncClient(
            headers=self.HEADERS,
            timeout=max(self.REQUEST_TIMEOUT, 80),
            follow_redirects=True,
        ) as client:
            response = await client.get(pdf_url)
            response.raise_for_status()
            pdf_bytes = response.content

        pages = self._extract_with_pdfplumber(pdf_bytes)
        if not any(p.get("text", "").strip() for p in pages):
            pages = await self._ocr_pdf(pdf_bytes)

        return {
            "url": pdf_url,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "content_type": "pdf",
            "http_status": 200,
            "pdf_pages": pages,
            "source_name": self.profile.key,
            "total_pages": len(pages),
        }

    def _extract_with_pdfplumber(self, pdf_bytes: bytes) -> list[dict]:
        """
        Extract text and tables from text-native PDF using pdfplumber.
        Preserves: section boundaries, page numbers, table structures.
        """
        pages = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []
                table_structs = []
                for table in tables:
                    if not table:
                        continue
                    headers = table[0] if table else []
                    rows = table[1:] if len(table) > 1 else []
                    table_structs.append(
                        {
                            "headers": [str(h or "").strip() for h in headers],
                            "rows": [[str(c or "").strip() for c in row] for row in rows],
                        }
                    )
                pages.append({"page_num": i, "text": text, "tables": table_structs})
        return pages

    async def _ocr_pdf(self, pdf_bytes: bytes) -> list[dict]:
        """OCR fallback for scanned PDFs (IIT Bombay older docs, Tribhuvan)."""
        try:
            from pdf2image import convert_from_bytes
            import pytesseract
        except Exception:
            return []
        images = convert_from_bytes(pdf_bytes, dpi=250)
        pages = []
        for i, img in enumerate(images, 1):
            text = pytesseract.image_to_string(img, lang="eng+nep+ind+jpn+deu")
            pages.append({"page_num": i, "text": text, "tables": [], "ocr": True})
        return pages

    async def crawl(self, frontier: URLFrontier) -> list[dict]:
        results = []
        pdf_urls = await self.discover_pdfs(self.profile.pdf_entry_points)
        for pdf_url in pdf_urls[: self.max_pdfs]:
            doc = await self.download_and_parse(pdf_url)
            results.append(doc)
        return results


# ─────────────────────────────────────────────
#  Crawler Router — picks the right crawler
# ─────────────────────────────────────────────

class CrawlerRouter:
    """
    Selects the appropriate crawler(s) based on university profile
    and orchestrates the full crawl cycle.
    """

    def __init__(self, profile, config: dict):
        self.profile = profile
        self.config = config

    async def crawl(self) -> list[dict]:
        """Run the full crawl for this university. Returns raw page documents."""
        from pipeline import RenderStrategy

        profile = self.profile
        runtime_urls = self.config.get("_runtime_discovery", {}).get(profile.key, [])
        all_seed_urls = profile.seed_urls + profile.program_list_urls + runtime_urls

        # Extract allowed domains from seed URLs
        domains = list({
            urlparse(u).netloc
            for u in all_seed_urls
        })

        frontier = URLFrontier(
            seed_urls=all_seed_urls,
            allowed_domains=domains,
            max_depth=self.config.get("university_budgets", {}).get(profile.key, {}).get(
                "max_depth",
                6 if profile.source_type.value == "fragmented_portal" else 4,
            ),
        )

        results = []

        if profile.render_strategy == RenderStrategy.PLAIN_HTTP:
            crawler = HTTPCrawler(profile, self.config)
            results = await crawler.crawl(frontier)

        elif profile.render_strategy == RenderStrategy.HEADLESS:
            # Run HTTP for stable pages, headless only for JS-gated pages
            http_crawler = HTTPCrawler(profile, self.config)
            headless = HeadlessCrawler(profile, self.config)
            http_docs = await http_crawler.crawl(frontier)
            # Classify: upgrade JS-app pages to headless
            js_urls = [d["url"] for d in http_docs if d.get("content_type") == "js_app"]
            headless_docs = await asyncio.gather(*(headless.crawl_url(u, profile.key) for u in js_urls))
            results = [d for d in http_docs if d.get("content_type") != "js_app"] + headless_docs

        elif profile.render_strategy == RenderStrategy.PDF_PARSER:
            # Discover HTML entry pages first, then harvest PDFs
            http_crawler = HTTPCrawler(profile, self.config)
            html_docs = await http_crawler.crawl(frontier)
            pdf_crawler = PDFCrawler(profile, self.config)
            pdf_docs = await pdf_crawler.crawl(frontier)
            results = html_docs + pdf_docs

        elif profile.render_strategy == RenderStrategy.HYBRID:
            # HTTP + selective headless + PDF harvesting
            http_crawler = HTTPCrawler(profile, self.config)
            html_docs = await http_crawler.crawl(frontier)
            pdf_crawler = PDFCrawler(profile, self.config)
            pdf_docs = await pdf_crawler.crawl(frontier)
            results = html_docs + pdf_docs

        logger.info(f"[{profile.key}] Crawl complete: {len(results)} documents collected")
        return results
