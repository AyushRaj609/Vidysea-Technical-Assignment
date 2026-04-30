
"""
Incremental crawler that reuses crawler_cache.json URLs, discovers new internal links,
extracts page text, and stores it locally for later reuse.

Outputs:
- crawler_cache.json                 (site-level URL cache with page metadata)
- local_crawl_store/<site_slug>/
    - manifest.jsonl                 (one line per page, durable index)
    - pages/<sha1(url)>.txt          (clean extracted text)
    - html/<sha1(url)>.html          (optional raw html when available, disabled by default)

The crawler works in two modes:
1) If cached URLs already exist, they become seeds.
2) If no cache exists, the homepage is used as a seed and the crawl expands from internal links.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse, urldefrag

import requests
from bs4 import BeautifulSoup

# Optional PDF support
try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None

# Optional JS-capable crawler
try:
    from crawl4ai import AsyncWebCrawler, CrawlerRunConfig  # type: ignore
except Exception:
    AsyncWebCrawler = None
    CrawlerRunConfig = None


# ---------------- CONFIG ----------------

CACHE_FILE = Path("crawler_cache.json")
STORE_DIR = Path("local_crawl_store")

DEFAULT_TIMEOUT = 25
DEFAULT_DELAY_SECONDS = 0.0
DEFAULT_MAX_PAGES = 1000
DEFAULT_MAX_DEPTH = 6
DEFAULT_CONCURRENCY = 1  # keep stable; increase only after it works
DEFAULT_REWRITE_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "ref", "source", "yclid", "mc_cid", "mc_eid",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("incremental_crawler")


# ---------------- MODELS ----------------

@dataclass
class PageRecord:
    url: str
    final_url: str
    title: str
    text_path: str
    fetched_at: float
    content_type: str = ""
    content_hash: str = ""
    out_links: Optional[List[str]] = None
    text_chars: int = 0
    status_code: int = 0
    error: str = ""


@dataclass
class SiteCache:
    website: str
    seed_count: int = 0
    expanded_count: int = 0
    urls: List[Dict[str, Any]] = None

    def __post_init__(self):
        if self.urls is None:
            self.urls = []


# ---------------- UTILITIES ----------------

def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def safe_slug(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return text or "site"


def normalize_input_url(url: str) -> str:
    url = url.strip()
    if not url:
        return url
    if "://" not in url:
        url = "https://" + url
    return url


def canonicalize_url(url: str) -> str:
    """
    Remove fragments and noisy tracking parameters. Keep query params that are likely meaningful.
    """
    if not url:
        return url

    url, _frag = urldefrag(url)
    parsed = urlparse(url)

    scheme = parsed.scheme.lower() if parsed.scheme else "https"
    netloc = parsed.netloc.lower()

    # Remove default ports.
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    if netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]

    # Normalize path
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    # Clean query params
    query_pairs = []
    for k, v in parse_qsl(parsed.query, keep_blank_values=True):
        if k.lower() in DEFAULT_REWRITE_PARAMS:
            continue
        query_pairs.append((k, v))
    query = urlencode(query_pairs, doseq=True)

    return urlunparse((scheme, netloc, path, parsed.params, query, ""))


def extract_domain(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc.lower()


def same_domain(url: str, base_domain: str) -> bool:
    host = urlparse(url).netloc.lower()
    if not host:
        return False
    return host == base_domain or host.endswith("." + base_domain)


def is_pdf_url(url: str, content_type: str = "") -> bool:
    path = urlparse(url).path.lower()
    return path.endswith(".pdf") or ".pdf?" in url.lower() or "application/pdf" in content_type.lower()


def is_http_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def strip_hidden_nodes(soup: BeautifulSoup) -> None:
    for tag_name in ["script", "style", "noscript", "svg", "canvas", "iframe", "header", "footer", "nav", "aside"]:
        for node in soup.find_all(tag_name):
            node.decompose()


def extract_text_from_html(html: str) -> Tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(" ", strip=True)

    strip_hidden_nodes(soup)

    # Remove obvious boilerplate containers that often add noise.
    for selector in ["[aria-hidden='true']", ".cookie", ".cookies", ".popup", ".modal", ".advert", ".ads"]:
        for node in soup.select(selector):
            node.decompose()

    text = soup.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return title, text


def extract_links_from_html(html: str, base_url: str, base_domain: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    out: List[str] = []
    seen: Set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a.get("href")
        if not href:
            continue
        href = href.strip()

        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue

        absolute = urljoin(base_url, href)
        absolute = canonicalize_url(absolute)

        if not is_http_url(absolute):
            continue

        # keep only same-domain links to crawl the site, but allow PDFs on same domain too
        if not same_domain(absolute, base_domain):
            continue

        if absolute not in seen:
            seen.add(absolute)
            out.append(absolute)

    return out


def extract_pdf_text(data: bytes) -> Tuple[str, str]:
    if PdfReader is None:
        return "", ""
    try:
        reader = PdfReader(io.BytesIO(data))  # type: ignore[name-defined]
        chunks: List[str] = []
        for page in reader.pages:
            try:
                chunks.append(page.extract_text() or "")
            except Exception:
                continue
        text = "\n".join(chunks).strip()
        return "", text
    except Exception:
        return "", ""


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_cache() -> Dict[str, Any]:
    data = load_json(CACHE_FILE, default={})
    if not isinstance(data, dict):
        return {}
    return data


def save_cache(cache: Dict[str, Any]) -> None:
    save_json(CACHE_FILE, cache)


def merge_url_records(old: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Merge by URL while preserving the richest record.
    """
    merged: Dict[str, Dict[str, Any]] = {}
    for item in old + new:
        if not item or not item.get("url"):
            continue
        url = canonicalize_url(item["url"])
        prev = merged.get(url, {})
        if len(json.dumps(item, ensure_ascii=False)) >= len(json.dumps(prev, ensure_ascii=False)):
            merged[url] = item
        else:
            merged[url] = {**prev, **item}
    return list(merged.values())


def load_manifest(manifest_path: Path) -> Dict[str, PageRecord]:
    records: Dict[str, PageRecord] = {}
    if not manifest_path.exists():
        return records
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rec = PageRecord(**obj)
                records[canonicalize_url(rec.url)] = rec
            except Exception:
                continue
    return records


def append_manifest(manifest_path: Path, record: PageRecord) -> None:
    ensure_dir(manifest_path.parent)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def write_text(text_path: Path, text: str) -> None:
    ensure_dir(text_path.parent)
    with text_path.open("w", encoding="utf-8") as f:
        f.write(text)


def read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8") as f:
        return f.read()


# ---------------- FETCHERS ----------------

def requests_fetch(url: str, timeout: int = DEFAULT_TIMEOUT) -> Tuple[int, str, bytes, str, str]:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; IncrementalCrawler/1.0)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    content_type = resp.headers.get("Content-Type", "")
    final_url = canonicalize_url(resp.url or url)
    return resp.status_code, final_url, resp.content, content_type, resp.text


async def requests_fetch_async(url: str, timeout: int = DEFAULT_TIMEOUT):
    return await asyncio.to_thread(requests_fetch, url, timeout)


async def crawl4ai_fetch(url: str, crawler: Any) -> Dict[str, Any]:
    """
    Use crawl4ai when available. This returns:
    {
      url, final_url, status_code, content_type, title, text, html, links
    }
    """
    cfg = CrawlerRunConfig(
        prefetch=True,
        wait_for="body",
        scan_full_page=True,
        simulate_user=True,
        remove_overlay_elements=True,
        exclude_external_links=True,
        exclude_social_media_links=True,
        exclude_external_images=True,
        max_retries=1,
        verbose=False,
    )
    result = await crawler.arun(url, config=cfg)

    page_url = canonicalize_url(getattr(result, "url", url) or url)
    html = getattr(result, "html", None) or getattr(result, "raw_html", None) or ""
    markdown = getattr(result, "markdown", None) or ""
    text = getattr(result, "text", None) or ""
    title = getattr(result, "title", None) or ""

    # Use the best available text.
    best_text = markdown.strip() if markdown.strip() else text.strip()
    if not best_text and html:
        title, best_text = extract_text_from_html(html)
    elif html and not title:
        parsed_title, _ = extract_text_from_html(html)
        title = parsed_title or title

    links: List[str] = []
    raw_links = getattr(result, "links", None) or {}
    internal = raw_links.get("internal", []) if isinstance(raw_links, dict) else []
    for item in internal:
        href = item.get("href") if isinstance(item, dict) else None
        if href:
            links.append(canonicalize_url(urljoin(page_url, href)))

    content_type = getattr(result, "content_type", "") or ""
    status_code = getattr(result, "status_code", 200) or 200

    return {
        "url": url,
        "final_url": page_url,
        "status_code": status_code,
        "content_type": content_type,
        "title": title,
        "text": best_text,
        "html": html,
        "links": links,
    }


async def fetch_page(url: str, crawler: Any = None) -> Dict[str, Any]:
    """
    Fetch a page and extract content. crawl4ai is preferred; requests is the fallback.
    """
    if crawler is not None:
        try:
            return await crawl4ai_fetch(url, crawler)
        except Exception as e:
            logger.debug(f"crawl4ai failed for {url}: {e}")

    try:
        status_code, final_url, content, content_type, raw_text = await requests_fetch_async(url)
        if is_pdf_url(final_url, content_type):
            title = ""
            pdf_text = ""
            if PdfReader is not None:
                try:
                    import io
                    reader = PdfReader(io.BytesIO(content))
                    chunks: List[str] = []
                    for page in reader.pages:
                        try:
                            chunks.append(page.extract_text() or "")
                        except Exception:
                            continue
                    pdf_text = "\n".join(chunks).strip()
                except Exception:
                    pdf_text = ""
            return {
                "url": url,
                "final_url": final_url,
                "status_code": status_code,
                "content_type": content_type,
                "title": title,
                "text": pdf_text,
                "html": "",
                "links": [],
            }

        # HTML fallback
        title, text = extract_text_from_html(raw_text)
        links = extract_links_from_html(raw_text, final_url, extract_domain(final_url))
        return {
            "url": url,
            "final_url": final_url,
            "status_code": status_code,
            "content_type": content_type,
            "title": title,
            "text": text,
            "html": raw_text,
            "links": links,
        }
    except Exception as e:
        return {
            "url": url,
            "final_url": url,
            "status_code": 0,
            "content_type": "",
            "title": "",
            "text": "",
            "html": "",
            "links": [],
            "error": str(e),
        }


# ---------------- CRAWLER ----------------

def existing_urls_from_cache(site_entry: Dict[str, Any]) -> List[str]:
    urls = []
    for item in site_entry.get("urls", []) or []:
        u = item.get("url")
        if u:
            urls.append(canonicalize_url(normalize_input_url(u)))
    return list(dict.fromkeys(urls))


def seed_urls_for_site(site_entry: Dict[str, Any]) -> List[str]:
    website = normalize_input_url(site_entry["website"])
    seeds = existing_urls_from_cache(site_entry)
    if website:
        seeds.insert(0, canonicalize_url(website))
    # unique but keep order
    return list(dict.fromkeys([u for u in seeds if u]))


async def crawl_site(
    name: str,
    website: str,
    existing_site_cache: Dict[str, Any],
    refresh: bool = False,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_depth: int = DEFAULT_MAX_DEPTH,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
) -> Dict[str, Any]:
    website = canonicalize_url(normalize_input_url(website))
    domain = extract_domain(website)
    site_slug = safe_slug(name or domain)
    site_dir = STORE_DIR / site_slug
    pages_dir = site_dir / "pages"
    html_dir = site_dir / "html"
    manifest_path = site_dir / "manifest.jsonl"
    ensure_dir(site_dir)
    ensure_dir(pages_dir)

    manifest_records = load_manifest(manifest_path)
    queued: deque[Tuple[str, int]] = deque()

    seeds = seed_urls_for_site(existing_site_cache) if existing_site_cache else [website]
    if not seeds:
        seeds = [website]

    # Start with cache URLs if any; otherwise the homepage.
    for u in seeds:
        queued.append((canonicalize_url(u), 0))

    visited: Set[str] = set()
    discovered: Dict[str, Dict[str, Any]] = {}

    # Reuse crawl4ai if installed.
    crawler_context = None
    if AsyncWebCrawler is not None:
        crawler_context = AsyncWebCrawler()

    async def maybe_add_links(base_url: str, links: Iterable[str], depth: int) -> None:
        if depth >= max_depth:
            return
        for link in links:
            link = canonicalize_url(link)
            if not link or not is_http_url(link):
                continue
            if not same_domain(link, domain):
                continue
            if link in visited:
                continue
            queued.append((link, depth + 1))

    try:
        if crawler_context is not None:
            await crawler_context.__aenter__()

        while queued and len(discovered) < max_pages:
            url, depth = queued.popleft()
            url = canonicalize_url(url)

            if not url or url in visited:
                continue
            visited.add(url)

            existing_rec = manifest_records.get(url)
            if existing_rec and not refresh and existing_rec.text_path and Path(existing_rec.text_path).exists():
                # Reuse local text and cached outgoing links.
                discovered[url] = asdict(existing_rec)
                cached_links = existing_rec.out_links or []
                await maybe_add_links(url, cached_links, depth)
                continue

            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

            page = await fetch_page(url, crawler_context)
            final_url = canonicalize_url(page.get("final_url") or url)
            status_code = int(page.get("status_code") or 0)
            content_type = page.get("content_type") or ""
            title = (page.get("title") or "").strip()
            text = (page.get("text") or "").strip()
            html = page.get("html") or ""
            links = page.get("links") or []
            error = page.get("error") or ""

            if final_url != url and final_url not in visited:
                # Keep redirects in the crawl frontier too.
                visited.add(final_url)

            if not title and html:
                parsed_title, _ = extract_text_from_html(html)
                title = parsed_title or ""

            # Normalize and possibly recover HTML links if fetcher did not provide them.
            if not links and html:
                links = extract_links_from_html(html, final_url, domain)

            content_hash = sha1_text(text[:50000] + final_url)
            text_filename = f"{sha1_text(final_url)}.txt"
            text_path = pages_dir / text_filename

            if text:
                write_text(text_path, text)

            record = PageRecord(
                url=url,
                final_url=final_url,
                title=title,
                text_path=str(text_path),
                fetched_at=time.time(),
                content_type=content_type,
                content_hash=content_hash,
                out_links=[canonicalize_url(x) for x in links],
                text_chars=len(text),
                status_code=status_code,
                error=error,
            )

            append_manifest(manifest_path, record)
            manifest_records[url] = record
            if final_url:
                manifest_records[final_url] = record

            discovered[url] = asdict(record)
            if final_url and final_url != url:
                discovered[final_url] = asdict(record)

            # Update cache-based expansion.
            await maybe_add_links(final_url, record.out_links or [], depth)

        # Rebuild site cache URL list from what we know now.
        cached_urls = []
        for rec in discovered.values():
            cached_urls.append({
                "url": rec["url"],
                "final_url": rec.get("final_url", ""),
                "title": rec.get("title", ""),
                "text_path": rec.get("text_path", ""),
                "content_hash": rec.get("content_hash", ""),
                "status_code": rec.get("status_code", 0),
                "text_chars": rec.get("text_chars", 0),
                "out_links": rec.get("out_links", []) or [],
                "fetched_at": rec.get("fetched_at", 0),
            })

        merged_cache_urls = merge_url_records(existing_site_cache.get("urls", []) or [], cached_urls)

        site_result = {
            "website": website,
            "seed_count": len(seeds),
            "expanded_count": len(merged_cache_urls),
            "urls": merged_cache_urls,
        }

        # Write a per-site index too.
        save_json(site_dir / "site_index.json", site_result)
        return site_result
    finally:
        if crawler_context is not None:
            await crawler_context.__aexit__(None, None, None)


async def run(universities: List[Dict[str, str]], refresh: bool = False, max_pages: int = DEFAULT_MAX_PAGES) -> List[Dict[str, Any]]:
    cache = load_cache()
    results: List[Dict[str, Any]] = []

    for univ in universities:
        name = univ["name"]
        website = normalize_input_url(univ["website"])
        logger.info(f"===== Crawling {name} =====")

        existing = cache.get(name, {}) if isinstance(cache.get(name, {}), dict) else {}
        result = await crawl_site(
            name=name,
            website=website,
            existing_site_cache=existing,
            refresh=refresh,
            max_pages=max_pages,
        )

        cache[name] = result
        save_cache(cache)
        results.append(result)

    return results


# ---------------- CLI ----------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Incremental site crawler with local text cache.")
    p.add_argument("--refresh", action="store_true", help="Re-fetch pages even if cached text exists.")
    p.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES, help="Maximum pages per site.")
    p.add_argument("--input", type=str, default="", help="Optional JSON file with [{name, website}, ...].")
    return p.parse_args()


def load_universities_from_file(path: str) -> List[Dict[str, str]]:
    if not path:
        return []
    data = load_json(Path(path), default=[])
    if isinstance(data, list):
        cleaned = []
        for item in data:
            if isinstance(item, dict) and item.get("name") and item.get("website"):
                cleaned.append({"name": str(item["name"]), "website": str(item["website"])})
        return cleaned
    return []


DEFAULT_UNIVERSITIES = UNIVERSITIES = [
    {"name": "Stanford University", "website": "https://www.stanford.edu/"},
    {"name": "MIT", "website": "https://www.mit.edu/"},
    {"name": "University of Oxford", "website": "https://www.ox.ac.uk/"},
    {"name": "Waseda University", "website": "https://www.waseda.jp/top/en/"},
    {"name": "IIT Bombay", "website": "https://www.iitb.ac.in/"},
    {"name": "Technical University of Munich", "website": "https://www.tum.de/en/"},
    {"name": "National University of Singapore", "website": "https://www.nus.edu.sg/"},
    {"name": "University of Cape Town", "website": "https://www.uct.ac.za/"},
    {"name": "Tribhuvan University", "website": "https://tu.edu.np/"},
    {"name": "Universitas Gadjah Mada", "website": "https://ugm.ac.id/en/"},
    {"name": "University of Akureyri", "website": "https://www.unak.is/english"},
]


def main() -> None:
    args = parse_args()
    universities = load_universities_from_file(args.input) or DEFAULT_UNIVERSITIES
    results = asyncio.run(run(universities, refresh=args.refresh, max_pages=args.max_pages))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()