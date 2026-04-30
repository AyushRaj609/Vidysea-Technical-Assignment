import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, parse_qs, unquote

import requests
from bs4 import BeautifulSoup

from crawl4ai import AsyncUrlSeeder, AsyncWebCrawler, SeedingConfig, CrawlerRunConfig
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy


# ---------------- LOGGING ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# ---------------- CACHE ----------------
CACHE_FILE = "crawler_cache.json"


def load_cache() -> Dict[str, Any]:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: Dict[str, Any]) -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def merge_urls(old: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = {u["url"]: u for u in old if u.get("url")}
    for item in new:
        if item.get("url"):
            seen[item["url"]] = item
    return list(seen.values())


cache = load_cache()


# ---------------- INPUT ----------------
UNIVERSITIES = [
    # {"name": "Stanford University", "website": "https://www.stanford.edu/"},
    # {"name": "MIT", "website": "https://www.mit.edu/"},
    {"name": "University of Oxford", "website": "https://www.ox.ac.uk/"},
    # {"name": "Waseda University", "website": "https://www.waseda.jp/top/en/"},
    # {"name": "IIT Bombay", "website": "https://www.iitb.ac.in/"},
    # {"name": "Technical University of Munich", "website": "https://www.tum.de/en/"},
    # {"name": "National University of Singapore", "website": "https://www.nus.edu.sg/"},
    # {"name": "University of Cape Town", "website": "https://www.uct.ac.za/"},
    # {"name": "Tribhuvan University", "website": "https://tu.edu.np/"},
    # {"name": "Universitas Gadjah Mada", "website": "https://ugm.ac.id/en/"},
    # {"name": "University of Akureyri", "website": "https://www.unak.is/english"},
]


# ---------------- HELPERS ----------------
def normalize(url: str) -> str:
    return url if "://" in url else f"https://{url}"


def extract_domain(url: str) -> str:
    parsed = urlparse(url)
    return parsed.netloc or parsed.path


def is_pdf_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return path.endswith(".pdf") or ".pdf" in path


def canonicalize_url(url: str) -> str:
    parsed = urlparse(url)
    return parsed._replace(fragment="").geturl()


def extract_real_ddg(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc:
        q = parse_qs(parsed.query)
        if "uddg" in q:
            return unquote(q["uddg"][0])
    return url


def search_fallback(query: str, limit: int = 8) -> List[str]:
    try:
        logger.info(f"[SEARCH] fallback query: {query}")
        html = requests.get(
            f"https://duckduckgo.com/html/?q={query.replace(' ', '+')}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        ).text
        soup = BeautifulSoup(html, "html.parser")

        links: List[str] = []
        for a in soup.select("a.result__a")[:limit]:
            real = extract_real_ddg(a.get("href"))
            if real and real.startswith("http"):
                links.append(real)
        return links
    except Exception as e:
        logger.error(f"[SEARCH] failed: {e}")
        return []


def fallback_fetch_html(url: str) -> Optional[str]:
    try:
        r = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20,
        )
        return r.text
    except Exception:
        return None


async def fallback_fetch_html_async(url: str) -> Optional[str]:
    return await asyncio.to_thread(fallback_fetch_html, url)


def url_alive(url: str) -> bool:
    try:
        r = requests.head(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=7,
            allow_redirects=True,
        )
        return r.status_code < 500
    except Exception:
        return False


def filter_alive_urls(urls: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for u in urls:
        if not u:
            continue
        u = canonicalize_url(u)
        if u in seen:
            continue
        seen.add(u)
        if url_alive(u):
            out.append(u)
        else:
            logger.warning(f"[SKIP] dead url: {u}")
    return out


# ---------------- ADAPTIVE LIMITER ----------------
@dataclass
class AdaptiveLimiter:
    base_sleep: float = 0.8
    min_sleep: float = 0.2
    max_sleep: float = 4.0
    sleep_s: float = 0.8
    success_streak: int = 0
    failure_streak: int = 0

    async def before_request(self) -> None:
        await asyncio.sleep(self.sleep_s)

    def on_success(self) -> None:
        self.success_streak += 1
        self.failure_streak = 0
        if self.success_streak >= 3:
            self.sleep_s = max(self.min_sleep, self.sleep_s * 0.85)
            self.success_streak = 0

    def on_failure(self) -> None:
        self.failure_streak += 1
        self.success_streak = 0
        self.sleep_s = min(self.max_sleep, max(self.base_sleep, self.sleep_s * 1.6))


limiter = AdaptiveLimiter()


# ---------------- SEED ----------------
async def seed_urls(website: str) -> List[Dict[str, Any]]:
    config = SeedingConfig(
        source="sitemap+cc",
        extract_head=True,
        live_check=True,
        concurrency=20,
        hits_per_sec=10,
        max_urls=200,
        verbose=True,
    )
    try:
        async with AsyncUrlSeeder() as seeder:
            return await seeder.urls(website, config)
    except Exception as e:
        logger.error(f"[SEED] failed for {website}: {e}")
        return []


# ---------------- CRAWL CONFIGS ----------------
def html_config() -> CrawlerRunConfig:
    return CrawlerRunConfig(
        deep_crawl_strategy=BFSDeepCrawlStrategy(
            max_depth=2,
            include_external=False,
            max_pages=200,
        ),
        exclude_external_links=True,
        exclude_social_media_links=True,
        exclude_external_images=True,
        prefetch=True,
        js_code="window.scrollTo(0, document.body.scrollHeight);",
        wait_for="body",
        scan_full_page=True,
        simulate_user=True,
        remove_overlay_elements=True,
        fallback_fetch_function=fallback_fetch_html_async,
        max_retries=1,
        verbose=True,
    )


def pdf_config() -> CrawlerRunConfig:
    return CrawlerRunConfig(
        pdf=True,
        process_in_browser=True,
        prefetch=True,
        fallback_fetch_function=fallback_fetch_html_async,
        max_retries=1,
        verbose=True,
    )


# ---------------- CRAWL ----------------
async def crawl_one(crawler: AsyncWebCrawler, url: str):
    cfg = pdf_config() if is_pdf_url(url) else html_config()
    try:
        return await crawler.arun(url, config=cfg)
    except Exception as e:
        logger.warning(f"[DROP] crawl failed: {url} | {e}")
        return None


async def expand_links(urls: List[str]):
    logger.info(f"[CRAWL] Expanding from {len(urls)} seed URLs")

    seeds = filter_alive_urls(urls)
    if not seeds:
        return []

    seen = set()
    results = []

    async with AsyncWebCrawler() as crawler:
        batch_size = 20   # <-- critical

        for i in range(0, min(len(seeds), 10), batch_size):
            batch = seeds[i:i + batch_size]

            logger.info(f"[CRAWL] Batch: {batch}")

            await limiter.before_request()

            try:
                responses = await crawler.arun_many(batch, config=html_config())
            except Exception as e:
                logger.warning(f"[BATCH FAIL] {e}")
                limiter.on_failure()
                continue

            pages_list = responses if isinstance(responses, list) else [responses]

            added = 0

            for res in pages_list:
                if not res:
                    continue

                pages = res if isinstance(res, list) else [res]

                for page in pages:
                    links = getattr(page, "links", {}) or {}

                    for link in links.get("internal", []):
                        href = link.get("href")
                        if href and href not in seen:
                            seen.add(href)
                            results.append({
                                "url": href,
                                "title": link.get("title"),
                                "text": link.get("text"),
                                "source": getattr(page, "url", ""),
                            })
                            added += 1

            logger.info(f"[CRAWL] Batch added: {added}")

            if added == 0:
                limiter.on_failure()
            else:
                limiter.on_success()

    return results


# ---------------- PROCESS ----------------
async def process_university(univ: Dict[str, str]) -> Dict[str, Any]:
    name = univ["name"]
    website = normalize(univ["website"])
    domain = extract_domain(website)

    logger.info(f"========== {name} ==========")

    existing = cache.get(name, {}).get("urls", [])

    seed = await seed_urls(website)
    seed_urls_list = [r["url"] for r in seed if r.get("url")]

    if not seed_urls_list:
        logger.warning("[FALLBACK] seed empty → using root + search")
        seed_urls_list = [website]
        seed_urls_list.extend(search_fallback(f"{name} official site courses programs"))
        seed_urls_list.extend(search_fallback(f"site:{domain} courses programs pdf"))

    seed_urls_list = filter_alive_urls(seed_urls_list)
    logger.info(f"[INFO] seeds used: {len(seed_urls_list)}")

    expanded = await expand_links(seed_urls_list)
    combined_urls = merge_urls(existing, expanded)

    cache[name] = {
        "website": website,
        "seed_count": len(seed_urls_list),
        "expanded_count": len(combined_urls),
        "urls": combined_urls,
    }
    save_cache(cache)

    return cache[name]


# ---------------- MAIN ----------------
async def main():
    results = []
    for u in UNIVERSITIES:
        res = await process_university(u)
        if res:
            results.append(res)

    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())