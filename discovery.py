"""
External URL discovery utilities.

Uses DuckDuckGo search to discover additional high-signal university URLs
before crawling (program pages, admissions pages, prospectus PDFs).
"""

from __future__ import annotations

import logging
import random
import time
from urllib.parse import urlparse

from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


class DuckDuckGoDiscovery:
    def __init__(
        self,
        max_results_per_query: int = 8,
        fallback_provider: str = "",
        ddg_cooldown_seconds: float = 1.0,
        max_queries_per_domain_batch: int = 8,
        websearcher_config: dict | None = None,
    ):
        self.max_results_per_query = max_results_per_query
        self.fallback_provider = fallback_provider
        self.ddg_cooldown_seconds = max(float(ddg_cooldown_seconds), 0.0)
        self.max_queries_per_domain_batch = max(int(max_queries_per_domain_batch), 1)
        self.websearcher_config = websearcher_config or {}

    def discover_urls(self, university_name: str, allowed_domains: list[str], queries: list[str]) -> list[str]:
        discovered: list[str] = []
        failed_queries: list[str] = []
        consecutive_rate_limits = 0
        bounded_queries = queries[: self.max_queries_per_domain_batch]

        with DDGS() as ddgs:
            for idx, query in enumerate(bounded_queries):
                try:
                    results = ddgs.text(query, max_results=self.max_results_per_query)
                    consecutive_rate_limits = 0
                except Exception as exc:
                    logger.warning(f"DDG query failed '{query}': {exc}")
                    failed_queries.append(query)
                    if self._is_rate_limit_error(exc):
                        consecutive_rate_limits += 1
                        if consecutive_rate_limits >= 2:
                            logger.warning("DDG rate-limited repeatedly; switching to fallback discovery.")
                            break
                    continue
                for item in results or []:
                    url = item.get("href") or item.get("url")
                    if not url:
                        continue
                    parsed = urlparse(url)
                    if any(parsed.netloc.endswith(domain) for domain in allowed_domains):
                        discovered.append(url)
                if idx < len(bounded_queries) - 1:
                    time.sleep(self.ddg_cooldown_seconds + random.uniform(0.0, 0.25))

        if self.fallback_provider == "websearcher" and failed_queries:
            discovered.extend(self._discover_with_websearcher(failed_queries, allowed_domains))

        # Deduplicate while preserving order.
        seen = set()
        ordered = []
        for url in discovered:
            if url in seen:
                continue
            seen.add(url)
            ordered.append(url)

        logger.info(f"[{university_name}] Discovery collected {len(ordered)} in-domain URLs")
        return ordered

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return "ratelimit" in text or "202" in text or "too many requests" in text

    def _discover_with_websearcher(self, queries: list[str], allowed_domains: list[str]) -> list[str]:
        if not self.websearcher_config.get("enabled", True):
            return []
        try:
            import WebSearcher as ws
        except Exception as exc:
            logger.warning(f"WebSearcher unavailable; skipping fallback discovery: {exc}")
            return []

        method = self.websearcher_config.get("method", "requests")
        selenium_config = self.websearcher_config.get("selenium_config", {})
        fallback_results: list[str] = []

        try:
            searcher = ws.SearchEngine(method=method, selenium_config=selenium_config)
        except Exception as exc:
            logger.warning(f"Failed to initialize WebSearcher ({method}): {exc}")
            return []

        for query in queries:
            try:
                searcher.search(query)
                parsed = searcher.parse_serp()
            except Exception as exc:
                logger.warning(f"WebSearcher query failed '{query}': {exc}")
                continue

            candidates = []
            if isinstance(parsed, list):
                candidates.extend(parsed)
            elif isinstance(parsed, dict):
                for key in ("results", "organic_results", "items", "data"):
                    value = parsed.get(key)
                    if isinstance(value, list):
                        candidates.extend(value)
            for attr in ("results", "parsed_results", "serp_results"):
                value = getattr(searcher, attr, None)
                if isinstance(value, list):
                    candidates.extend(value)

            for item in candidates:
                if not isinstance(item, dict):
                    continue
                url = (
                    item.get("url")
                    or item.get("href")
                    or item.get("link")
                    or item.get("result_url")
                )
                if not url and isinstance(item.get("source"), dict):
                    src = item["source"]
                    url = src.get("url") or src.get("link")
                if not url:
                    continue
                parsed_url = urlparse(url)
                if any(parsed_url.netloc.endswith(domain) for domain in allowed_domains):
                    fallback_results.append(url)

        logger.info(f"WebSearcher fallback discovered {len(fallback_results)} in-domain URLs")
        return fallback_results

