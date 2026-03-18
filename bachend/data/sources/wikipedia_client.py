"""
Wikipedia REST API client — free, no auth required.
https://en.wikipedia.org/api/rest_v1/
Used for background medical context, disease overviews, drug mechanisms.
Lower credibility score — supplementary source only.
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


WIKIPEDIA_BASE = "https://en.wikipedia.org/api/rest_v1"
MEDIAWIKI_BASE = "https://en.wikipedia.org/w/api.php"


class WikipediaClient:
    """
    Wikipedia REST API — useful for disease/drug background context.
    NOT a primary medical source. credibility=0.50 deliberately low.
    """

    SOURCE_NAME = "wikipedia"
    CREDIBILITY = 0.50

    def __init__(self, timeout: int = 20):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "MedicalResearchEngine/1.0 (medical research tool)",
            "Accept": "application/json",
        })
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        self._last_request = time.time()

    def get_summary(self, title: str) -> Optional[dict]:
        """Get page summary (intro paragraph, thumbnail, brief description)."""
        self._rate_limit()
        clean_title = title.replace(" ", "_")
        try:
            resp = self._session.get(
                f"{WIKIPEDIA_BASE}/page/summary/{clean_title}",
                timeout=self.timeout,
            )
            if resp.status_code == 404:
                # Try search fallback
                return self._search_and_summarize(title)
            resp.raise_for_status()
            data = resp.json()
            return {
                "title": data.get("title", ""),
                "description": data.get("description", ""),
                "extract": data.get("extract", ""),
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                "source": self.SOURCE_NAME,
                "credibility": self.CREDIBILITY,
            }
        except Exception as exc:
            logger.error(f"Wikipedia summary error for {title}: {exc}")
            return None

    def _search_and_summarize(self, query: str) -> Optional[dict]:
        """Fall back to MediaWiki search API."""
        self._rate_limit()
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 1,
            "format": "json",
        }
        try:
            resp = self._session.get(MEDIAWIKI_BASE, params=params, timeout=self.timeout)
            resp.raise_for_status()
            results = resp.json().get("query", {}).get("search", [])
            if not results:
                return None
            top_title = results[0]["title"]
            return self.get_summary(top_title)
        except Exception as exc:
            logger.error(f"Wikipedia search fallback error: {exc}")
            return None

    def get_sections(self, title: str) -> list[dict]:
        """Get all sections with their content for a Wikipedia article."""
        self._rate_limit()
        params = {
            "action": "parse",
            "page": title,
            "prop": "sections|text",
            "format": "json",
        }
        try:
            resp = self._session.get(MEDIAWIKI_BASE, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json().get("parse", {})
            sections = data.get("sections", [])
            return [
                {
                    "title": s.get("line", ""),
                    "index": s.get("index", ""),
                    "level": s.get("toclevel", 1),
                }
                for s in sections
            ]
        except Exception as exc:
            logger.error(f"Wikipedia sections error: {exc}")
            return []

    def search_medical(self, query: str, max_results: int = 5) -> list[dict]:
        """Search Wikipedia for medical topics."""
        self._rate_limit()
        params = {
            "action": "query",
            "list": "search",
            "srsearch": f"{query} medicine",
            "srlimit": min(max_results, 20),
            "format": "json",
            "srprop": "snippet|titlesnippet",
        }
        try:
            resp = self._session.get(MEDIAWIKI_BASE, params=params, timeout=self.timeout)
            resp.raise_for_status()
            results = resp.json().get("query", {}).get("search", [])
            return [
                {
                    "title": r.get("title", ""),
                    "snippet": r.get("snippet", "").replace('<span class="searchmatch">', "").replace("</span>", ""),
                    "url": f"https://en.wikipedia.org/wiki/{r.get('title', '').replace(' ', '_')}",
                    "source": self.SOURCE_NAME,
                    "credibility": self.CREDIBILITY,
                }
                for r in results
            ]
        except Exception as exc:
            logger.error(f"Wikipedia search error: {exc}")
            return []
