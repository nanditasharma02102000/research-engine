"""
ArXiv API client — free, no auth required.
Uses the ArXiv REST API v2: https://arxiv.org/help/api/
Medical/biomedical preprints: cs.AI, q-bio.*, stat.ML
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Optional
import requests
from loguru import logger


ARXIV_SEARCH_URL = "http://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


class ArXivClient:
    """
    Free ArXiv client — medical AI, bioinformatics, biomedical preprints.
    Rate limit: gentle (1 req/3s recommended by ArXiv policy).
    """

    SOURCE_NAME = "arxiv"
    CREDIBILITY = 0.72  # Preprints — not peer-reviewed

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalResearchEngine/1.0"})
        self._last_request_time = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < 3.0:
            time.sleep(3.0 - elapsed)
        self._last_request_time = time.time()

    def search(
        self,
        query: str,
        max_results: int = 15,
        categories: Optional[list[str]] = None,
        sort_by: str = "relevance",
    ) -> list[dict]:
        """
        Search ArXiv.
        categories: e.g. ["q-bio.QM", "cs.LG", "stat.ML", "q-bio.BM", "q-bio.NC"]
        """
        search_query = query
        if categories:
            cat_filter = " OR ".join(f"cat:{c}" for c in categories)
            search_query = f"({query}) AND ({cat_filter})"

        self._rate_limit()
        params = {
            "search_query": f"all:{search_query}",
            "start": 0,
            "max_results": min(max_results, 100),
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
        try:
            resp = self._session.get(ARXIV_SEARCH_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            return self._parse_feed(resp.text)
        except Exception as exc:
            logger.error(f"ArXiv search error: {exc}")
            return []

    def search_medical_ai(self, query: str, max_results: int = 10) -> list[dict]:
        """Targeted search for medical AI / bioinformatics papers."""
        return self.search(
            query,
            max_results=max_results,
            categories=["q-bio.QM", "q-bio.BM", "cs.LG", "stat.ML", "q-bio.GN"],
        )

    def _parse_feed(self, xml_text: str) -> list[dict]:
        articles = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.error(f"ArXiv XML parse error: {exc}")
            return articles

        for entry in root.findall("atom:entry", NS):
            try:
                arxiv_id_raw = entry.findtext("atom:id", "", NS)
                arxiv_id = arxiv_id_raw.split("/abs/")[-1].strip()

                title = "".join(
                    entry.find("atom:title", NS).itertext()
                ).strip().replace("\n", " ")

                abstract = "".join(
                    entry.find("atom:summary", NS).itertext()
                ).strip().replace("\n", " ")

                authors = [
                    author.findtext("atom:name", "", NS)
                    for author in entry.findall("atom:author", NS)
                ]

                published = entry.findtext("atom:published", "", NS)
                year = int(published[:4]) if published else None

                categories = [
                    cat.get("term", "")
                    for cat in entry.findall("atom:category", NS)
                ]

                url = f"https://arxiv.org/abs/{arxiv_id}"
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"

                articles.append(
                    {
                        "arxiv_id": arxiv_id,
                        "title": title,
                        "abstract": abstract,
                        "authors": authors[:6],
                        "year": year,
                        "published": published,
                        "categories": categories,
                        "url": url,
                        "pdf_url": pdf_url,
                        "study_type": "preprint",
                        "source": self.SOURCE_NAME,
                        "credibility": self.CREDIBILITY,
                    }
                )
            except Exception as exc:
                logger.debug(f"ArXiv parse error for entry: {exc}")
                continue

        logger.info(f"ArXiv search returned {len(articles)} articles")
        return articles
