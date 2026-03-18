"""
Semantic Scholar API client — free, no auth required (100 req/5min).
https://api.semanticscholar.org/graph/v1/
Covers: 200M+ papers, citation graphs, author networks, research fields.
Unique feature: provides citation/reference graphs for network analysis.
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


S2_GRAPH_BASE = "https://api.semanticscholar.org/graph/v1"
S2_SEARCH_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"


class SemanticScholarClient:
    """
    Semantic Scholar Academic Graph API.
    Key advantage over PubMed: provides citation counts, author h-index,
    field-of-study classification, and full citation/reference networks.
    """

    SOURCE_NAME = "semantic_scholar"
    CREDIBILITY = 0.82

    # Paper fields we request
    PAPER_FIELDS = (
        "paperId,title,abstract,year,citationCount,referenceCount,"
        "influentialCitationCount,isOpenAccess,fieldsOfStudy,"
        "publicationTypes,journal,authors,externalIds,"
        "publicationDate,tldr"
    )

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalResearchEngine/1.0"})
        self._last_request = 0.0

    def _rate_limit(self):
        """100 requests per 5 minutes = 3s gap."""
        elapsed = time.time() - self._last_request
        if elapsed < 3.0:
            time.sleep(3.0 - elapsed)
        self._last_request = time.time()

    def search(
        self,
        query: str,
        max_results: int = 15,
        fields_of_study: Optional[list[str]] = None,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
        min_citations: Optional[int] = None,
    ) -> list[dict]:
        """
        Search Semantic Scholar.
        fields_of_study: ['Medicine', 'Biology', 'Computer Science', etc.]
        """
        self._rate_limit()
        params: dict = {
            "query": query,
            "limit": min(max_results, 100),
            "fields": self.PAPER_FIELDS,
        }
        if fields_of_study:
            params["fieldsOfStudy"] = ",".join(fields_of_study)
        year_filter_parts = []
        if year_start:
            year_filter_parts.append(str(year_start))
        if year_end:
            year_filter_parts.append(str(year_end))
        if len(year_filter_parts) == 2:
            params["year"] = f"{year_filter_parts[0]}-{year_filter_parts[1]}"

        try:
            resp = self._session.get(
                S2_SEARCH_BASE, params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            papers = data.get("data", [])
            if min_citations is not None:
                papers = [p for p in papers if p.get("citationCount", 0) >= min_citations]
            results = [self._parse_paper(p) for p in papers]
            logger.info(f"Semantic Scholar '{query[:60]}' → {len(results)} papers")
            return results
        except Exception as exc:
            logger.error(f"Semantic Scholar search error: {exc}")
            return []

    def get_paper(self, paper_id: str) -> Optional[dict]:
        """Get paper by S2 ID, DOI, or ArXiv ID."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{S2_GRAPH_BASE}/paper/{paper_id}",
                params={"fields": self.PAPER_FIELDS},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return self._parse_paper(resp.json())
        except Exception as exc:
            logger.error(f"Semantic Scholar get {paper_id} error: {exc}")
            return None

    def get_citations(self, paper_id: str, max_results: int = 20) -> list[dict]:
        """Get papers that cite this paper (forward citations)."""
        self._rate_limit()
        params = {
            "fields": "paperId,title,year,citationCount,authors",
            "limit": min(max_results, 1000),
        }
        try:
            resp = self._session.get(
                f"{S2_GRAPH_BASE}/paper/{paper_id}/citations",
                params=params,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return [self._parse_paper(c.get("citingPaper", {})) for c in data.get("data", [])]
        except Exception as exc:
            logger.error(f"Semantic Scholar citations error: {exc}")
            return []

    def search_highly_cited(
        self, query: str, min_citations: int = 50, max_results: int = 10
    ) -> list[dict]:
        """Return only high-impact papers (min citations threshold)."""
        results = self.search(
            query,
            max_results=max_results * 2,
            fields_of_study=["Medicine", "Biology"],
            min_citations=min_citations,
        )
        return sorted(results, key=lambda x: x.get("citation_count", 0), reverse=True)[
            :max_results
        ]

    def _parse_paper(self, p: dict) -> dict:
        tldr = p.get("tldr")
        tldr_text = tldr.get("text", "") if isinstance(tldr, dict) else ""

        authors = p.get("authors", [])
        author_names = [a.get("name", "") for a in authors[:6] if isinstance(a, dict)]

        external_ids = p.get("externalIds", {}) or {}

        pub_types = p.get("publicationTypes") or []
        study_type = _infer_study_type(pub_types)

        return {
            "s2_id": p.get("paperId", ""),
            "title": p.get("title", ""),
            "abstract": p.get("abstract", ""),
            "tldr": tldr_text,
            "authors": author_names,
            "year": p.get("year"),
            "citation_count": p.get("citationCount", 0),
            "reference_count": p.get("referenceCount", 0),
            "influential_citations": p.get("influentialCitationCount", 0),
            "fields_of_study": p.get("fieldsOfStudy") or [],
            "study_type": study_type,
            "journal": (p.get("journal") or {}).get("name", ""),
            "pmid": external_ids.get("PubMed", ""),
            "doi": external_ids.get("DOI", ""),
            "arxiv_id": external_ids.get("ArXiv", ""),
            "is_open_access": p.get("isOpenAccess", False),
            "url": f"https://www.semanticscholar.org/paper/{p.get('paperId', '')}",
            "source": self.SOURCE_NAME,
            "credibility": self.CREDIBILITY,
        }


def _infer_study_type(pub_types: list) -> str:
    if not pub_types:
        return "unknown"
    combined = " ".join(t.lower() for t in pub_types if isinstance(t, str))
    if "meta-analysis" in combined:
        return "meta-analysis"
    if "systematic" in combined:
        return "systematic-review"
    if "randomized" in combined or "clinical trial" in combined:
        return "rct"
    if "review" in combined:
        return "review"
    if "conference" in combined:
        return "conference"
    return "unknown"
