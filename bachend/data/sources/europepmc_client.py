"""
Europe PMC REST API client — free, no auth required.
https://europepmc.org/RestfulWebService
Covers: PubMed, PMC full-text, bioRxiv, medRxiv, preprints, patents.
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


EPMC_BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"


class EuropePMCClient:
    """
    Europe PMC — broader coverage than PubMed, includes full-text PMC.
    Also provides citation counts directly.
    """

    SOURCE_NAME = "europepmc"
    CREDIBILITY = 0.88

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalResearchEngine/1.0"})
        self._last_request_time = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        self._last_request_time = time.time()

    def search(
        self,
        query: str,
        max_results: int = 20,
        result_type: str = "core",
        sort: str = "CITED",
        synonym: bool = True,
    ) -> list[dict]:
        """
        Search Europe PMC.
        result_type: 'core' (with abstract) | 'idlist' | 'lite'
        sort: CITED | RELEVANCE | DATE
        """
        self._rate_limit()
        params = {
            "query": query,
            "resultType": result_type,
            "pageSize": min(max_results, 1000),
            "sort": sort,
            "format": "json",
            "synonym": str(synonym).lower(),
        }
        try:
            resp = self._session.get(
                f"{EPMC_BASE}/search", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            raw_list = data.get("resultList", {}).get("result", [])
            results = [self._parse_result(r) for r in raw_list]
            logger.info(f"Europe PMC '{query[:60]}' → {len(results)} results")
            return results
        except Exception as exc:
            logger.error(f"Europe PMC search error: {exc}")
            return []

    def get_full_text(self, pmcid: str) -> Optional[str]:
        """Retrieve full-text XML for a PMC article."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{EPMC_BASE}/{pmcid}/fullTextXML", timeout=self.timeout
            )
            if resp.status_code == 200:
                return resp.text
            return None
        except Exception as exc:
            logger.error(f"Europe PMC full-text error: {exc}")
            return None

    def get_citations(self, article_id: str, source: str = "MED") -> int:
        """Return direct citation count for an article."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{EPMC_BASE}/{source}/{article_id}/citations",
                params={"format": "json", "pageSize": 1},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("hitCount", 0)
        except Exception:
            return 0

    def get_references(self, article_id: str, source: str = "MED") -> list[dict]:
        """Get references cited by an article."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{EPMC_BASE}/{source}/{article_id}/references",
                params={"format": "json"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("referenceList", {}).get("reference", [])
        except Exception:
            return []

    def _parse_result(self, r: dict) -> dict:
        study_type = _infer_study_type_epmc(r)
        year_raw = r.get("pubYear") or r.get("firstPublicationDate", "")[:4]
        year = int(year_raw) if str(year_raw).isdigit() else None
        return {
            "pmid": r.get("pmid", ""),
            "pmcid": r.get("pmcid", ""),
            "title": r.get("title", ""),
            "abstract": r.get("abstractText", ""),
            "authors": _extract_authors(r),
            "journal": r.get("journalTitle", ""),
            "year": year,
            "citation_count": r.get("citedByCount", 0),
            "study_type": study_type,
            "source": self.SOURCE_NAME,
            "credibility": self.CREDIBILITY,
            "url": f"https://europepmc.org/article/MED/{r.get('pmid', '')}",
            "is_open_access": r.get("isOpenAccess", "N") == "Y",
            "keywords": r.get("keywordList", {}).get("keyword", [])
              if isinstance(r.get("keywordList"), dict) else [],
        }


def _extract_authors(r: dict) -> list[str]:
    author_list = r.get("authorList", {})
    if not isinstance(author_list, dict):
        return []
    authors = author_list.get("author", [])
    return [a.get("fullName", "") for a in authors[:6] if isinstance(a, dict)]


def _infer_study_type_epmc(r: dict) -> str:
    pub_type_list = r.get("pubTypeList", {})
    if isinstance(pub_type_list, dict):
        types = [t.lower() for t in pub_type_list.get("pubType", [])]
    else:
        types = []
    combined = " ".join(types)
    if "meta-analysis" in combined:
        return "meta-analysis"
    if "systematic review" in combined:
        return "systematic-review"
    if "randomized" in combined or "clinical trial" in combined:
        return "rct"
    if "cohort" in combined:
        return "cohort"
    if "case report" in combined:
        return "case-report"
    if "review" in combined:
        return "review"
    if "preprint" in combined:
        return "preprint"
    return "unknown"
