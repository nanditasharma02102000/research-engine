"""
PubMed / NCBI Entrez API client — no API key required (up to 10 req/s).
Uses NCBI E-utilities REST API: https://eutils.ncbi.nlm.nih.gov/entrez/eutils/
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Optional
import requests
from loguru import logger


ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ELINK_URL   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


class PubMedClient:
    """
    Free PubMed/NCBI client.
    Rate limit: 10 requests/second without API key (we do 3/s to be safe).
    """

    SOURCE_NAME = "pubmed"
    CREDIBILITY = 0.92

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalResearchEngine/1.0"})
        self._last_request_time = 0.0

    def _rate_limit(self):
        """Ensure ≥0.35s between requests (~3/s)."""
        elapsed = time.time() - self._last_request_time
        if elapsed < 0.35:
            time.sleep(0.35 - elapsed)
        self._last_request_time = time.time()

    def search(
        self,
        query: str,
        max_results: int = 20,
        sort: str = "relevance",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> list[dict]:
        """
        Search PubMed. Returns list of article dicts.
        query: PubMed query string (supports MeSH: "metformin[MeSH]")
        """
        pmids = self._esearch(query, max_results, sort, date_from, date_to)
        if not pmids:
            return []
        return self._efetch(pmids)

    def _esearch(
        self,
        query: str,
        max_results: int,
        sort: str,
        date_from: Optional[str],
        date_to: Optional[str],
    ) -> list[str]:
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": min(max_results, 200),
            "retmode": "json",
            "sort": sort,
        }
        if date_from:
            params["mindate"] = date_from
        if date_to:
            params["maxdate"] = date_to
        if date_from or date_to:
            params["datetype"] = "pdat"

        self._rate_limit()
        try:
            resp = self._session.get(ESEARCH_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            pmids = data.get("esearchresult", {}).get("idlist", [])
            logger.info(f"PubMed search '{query[:60]}' → {len(pmids)} PMIDs")
            return pmids
        except Exception as exc:
            logger.error(f"PubMed esearch error: {exc}")
            return []

    def _efetch(self, pmids: list[str]) -> list[dict]:
        """Fetch full records for a list of PMIDs via eFetch XML."""
        self._rate_limit()
        params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        try:
            resp = self._session.get(EFETCH_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            return self._parse_articles_xml(resp.text)
        except Exception as exc:
            logger.error(f"PubMed efetch error: {exc}")
            return []

    def _parse_articles_xml(self, xml_text: str) -> list[dict]:
        articles = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.error(f"PubMed XML parse error: {exc}")
            return articles

        for article_elem in root.findall(".//PubmedArticle"):
            try:
                art = article_elem.find("MedlineCitation/Article")
                if art is None:
                    continue

                # PMID
                pmid_elem = article_elem.find("MedlineCitation/PMID")
                pmid = pmid_elem.text if pmid_elem is not None else ""

                # Title
                title_elem = art.find("ArticleTitle")
                title = "".join(title_elem.itertext()).strip() if title_elem is not None else ""

                # Abstract
                abstract_parts = art.findall(".//AbstractText")
                abstract = " ".join(
                    "".join(part.itertext()).strip() for part in abstract_parts
                )

                # Authors
                authors = []
                for author in art.findall(".//Author"):
                    last = author.findtext("LastName", "")
                    fore = author.findtext("ForeName", "")
                    if last:
                        authors.append(f"{last} {fore}".strip())

                # Journal
                journal = art.findtext("Journal/Title", "") or art.findtext(
                    "Journal/ISOAbbreviation", ""
                )

                # Year
                year_elem = art.find("Journal/JournalIssue/PubDate/Year")
                year = int(year_elem.text) if year_elem is not None and year_elem.text else None

                # Publication type (study design)
                pub_types = [
                    pt.text.lower()
                    for pt in art.findall(".//PublicationType")
                    if pt.text
                ]
                study_type = _infer_study_type(pub_types)

                # MeSH terms
                mesh_terms = [
                    mh.findtext("DescriptorName", "")
                    for mh in article_elem.findall(".//MeshHeading")
                ]

                # Citation approximation (not directly available without separate call)
                articles.append(
                    {
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract,
                        "authors": authors[:6],
                        "journal": journal,
                        "year": year,
                        "study_type": study_type,
                        "mesh_terms": [m for m in mesh_terms if m],
                        "pub_types": pub_types,
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                        "source": self.SOURCE_NAME,
                        "credibility": self.CREDIBILITY,
                    }
                )
            except Exception as exc:
                logger.debug(f"PubMed parse error for one article: {exc}")
                continue

        return articles

    def get_citations_count(self, pmid: str) -> int:
        """Approximate citation count via eLink pmc_refs."""
        self._rate_limit()
        params = {
            "dbfrom": "pubmed",
            "db": "pubmed",
            "id": pmid,
            "linkname": "pubmed_pubmed_citedin",
            "retmode": "json",
        }
        try:
            resp = self._session.get(ELINK_URL, params=params, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            link_sets = data.get("linksets", [{}])
            if not link_sets:
                return 0
            link_set_dbs = link_sets[0].get("linksetdbs", [{}])
            if not link_set_dbs:
                return 0
            return len(link_set_dbs[0].get("links", []))
        except Exception:
            return 0


def _infer_study_type(pub_types: list[str]) -> str:
    """Map PubMed publication types to GRADE-compatible study types."""
    combined = " ".join(pub_types)
    if "meta-analysis" in combined:
        return "meta-analysis"
    if "systematic review" in combined or "systematic" in combined:
        return "systematic-review"
    if "randomized controlled trial" in combined or "randomized" in combined:
        return "rct"
    if "clinical trial" in combined:
        return "rct"
    if "cohort" in combined:
        return "cohort"
    if "case-control" in combined or "case control" in combined:
        return "case-control"
    if "case report" in combined or "case reports" in combined:
        return "case-report"
    if "review" in combined:
        return "review"
    if "preprint" in combined:
        return "preprint"
    return "unknown"
