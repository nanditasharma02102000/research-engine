"""
Unified MedicalDataFetcher — single entry point to all 9 medical data sources.
Each source is instantiated once and cached.
"""
from __future__ import annotations

from typing import Optional
from loguru import logger

from .sources.pubmed_client import PubMedClient
from .sources.arxiv_client import ArXivClient
from .sources.europepmc_client import EuropePMCClient
from .sources.clinicaltrials_client import ClinicalTrialsClient
from .sources.openfda_client import OpenFDAClient
from .sources.uniprot_client import UniProtClient
from .sources.chembl_client import ChEMBLClient
from .sources.wikipedia_client import WikipediaClient
from .sources.semantic_scholar_client import SemanticScholarClient


class MedicalDataFetcher:
    """
    Unified gateway to all free medical APIs.
    
    Usage:
        fetcher = MedicalDataFetcher()
        papers = fetcher.search_literature("metformin diabetes", max_per_source=10)
        trials = fetcher.get_trials("type 2 diabetes")
        drug_info = fetcher.get_drug_profile("metformin")
    """

    def __init__(self):
        self.pubmed = PubMedClient()
        self.arxiv = ArXivClient()
        self.europepmc = EuropePMCClient()
        self.clinicaltrials = ClinicalTrialsClient()
        self.openfda = OpenFDAClient()
        self.uniprot = UniProtClient()
        self.chembl = ChEMBLClient()
        self.wikipedia = WikipediaClient()
        self.semantic_scholar = SemanticScholarClient()
        logger.info("MedicalDataFetcher: all 9 sources initialized")

    # ------------------------------------------------------------------
    # Literature aggregation
    # ------------------------------------------------------------------

    def search_literature(
        self,
        query: str,
        max_per_source: int = 10,
        include_arxiv: bool = True,
        include_wikipedia: bool = False,
    ) -> dict[str, list[dict]]:
        """
        Search all literature sources simultaneously (sequential due to rate limits).
        Returns dict keyed by source name.
        """
        results: dict[str, list[dict]] = {}

        logger.info(f"Fetching literature for: '{query}'")

        try:
            results["pubmed"] = self.pubmed.search(query, max_results=max_per_source)
        except Exception as exc:
            logger.warning(f"PubMed failed: {exc}")
            results["pubmed"] = []

        try:
            results["europepmc"] = self.europepmc.search(
                query, max_results=max_per_source, sort="CITED"
            )
        except Exception as exc:
            logger.warning(f"Europe PMC failed: {exc}")
            results["europepmc"] = []

        try:
            results["semantic_scholar"] = self.semantic_scholar.search(
                query,
                max_results=max_per_source,
                fields_of_study=["Medicine", "Biology"],
            )
        except Exception as exc:
            logger.warning(f"Semantic Scholar failed: {exc}")
            results["semantic_scholar"] = []

        if include_arxiv:
            try:
                results["arxiv"] = self.arxiv.search_medical_ai(
                    query, max_results=max_per_source
                )
            except Exception as exc:
                logger.warning(f"ArXiv failed: {exc}")
                results["arxiv"] = []

        if include_wikipedia:
            try:
                wiki = self.wikipedia.get_summary(query)
                results["wikipedia"] = [wiki] if wiki else []
            except Exception as exc:
                logger.warning(f"Wikipedia failed: {exc}")
                results["wikipedia"] = []

        total = sum(len(v) for v in results.values())
        logger.info(f"Literature fetch complete: {total} records from {len(results)} sources")
        return results

    def search_all_flat(self, query: str, max_per_source: int = 10) -> list[dict]:
        """Return flat list of all articles from all literature sources."""
        source_results = self.search_literature(query, max_per_source=max_per_source)
        flat = []
        for articles in source_results.values():
            flat.extend(articles)
        return flat

    # ------------------------------------------------------------------
    # Clinical trial retrieval
    # ------------------------------------------------------------------

    def get_trials(
        self,
        condition: str,
        max_results: int = 15,
        status: Optional[str] = None,
    ) -> list[dict]:
        """Get clinical trials for a condition."""
        try:
            return self.clinicaltrials.search_by_condition(
                condition, max_results=max_results
            )
        except Exception as exc:
            logger.warning(f"ClinicalTrials failed: {exc}")
            return []

    # ------------------------------------------------------------------
    # Drug profile — all drug-related sources combined
    # ------------------------------------------------------------------

    def get_drug_profile(self, drug_name: str) -> dict:
        """
        Comprehensive drug profile from ChEMBL + OpenFDA.
        Returns: compound info, mechanisms, indications, adverse events.
        """
        profile: dict = {"drug_name": drug_name}

        try:
            compounds = self.chembl.search_compound(drug_name, max_results=3)
            if compounds:
                profile["compound"] = compounds[0]
                chembl_id = compounds[0].get("chembl_id", "")
                if chembl_id:
                    profile["mechanisms"] = self.chembl.get_drug_mechanisms(chembl_id)
                    profile["indications"] = self.chembl.get_drug_indications(chembl_id)
        except Exception as exc:
            logger.warning(f"ChEMBL drug profile failed: {exc}")

        try:
            profile["adverse_event_summary"] = self.openfda.get_adverse_event_summary(drug_name)
            label = self.openfda.get_drug_label(drug_name)
            if label:
                profile["fda_label"] = label
        except Exception as exc:
            logger.warning(f"OpenFDA drug profile failed: {exc}")

        return profile

    # ------------------------------------------------------------------
    # Protein / genomics
    # ------------------------------------------------------------------

    def get_disease_proteins(self, disease: str, max_results: int = 10) -> list[dict]:
        """Get proteins associated with a disease from UniProt."""
        try:
            return self.uniprot.get_disease_proteins(disease, max_results=max_results)
        except Exception as exc:
            logger.warning(f"UniProt disease proteins failed: {exc}")
            return []

    def get_protein(self, accession: str) -> Optional[dict]:
        try:
            return self.uniprot.get_protein(accession)
        except Exception as exc:
            logger.warning(f"UniProt get protein failed: {exc}")
            return None

    # ------------------------------------------------------------------
    # Source health check
    # ------------------------------------------------------------------

    def ping_sources(self) -> dict[str, bool]:
        """Quick health check of all sources — makes 1 lightweight call each."""
        import requests

        def _check(url: str) -> bool:
            try:
                r = requests.get(url, timeout=5)
                return r.status_code < 500
            except Exception:
                return False

        return {
            "pubmed": _check("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=aspirin&retmax=1&retmode=json"),
            "europepmc": _check("https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=aspirin&pageSize=1&format=json"),
            "semantic_scholar": _check("https://api.semanticscholar.org/graph/v1/paper/search?query=aspirin&limit=1"),
            "arxiv": _check("http://export.arxiv.org/api/query?search_query=all:medicine&start=0&max_results=1"),
            "clinicaltrials": _check("https://clinicaltrials.gov/api/v2/studies?query.term=diabetes&pageSize=1&format=json"),
            "openfda": _check("https://api.fda.gov/drug/event.json?search=patient.drug.medicinalproduct:aspirin&limit=1"),
            "uniprot": _check("https://rest.uniprot.org/uniprotkb/search?query=BRCA1&format=json&size=1"),
            "chembl": _check("https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__icontains=aspirin&limit=1"),
            "wikipedia": _check("https://en.wikipedia.org/api/rest_v1/page/summary/Aspirin"),
        }
