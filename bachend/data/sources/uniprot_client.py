"""
UniProt REST API client — free, no auth required.
https://www.uniprot.org/help/api
The world's most comprehensive, high-quality protein database.
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


UNIPROT_BASE = "https://rest.uniprot.org"


class UniProtClient:
    """
    UniProt — universal protein knowledgebase.
    Covers: protein function, disease association, pathways, interactions,
    gene names, sequences, variants, GO terms.
    """

    SOURCE_NAME = "uniprot"
    CREDIBILITY = 0.93

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "MedicalResearchEngine/1.0",
            "Accept": "application/json",
        })
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        self._last_request = time.time()

    def search_proteins(
        self,
        query: str,
        organism: str = "human",
        max_results: int = 10,
        reviewed_only: bool = True,
    ) -> list[dict]:
        """
        Search UniProtKB for proteins.
        reviewed_only=True → SwissProt (manually curated, high reliability).
        """
        self._rate_limit()
        full_query = query
        if organism == "human":
            full_query += " AND (organism_id:9606)"
        if reviewed_only:
            full_query += " AND (reviewed:true)"

        params = {
            "query": full_query,
            "format": "json",
            "size": min(max_results, 500),
            "fields": (
                "accession,id,gene_names,organism_name,protein_name,"
                "cc_function,cc_disease,keyword,go,length,mass"
            ),
        }
        try:
            resp = self._session.get(
                f"{UNIPROT_BASE}/uniprotkb/search",
                params=params,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            proteins = [self._parse_protein(r) for r in results]
            logger.info(f"UniProt '{query[:60]}' → {len(proteins)} proteins")
            return proteins
        except Exception as exc:
            logger.error(f"UniProt search error: {exc}")
            return []

    def get_protein(self, accession: str) -> Optional[dict]:
        """Fetch a single protein by UniProt accession (e.g. 'P04637' for TP53)."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{UNIPROT_BASE}/uniprotkb/{accession}",
                params={"format": "json"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return self._parse_protein(resp.json())
        except Exception as exc:
            logger.error(f"UniProt get {accession} error: {exc}")
            return None

    def get_disease_proteins(self, disease: str, max_results: int = 15) -> list[dict]:
        """Find proteins associated with a specific disease."""
        return self.search_proteins(
            f"({disease}) AND (cc_disease:*)",
            max_results=max_results,
        )

    def get_drug_targets(self, drug_name: str, max_results: int = 10) -> list[dict]:
        """Find protein targets for a given drug."""
        return self.search_proteins(
            f"({drug_name}) AND (cc_interaction:*)",
            max_results=max_results,
        )

    def _parse_protein(self, r: dict) -> dict:
        # Extract diseases
        diseases = []
        for comment in r.get("comments", []):
            if comment.get("commentType") == "DISEASE":
                d = comment.get("disease", {})
                if d.get("diseaseId"):
                    diseases.append({
                        "id": d.get("diseaseId", ""),
                        "name": d.get("description", ""),
                        "acronym": d.get("acronym", ""),
                    })

        # Extract functions
        functions = []
        for comment in r.get("comments", []):
            if comment.get("commentType") == "FUNCTION":
                for text in comment.get("texts", []):
                    functions.append(text.get("value", ""))

        # Gene names
        gene_names = []
        for gene in r.get("genes", []):
            name = gene.get("geneName", {}).get("value", "")
            if name:
                gene_names.append(name)
            for syn in gene.get("synonyms", []):
                sv = syn.get("value", "")
                if sv and sv not in gene_names:
                    gene_names.append(sv)

        # Keywords
        keywords = [kw.get("name", "") for kw in r.get("keywords", [])]

        # GO terms
        go_terms = []
        for xref in r.get("uniProtKBCrossReferences", []):
            if xref.get("database") == "GO":
                for prop in xref.get("properties", []):
                    if prop.get("key") == "GoTerm":
                        go_terms.append(prop.get("value", ""))

        protein_desc = r.get("proteinDescription", {})
        recommended = protein_desc.get("recommendedName", {})
        full_name = recommended.get("fullName", {}).get("value", "")
        alt_names = [
            n.get("fullName", {}).get("value", "")
            for n in protein_desc.get("alternativeNames", [])
            if isinstance(n, dict)
        ]

        return {
            "accession": r.get("primaryAccession", ""),
            "entry_name": r.get("uniProtkbId", ""),
            "protein_name": full_name,
            "alt_names": alt_names[:3],
            "gene_names": gene_names[:5],
            "organism": r.get("organism", {}).get("scientificName", ""),
            "function": functions[:2],
            "diseases": diseases,
            "keywords": keywords[:10],
            "go_terms": [t for t in go_terms if t][:10],
            "sequence_length": r.get("sequence", {}).get("length", 0),
            "url": f"https://www.uniprot.org/uniprotkb/{r.get('primaryAccession', '')}",
            "source": self.SOURCE_NAME,
            "credibility": self.CREDIBILITY,
        }
