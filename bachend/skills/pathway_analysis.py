"""Skill 11: Pathway Analysis — molecular pathway mapping for disease mechanisms."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class PathwayAnalysisSkill(BaseSkill):
    """
    Maps disease-relevant molecular pathways using UniProt GO terms + literature.
    Identifies druggable nodes and bottleneck targets in pathways.
    """

    skill_name = "pathway_analysis"
    skill_description = "Map molecular pathways and identify druggable targets"

    SYSTEM_PROMPT = """You are a systems biologist and pathway analysis expert.
Map molecular pathways relevant to disease and identify therapeutic intervention points.
Use established pathway databases: KEGG, Reactome, GO (Gene Ontology).
Return ONLY valid JSON."""

    def execute(self, disease: str, genes: list[str] = None) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Get proteins associated with the disease
        proteins = self.fetcher.get_disease_proteins(disease, max_results=10)

        # Collect GO terms and keywords as pathway proxies
        go_term_map: dict[str, list[str]] = {}
        keyword_map: dict[str, list[str]] = {}
        for p in proteins:
            pname = p.get("protein_name", p.get("entry_name", "?"))
            go_term_map[pname] = p.get("go_terms", [])[:5]
            keyword_map[pname] = p.get("keywords", [])[:5]

        # Extract pathway names from GO terms
        pathways = _extract_pathways(go_term_map)

        # Literature on pathways
        lit = self.fetcher.pubmed.search(
            f"{disease} molecular pathway signaling mechanism", max_results=8
        )

        # LLM pathway mapping
        pathway_map = {}
        if self._llm_available():
            pathway_map = self._map_pathways_llm(disease, proteins, pathways, lit)

        return self._base_result(
            disease=disease,
            proteins_analyzed=len(proteins),
            pathways_identified=pathways,
            go_term_analysis=go_term_map,
            keyword_network=keyword_map,
            pathway_interpretation=pathway_map,
            literature_support=lit[:5],
        )

    def _map_pathways_llm(
        self, disease: str, proteins: list[dict], pathways: list[str], literature: list[dict]
    ) -> dict:
        protein_text = "\n".join(
            f"- {p.get('protein_name','?')} ({', '.join(p.get('gene_names',[])[:2])})"
            for p in proteins[:6]
        )
        pathway_text = "\n".join(f"- {pw}" for pw in pathways[:8])
        lit_text = "\n".join(f"- {a.get('title','')[:80]}" for a in literature[:4])

        prompt = f"""Map molecular pathways for: "{disease}"

Involved proteins:
{protein_text}

Identified pathways (from GO terms):
{pathway_text}

Literature:
{lit_text}

Return JSON:
{{
  "primary_pathways": ["pathway1 (e.g. PI3K/AKT/mTOR)"],
  "druggable_targets": [
    {{"target": "protein name", "druggability": "high|moderate|low", "existing_drugs": ["drug1"]}}
  ],
  "pathway_cross_talk": ["pathway interactions"],
  "therapeutic_strategy": "overview of intervention approach",
  "biomarker_candidates": ["potential biomarkers from pathway"]
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Pathway analysis LLM failed: {exc}")
            return {}


def _extract_pathways(go_term_map: dict) -> list[str]:
    """Extract pathway names from GO biological process terms."""
    pathways = set()
    pathway_keywords = [
        "signaling", "pathway", "biosynthesis", "metabolism",
        "regulation", "cascade", "process", "cycle",
    ]
    for go_terms in go_term_map.values():
        for term in go_terms:
            term_lower = term.lower()
            if any(kw in term_lower for kw in pathway_keywords):
                # Clean up GO term format "P:term name"
                clean = term.split(":", 1)[-1].strip()
                pathways.add(clean)
    return sorted(list(pathways))[:15]
