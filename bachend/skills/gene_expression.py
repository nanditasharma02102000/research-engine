"""
Skill 10: Gene Expression Analysis — interprets gene expression patterns in disease context.
Uses UniProt protein data + PubMed literature + LLM genomics reasoning.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class GeneExpressionSkill(BaseSkill):
    """
    Gene expression pattern analysis for disease associations.
    Integrates UniProt protein function data with literature evidence.
    """

    skill_name = "gene_expression"
    skill_description = "Analyze gene expression patterns and disease associations"

    SYSTEM_PROMPT = """You are a molecular biologist and genomics expert.
Analyze gene expression data and interpret biological significance.
Consider: transcription factors, pathway regulation, disease mechanisms, therapeutic targets.
Return ONLY valid JSON."""

    def execute(
        self,
        genes: list[str],
        disease_context: str = "",
        include_pathways: bool = True,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        if not genes:
            return self._error_result("No gene names provided")

        # Fetch protein data for each gene from UniProt
        gene_profiles = {}
        for gene in genes[:8]:
            proteins = self.fetcher.uniprot.search_proteins(
                f"gene:{gene}", max_results=1
            )
            if proteins:
                gene_profiles[gene] = proteins[0]

        # Fetch literature on disease + gene context
        query = f"{' '.join(genes[:3])} gene expression {disease_context}".strip()
        literature = self.fetcher.pubmed.search(query, max_results=8)

        # Cross-reference with PubMed for clinical significance
        gene_disease_assoc = {}
        for gene in genes[:5]:
            gene_lit = self.fetcher.pubmed.search(
                f"{gene}[Gene Name] {disease_context}", max_results=3
            )
            if gene_lit:
                gene_disease_assoc[gene] = gene_lit[:2]

        # LLM interpretation
        interpretation = {}
        if self._llm_available():
            interpretation = self._interpret_expression(
                genes, gene_profiles, disease_context, literature
            )

        return self._base_result(
            genes=genes,
            disease_context=disease_context,
            gene_profiles={
                g: {
                    "protein": p.get("protein_name", ""),
                    "function": p.get("function", [])[:1],
                    "diseases": p.get("diseases", [])[:2],
                    "keywords": p.get("keywords", [])[:5],
                }
                for g, p in gene_profiles.items()
            },
            gene_disease_associations={
                g: [a.get("title", "")[:80] for a in arts]
                for g, arts in gene_disease_assoc.items()
            },
            supporting_literature=literature[:5],
            interpretation=interpretation,
        )

    def _interpret_expression(
        self,
        genes: list[str],
        profiles: dict,
        disease: str,
        literature: list[dict],
    ) -> dict:
        gene_text = "\n".join(
            f"- {g}: {profiles.get(g, {}).get('protein_name', 'unknown')} | "
            f"Keywords: {', '.join(profiles.get(g, {}).get('keywords', [])[:3])}"
            for g in genes[:5]
        )
        lit_titles = "\n".join(f"- {a.get('title','')[:80]}" for a in literature[:4])
        prompt = f"""Gene expression analysis in context of: "{disease}"

Genes and protein functions:
{gene_text}

Relevant literature:
{lit_titles}

Interpret the biological significance. Return JSON:
{{
  "pathway_involvement": ["pathway1", "pathway2"],
  "disease_mechanisms": ["mechanism1"],
  "therapeutic_targets": ["target1"],
  "expression_pattern": "upregulated|downregulated|mixed|unknown",
  "clinical_significance": "high|moderate|low",
  "research_implications": "what this means for research",
  "key_finding": "one sentence summary"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Gene expression LLM failed: {exc}")
            return {}
