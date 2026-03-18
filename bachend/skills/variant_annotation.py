"""Skill 12: Variant Annotation — clinical significance of genetic variants."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class VariantAnnotationSkill(BaseSkill):
    """
    Annotates genetic variants with clinical significance.
    Uses UniProt natural variants + literature + LLM interpretation.
    Relevant for pharmacogenomics and precision medicine.
    """

    skill_name = "variant_annotation"
    skill_description = "Annotate genetic variants with clinical and pharmacogenomic significance"

    SYSTEM_PROMPT = """You are a clinical geneticist and pharmacogenomics expert.
Annotate genetic variants with clinical significance following ACMG guidelines.
Consider: pathogenicity, disease association, drug response implications.
Classification: Pathogenic | Likely Pathogenic | VUS | Likely Benign | Benign
Return ONLY valid JSON."""

    def execute(
        self,
        gene: str,
        variant: str = "",
        clinical_context: str = "cancer",
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Get protein info from UniProt
        proteins = self.fetcher.uniprot.search_proteins(
            f"gene:{gene}", max_results=2
        )

        # Literature on gene variants
        query = f"{gene} {variant} variant mutation {clinical_context}".strip()
        literature = self.fetcher.pubmed.search(query, max_results=8)

        # Pharmacogenomics literature
        pgx_lit = self.fetcher.pubmed.search(
            f"{gene} pharmacogenomics drug response variant", max_results=5
        )

        # LLM annotation
        annotation = {}
        if self._llm_available():
            annotation = self._annotate_with_llm(
                gene, variant, proteins, literature, pgx_lit, clinical_context
            )
        else:
            annotation = self._basic_annotation(gene, variant, proteins)

        return self._base_result(
            gene=gene,
            variant=variant,
            clinical_context=clinical_context,
            protein_info=proteins[0] if proteins else None,
            annotation=annotation,
            supporting_literature=literature[:5],
            pharmacogenomics_literature=pgx_lit[:3],
        )

    def _annotate_with_llm(
        self, gene: str, variant: str, proteins: list,
        literature: list, pgx_lit: list, context: str
    ) -> dict:
        protein_text = ""
        if proteins:
            p = proteins[0]
            diseases = ", ".join(d.get("name", "")[:50] for d in p.get("diseases", [])[:3])
            protein_text = (
                f"Protein: {p.get('protein_name', '')} | "
                f"Known diseases: {diseases or 'none'} | "
                f"Keywords: {', '.join(p.get('keywords', [])[:5])}"
            )
        lit_text = "\n".join(f"- {a.get('title','')[:80]}" for a in literature[:4])
        pgx_text = "\n".join(f"- {a.get('title','')[:70]}" for a in pgx_lit[:3])

        prompt = f"""Annotate genetic variant:
Gene: {gene}
Variant: {variant or 'generic gene analysis'}
Clinical context: {context}
Protein info: {protein_text}

Literature:
{lit_text}

Pharmacogenomics:
{pgx_text}

Return JSON following ACMG guidelines:
{{
  "classification": "Pathogenic|Likely Pathogenic|VUS|Likely Benign|Benign|Unknown",
  "acmg_criteria_met": ["PM2", "PS1", etc],
  "disease_associations": ["disease1"],
  "drug_response_implications": [
    {{"drug": "name", "effect": "decreased efficacy|increased toxicity|normal", "recommendation": "action"}}
  ],
  "functional_impact": "description of molecular consequence",
  "clinical_significance": "high|moderate|low",
  "evidence_strength": "strong|moderate|weak|insufficient"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Variant annotation LLM failed: {exc}")
            return {}

    def _basic_annotation(self, gene: str, variant: str, proteins: list) -> dict:
        diseases = []
        if proteins:
            for d in proteins[0].get("diseases", [])[:3]:
                diseases.append(d.get("name", ""))
        return {
            "gene": gene,
            "variant": variant,
            "disease_associations": diseases,
            "classification": "VUS",
            "note": "Full annotation requires LLM. Protein disease associations listed.",
        }
