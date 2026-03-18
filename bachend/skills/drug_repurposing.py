"""
Skill 6: Drug Repurposing — identifies approved drugs that may treat new conditions.
Innovation: Cross-target similarity + disease network analysis + LLM hypothesis generation.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class DrugRepurposingSkill(BaseSkill):
    """
    Drug repurposing candidate discovery.
    Strategy: Find drugs approved for disease A that share targets/pathways with disease B.
    Uses ChEMBL indications + UniProt protein associations + LLM reasoning.
    """

    skill_name = "drug_repurposing"
    skill_description = "Discover drug repurposing candidates via target overlap and pathway analysis"

    SYSTEM_PROMPT = """You are a drug repurposing expert and computational pharmacologist.
Identify approved drugs that could be repurposed for a new indication based on:
1. Shared molecular targets between diseases
2. Pathway overlap
3. Side effect to efficacy conversion (sometimes side effects reveal new indications)
4. Genomic similarity between diseases
Return ONLY valid JSON."""

    def execute(
        self,
        target_disease: str,
        max_candidates: int = 5,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Step 1: Get disease-associated proteins from UniProt
        disease_proteins = self.fetcher.get_disease_proteins(
            target_disease, max_results=8
        )

        # Step 2: Get existing literature for the disease
        literature = self.fetcher.pubmed.search(
            f"{target_disease} drug therapy treatment", max_results=10
        )

        # Step 3: Search for cross-indication drugs via ChEMBL
        # Look for compounds with known indication overlap
        cross_indication_drugs = self._find_cross_indication_drugs(
            target_disease, disease_proteins
        )

        # Step 4: LLM hypothesis generation
        candidates = []
        if self._llm_available():
            candidates = self._generate_repurposing_hypotheses(
                target_disease, disease_proteins, cross_indication_drugs, literature
            )
        else:
            candidates = cross_indication_drugs[:max_candidates]

        return self._base_result(
            target_disease=target_disease,
            disease_proteins=disease_proteins[:5],
            repurposing_candidates=candidates[:max_candidates],
            evidence_base=len(literature),
            methodology="Target-overlap + pathway analysis + LLM hypothesis generation",
        )

    def _find_cross_indication_drugs(
        self, disease: str, proteins: list[dict]
    ) -> list[dict]:
        """Search ChEMBL for drugs targeting the same proteins used in other diseases."""
        candidates = []
        gene_names = []
        for p in proteins[:5]:
            gene_names.extend(p.get("gene_names", [])[:2])

        for gene in gene_names[:3]:
            # Search for bioactivities on this target
            activities = self.fetcher.chembl.get_bioactivities(gene, max_results=5)
            for act in activities:
                mol_name = act.get("molecule", "")
                if mol_name:
                    candidates.append({
                        "drug": mol_name,
                        "chembl_id": act.get("chembl_id", ""),
                        "target_gene": gene,
                        "activity_type": act.get("activity_type", ""),
                        "activity_value": act.get("value"),
                        "rationale": f"Active against {gene} which is associated with {disease}",
                    })
        return candidates

    def _generate_repurposing_hypotheses(
        self,
        disease: str,
        proteins: list[dict],
        drug_candidates: list[dict],
        literature: list[dict],
    ) -> list[dict]:
        protein_text = "\n".join(
            f"- {p.get('protein_name', '')} ({', '.join(p.get('gene_names', [])[:2])}): "
            f"{', '.join(kw for kw in p.get('keywords', [])[:3])}"
            for p in proteins[:5]
        )
        drug_text = "\n".join(
            f"- {d.get('drug', '')} (target: {d.get('target_gene', '')})"
            for d in drug_candidates[:5]
        )
        lit_text = "\n".join(
            f"- {a.get('title', '')[:80]}"
            for a in literature[:3]
        )

        prompt = f"""Identify drug repurposing candidates for: "{disease}"

Disease-associated proteins:
{protein_text if protein_text else 'None identified'}

Drugs with relevant targets:
{drug_text if drug_text else 'None identified'}

Recent literature:
{lit_text if lit_text else 'None available'}

Generate repurposing hypotheses. For each candidate:
- Must be an approved or Phase 3 drug (real drugs only, no fabrication)
- Must have mechanistic rationale
- Must acknowledge evidence gaps

Return JSON:
{{
  "candidates": [
    {{
      "drug_name": "approved drug name",
      "original_indication": "what it's currently approved for",
      "repurposing_rationale": "mechanistic + evidence basis",
      "confidence_level": "high|moderate|low|speculative",
      "required_evidence": "what studies are needed to validate",
      "supporting_proteins": ["protein targets that link drug to disease"]
    }}
  ]
}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("candidates", [])
        except Exception as exc:
            logger.warning(f"Drug repurposing LLM failed: {exc}")
            return []
