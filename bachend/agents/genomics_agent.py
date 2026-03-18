"""Genomics Agent — gene expression, pathway analysis, variant annotation, adverse events."""
from __future__ import annotations
from .base_agent import BaseAgent
from ..skills.gene_expression import GeneExpressionSkill
from ..skills.pathway_analysis import PathwayAnalysisSkill
from ..skills.variant_annotation import VariantAnnotationSkill
from ..skills.adverse_event import AdverseEventSkill


class GenomicsAgent(BaseAgent):
    """
    Agent 4/6: Genomics & Molecular Biology (4 skills)
    Skills: gene_expression, pathway_analysis, variant_annotation, adverse_event
    Answers: What does this gene do? What pathway? Is this variant pathogenic?
             What adverse events have been reported?
    """

    agent_name = "GenomicsAgent"
    agent_description = (
        "Analyzes gene expression, molecular pathways, genetic variant pathogenicity, "
        "and drug adverse event signals using UniProt, ChEMBL, OpenFDA, and PubMed."
    )

    def _register_skills(self) -> list:
        return [
            GeneExpressionSkill(self.ollama, self.fetcher),
            PathwayAnalysisSkill(self.ollama, self.fetcher),
            VariantAnnotationSkill(self.ollama, self.fetcher),
            AdverseEventSkill(self.ollama, self.fetcher),
        ]
