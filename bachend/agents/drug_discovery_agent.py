"""Drug Discovery Agent — drug interactions, compound analysis, repurposing."""
from __future__ import annotations
from .base_agent import BaseAgent
from ..skills.drug_interaction import DrugInteractionSkill
from ..skills.chemical_compound import ChemicalCompoundSkill
from ..skills.drug_repurposing import DrugRepurposingSkill


class DrugDiscoveryAgent(BaseAgent):
    """
    Agent 2/6: Drug Discovery & Pharmacology
    Skills: drug_interaction, chemical_compound, drug_repurposing
    Answers: How does this drug work? What does it interact with? Can it treat other diseases?
    """

    agent_name = "DrugDiscoveryAgent"
    agent_description = (
        "Analyzes drug-drug interactions, compound bioactivity, and repurposing opportunities "
        "using ChEMBL, UniProt, OpenFDA, and PubMed data."
    )

    def _register_skills(self) -> list:
        return [
            DrugInteractionSkill(self.ollama, self.fetcher),
            ChemicalCompoundSkill(self.ollama, self.fetcher),
            DrugRepurposingSkill(self.ollama, self.fetcher),
        ]
