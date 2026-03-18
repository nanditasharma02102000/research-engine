"""Literature Agent — PubMed search, evidence synthesis, systematic review."""
from __future__ import annotations
from .base_agent import BaseAgent
from ..skills.pubmed_search import PubMedSearchSkill
from ..skills.evidence_synthesis import EvidenceSynthesisSkill
from ..skills.systematic_review import SystematicReviewSkill


class LiteratureAgent(BaseAgent):
    """
    Agent 1/6: Medical Literature Intelligence
    Skills: pubmed_search, evidence_synthesis, systematic_review
    Answers: What does the evidence say? How strong is that evidence?
    """

    agent_name = "LiteratureAgent"
    agent_description = (
        "Searches and synthesizes peer-reviewed medical literature from PubMed, "
        "Europe PMC, Semantic Scholar, and ArXiv. Performs evidence-based synthesis "
        "and systematic review methodology."
    )

    def _register_skills(self) -> list:
        return [
            PubMedSearchSkill(self.ollama, self.fetcher),
            EvidenceSynthesisSkill(self.ollama, self.fetcher),
            SystematicReviewSkill(self.ollama, self.fetcher),
        ]
