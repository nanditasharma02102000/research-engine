"""Research Synthesis Agent — GRADE evidence + research gap mining (exactly 2 skills)."""
from __future__ import annotations
from .base_agent import BaseAgent
from ..skills.grade_evidence import GradeEvidenceSkill
from ..skills.research_gap import ResearchGapSkill


class ResearchSynthesisAgent(BaseAgent):
    """
    Agent 6/6: Research Synthesis & Knowledge Synthesis
    Skills: grade_evidence, research_gap  ← EXACTLY 2 SKILLS
    Answers: How strong is the evidence on X? Where are the knowledge voids?
    Generates actionable research roadmaps and GRADE summary tables.
    """

    agent_name = "ResearchSynthesisAgent"
    agent_description = (
        "Applies GRADE methodology to rate evidence quality and recommendation strength. "
        "Mines research gaps across temporal, population, density, and LLM-semantic dimensions."
    )

    def _register_skills(self) -> list:
        # Exactly 2 skills — this is the "1 agent with 2 skills" requirement
        return [
            GradeEvidenceSkill(self.ollama, self.fetcher),
            ResearchGapSkill(self.ollama, self.fetcher),
        ]
