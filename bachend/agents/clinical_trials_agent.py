"""Clinical Trials Agent — trial matching, protocol analysis, outcome extraction."""
from __future__ import annotations
from .base_agent import BaseAgent
from ..skills.trial_matcher import TrialMatcherSkill
from ..skills.protocol_analysis import ProtocolAnalysisSkill
from ..skills.outcome_extraction import OutcomeExtractionSkill


class ClinicalTrialsAgent(BaseAgent):
    """
    Agent 3/6: Clinical Trials Intelligence
    Skills: trial_matcher, protocol_analysis, outcome_extraction
    Answers: What trials match this patient? How rigorous is this trial protocol?
    """

    agent_name = "ClinicalTrialsAgent"
    agent_description = (
        "Matches patients to relevant clinical trials, analyzes trial protocols for bias risk, "
        "and extracts primary/secondary outcomes from ClinicalTrials.gov and literature."
    )

    def _register_skills(self) -> list:
        return [
            TrialMatcherSkill(self.ollama, self.fetcher),
            ProtocolAnalysisSkill(self.ollama, self.fetcher),
            OutcomeExtractionSkill(self.ollama, self.fetcher),
        ]
