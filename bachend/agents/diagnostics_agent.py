"""Diagnostics Agent — differential diagnosis, symptom clusters, biomarker interpretation."""
from __future__ import annotations
from .base_agent import BaseAgent
from ..skills.differential_diagnosis import DifferentialDiagnosisSkill
from ..skills.symptom_clusters import SymptomClustersSkill
from ..skills.biomarker_interpretation import BiomarkerInterpretationSkill


class DiagnosticsAgent(BaseAgent):
    """
    Agent 5/6: Clinical Diagnostics Intelligence
    Skills: differential_diagnosis, symptom_clusters, biomarker_interpretation
    Answers: What are the likely diagnoses? What pattern do these symptoms form?
             What do these lab values mean clinically?
    """

    agent_name = "DiagnosticsAgent"
    agent_description = (
        "Generates ranked differential diagnoses, identifies symptom cluster phenotypes, "
        "and interprets clinical biomarkers using evidence-based reference ranges and LLM reasoning."
    )

    def _register_skills(self) -> list:
        return [
            DifferentialDiagnosisSkill(self.ollama, self.fetcher),
            SymptomClustersSkill(self.ollama, self.fetcher),
            BiomarkerInterpretationSkill(self.ollama, self.fetcher),
        ]
