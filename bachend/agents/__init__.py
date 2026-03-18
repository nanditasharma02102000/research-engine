"""Agents package — 6 specialized medical research agents."""
from .base_agent import BaseAgent
from .literature_agent import LiteratureAgent
from .drug_discovery_agent import DrugDiscoveryAgent
from .clinical_trials_agent import ClinicalTrialsAgent
from .genomics_agent import GenomicsAgent
from .diagnostics_agent import DiagnosticsAgent
from .research_synthesis_agent import ResearchSynthesisAgent

__all__ = [
    "BaseAgent",
    "LiteratureAgent",
    "DrugDiscoveryAgent",
    "ClinicalTrialsAgent",
    "GenomicsAgent",
    "DiagnosticsAgent",
    "ResearchSynthesisAgent",
]
