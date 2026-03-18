"""Medical Skills package — 18 specialized clinical reasoning modules."""
from .pubmed_search import PubMedSearchSkill
from .evidence_synthesis import EvidenceSynthesisSkill
from .systematic_review import SystematicReviewSkill
from .drug_interaction import DrugInteractionSkill
from .chemical_compound import ChemicalCompoundSkill
from .drug_repurposing import DrugRepurposingSkill
from .trial_matcher import TrialMatcherSkill
from .protocol_analysis import ProtocolAnalysisSkill
from .outcome_extraction import OutcomeExtractionSkill
from .gene_expression import GeneExpressionSkill
from .pathway_analysis import PathwayAnalysisSkill
from .variant_annotation import VariantAnnotationSkill
from .adverse_event import AdverseEventSkill
from .differential_diagnosis import DifferentialDiagnosisSkill
from .symptom_clusters import SymptomClustersSkill
from .biomarker_interpretation import BiomarkerInterpretationSkill
from .grade_evidence import GradeEvidenceSkill
from .research_gap import ResearchGapSkill

__all__ = [
    # Literature (3)
    "PubMedSearchSkill",
    "EvidenceSynthesisSkill",
    "SystematicReviewSkill",
    # Drug Discovery (3)
    "DrugInteractionSkill",
    "ChemicalCompoundSkill",
    "DrugRepurposingSkill",
    # Clinical Trials (3)
    "TrialMatcherSkill",
    "ProtocolAnalysisSkill",
    "OutcomeExtractionSkill",
    # Genomics (4)
    "GeneExpressionSkill",
    "PathwayAnalysisSkill",
    "VariantAnnotationSkill",
    "AdverseEventSkill",
    # Diagnostics (3)
    "DifferentialDiagnosisSkill",
    "SymptomClustersSkill",
    "BiomarkerInterpretationSkill",
    # Research Synthesis (2 - the agent with exactly 2 skills)
    "GradeEvidenceSkill",
    "ResearchGapSkill",
]
