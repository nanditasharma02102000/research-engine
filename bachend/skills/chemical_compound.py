"""
Skill 5: Chemical Compound Analysis — molecular property analysis and drug-likeness assessment.
Uses ChEMBL + Lipinski Rule of Five + LLM pharmacology reasoning.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


# Lipinski's Rule of Five thresholds for oral bioavailability
LIPINSKI_RULES = {
    "molecular_weight": ("<=", 500, "Da"),
    "alogp": ("<=", 5.0, "LogP"),
    "hbd": ("<=", 5, "H-bond donors"),
    "hba": ("<=", 10, "H-bond acceptors"),
}


class ChemicalCompoundSkill(BaseSkill):
    """
    Chemical compound profiling and drug-likeness assessment.
    Combines ChEMBL bioactivity data with pharmacological property analysis.
    """

    skill_name = "chemical_compound"
    skill_description = "Analyze molecular properties, drug-likeness, bioactivity for compounds"

    SYSTEM_PROMPT = """You are a medicinal chemist and drug design expert.
Analyze molecular properties and predict pharmacological behavior.
Apply ADMET principles: Absorption, Distribution, Metabolism, Excretion, Toxicity.
Return ONLY valid JSON."""

    def execute(self, compound_name: str, analyze_targets: bool = True) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Search ChEMBL
        compounds = self.fetcher.chembl.search_compound(compound_name, max_results=3)
        if not compounds:
            return self._base_result(
                compound=compound_name,
                found=False,
                message=f"Compound '{compound_name}' not found in ChEMBL",
            )

        compound = compounds[0]
        chembl_id = compound.get("chembl_id", "")

        # Lipinski analysis
        lipinski = self._assess_lipinski(compound)

        # Get mechanisms and indications
        mechanisms = []
        indications = []
        bioactivities = []

        if chembl_id:
            mechanisms = self.fetcher.chembl.get_drug_mechanisms(chembl_id)
            indications = self.fetcher.chembl.get_drug_indications(chembl_id)
            if analyze_targets:
                bioactivities = self.fetcher.chembl.get_bioactivities(
                    compound_name, max_results=10
                )

        # LLM pharmacological insight
        pharmacology = {}
        if self._llm_available():
            pharmacology = self._pharmacological_insight(
                compound, mechanisms, indications, lipinski
            )

        return self._base_result(
            compound=compound,
            lipinski_assessment=lipinski,
            mechanisms=mechanisms,
            indications=indications[:5],
            bioactivities=bioactivities[:5],
            pharmacology=pharmacology,
            approval_status=_approval_status(compound),
        )

    def _assess_lipinski(self, compound: dict) -> dict:
        violations = 0
        rules = {}
        for prop, (op, threshold, unit) in LIPINSKI_RULES.items():
            value = compound.get(prop)
            if value is None:
                rules[prop] = {"value": None, "threshold": threshold, "pass": None}
                continue
            try:
                val = float(value)
                passed = val <= threshold if op == "<=" else val >= threshold
                if not passed:
                    violations += 1
                rules[prop] = {
                    "value": round(val, 2),
                    "threshold": threshold,
                    "unit": unit,
                    "pass": passed,
                }
            except (TypeError, ValueError):
                rules[prop] = {"value": value, "threshold": threshold, "pass": None}

        return {
            "rules": rules,
            "violations": violations,
            "drug_like": violations <= 1,
            "verdict": "Drug-like (oral bioavailability likely)" if violations <= 1 else f"Not drug-like ({violations} violations)",
        }

    def _pharmacological_insight(
        self, compound: dict, mechanisms: list, indications: list, lipinski: dict
    ) -> dict:
        mech_text = "; ".join(m.get("mechanism", "") for m in mechanisms[:3]) or "unknown"
        ind_text = "; ".join(i.get("indication", "") for i in indications[:3]) or "unknown"
        prompt = f"""Analyze this compound:
Name: {compound.get('name', 'unknown')}
Type: {compound.get('type', 'unknown')}
Max approval phase: {compound.get('max_phase', 0)}
Mechanisms: {mech_text}
Indications: {ind_text}
Drug-like: {lipinski.get('drug_like', 'unknown')} ({lipinski.get('violations', 0)} Lipinski violations)

Provide pharmacological analysis.
Return JSON: {{
  "pharmacological_class": "class name",
  "primary_target": "main target",
  "therapeutic_potential": "assessment",
  "admet_concerns": ["concern1", "concern2"],
  "development_stage": "preclinical|phase1|phase2|phase3|approved|withdrawn"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"ChemicalCompound LLM insight failed: {exc}")
            return {}


def _approval_status(compound: dict) -> str:
    phase = compound.get("max_phase", 0)
    status_map = {4: "FDA Approved", 3: "Phase 3 Clinical Trial",
                  2: "Phase 2 Clinical Trial", 1: "Phase 1 Clinical Trial",
                  0: "Preclinical / Research Only"}
    return status_map.get(int(phase) if str(phase).isdigit() else -1,
                          "Unknown approval status")
