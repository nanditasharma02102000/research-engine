"""
Skill 4: Drug Interaction — identifies clinically significant drug-drug interactions.
Uses OpenFDA adverse event data + ChEMBL mechanism data + LLM reasoning.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class DrugInteractionSkill(BaseSkill):
    """
    Drug-drug interaction analysis.
    Uses FDA FAERS data + clinical pharmacology through LLM.
    Severity classification: Contraindicated | Major | Moderate | Minor
    """

    skill_name = "drug_interaction"
    skill_description = "Analyze drug-drug interactions using FDA data and mechanistic reasoning"

    SYSTEM_PROMPT = """You are a clinical pharmacologist specializing in drug interactions.
Analyze potential drug-drug interactions using pharmacokinetic and pharmacodynamic principles.
Consider: CYP450 metabolism, protein binding, QT prolongation, bleeding risk, CNS effects.
Use severity classification: Contraindicated | Major | Moderate | Minor | Unknown
Return ONLY valid JSON."""

    def execute(
        self,
        drug_a: str,
        drug_b: str = "",
        drug_list: list = None,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        drugs = [drug_a]
        if drug_b:
            drugs.append(drug_b)
        if drug_list:
            drugs.extend(drug_list)
        drugs = list(set(d.strip() for d in drugs if d.strip()))

        if len(drugs) < 2:
            return self._error_result("At least 2 drugs required for interaction analysis")

        # Gather drug profiles for each drug
        profiles = {}
        for drug in drugs[:5]:  # Limit to 5 drugs max
            profiles[drug] = self.fetcher.get_drug_profile(drug)

        # Get adverse events for each drug
        ae_data = {}
        for drug in drugs[:3]:
            ae_summary = self.fetcher.openfda.get_adverse_event_summary(drug)
            if ae_summary:
                ae_data[drug] = ae_summary

        # LLM interaction analysis
        interactions = []
        if self._llm_available():
            interactions = self._analyze_interactions_llm(drugs, profiles, ae_data)
        else:
            interactions = self._screen_interactions_basic(drugs, profiles)

        return self._base_result(
            drugs=drugs,
            drug_profiles={d: {k: v for k, v in p.items()
                               if k in ["compound", "mechanisms", "indications"]}
                           for d, p in profiles.items()},
            interactions=interactions,
            clinical_recommendation=(
                self._clinical_rec(interactions) if interactions else
                "Unable to determine — consult clinical pharmacist"
            ),
        )

    def _analyze_interactions_llm(
        self, drugs: list[str], profiles: dict, ae_data: dict
    ) -> list[dict]:
        drug_info = ""
        for drug in drugs:
            profile = profiles.get(drug, {})
            compound = profile.get("compound", {})
            mechs = profile.get("mechanisms", [])
            mech_text = "; ".join(m.get("mechanism", "") for m in mechs[:2])
            drug_info += f"\n{drug}: {mech_text or 'mechanism unknown'}"

        ae_text = ""
        for drug, ae in ae_data.items():
            top = [r["reaction"] for r in ae.get("top_reactions", [])[:3]]
            ae_text += f"\n{drug} adverse events: {', '.join(top)}"

        prompt = f"""Analyze drug-drug interactions for: {', '.join(drugs)}

Drug mechanisms:{drug_info}
Adverse event profiles:{ae_text}

For each pair, assess:
1. Interaction type (PK/PD/both)
2. Severity (Contraindicated/Major/Moderate/Minor/Unknown)
3. Mechanism
4. Clinical management

Return JSON:
{{
  "interactions": [
    {{
      "drug_a": "name",
      "drug_b": "name",
      "severity": "Major",
      "mechanism": "explanation",
      "clinical_effect": "what happens clinically",
      "management": "what to do",
      "evidence_quality": "high/moderate/low"
    }}
  ]
}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("interactions", [])
        except Exception as exc:
            logger.warning(f"Drug interaction LLM failed: {exc}")
            return []

    def _screen_interactions_basic(self, drugs: list[str], profiles: dict) -> list[dict]:
        """Basic keyword-based interaction screening without LLM."""
        known_interactions = {
            ("warfarin", "aspirin"): {"severity": "Major", "mechanism": "Increased bleeding risk via additive antiplatelet + anticoagulant effects"},
            ("metformin", "alcohol"): {"severity": "Major", "mechanism": "Risk of lactic acidosis"},
            ("ssri", "maoi"): {"severity": "Contraindicated", "mechanism": "Serotonin syndrome risk"},
            ("statin", "amiodarone"): {"severity": "Major", "mechanism": "Increased statin myopathy risk via CYP3A4 inhibition"},
        }
        interactions = []
        drug_lower = [d.lower() for d in drugs]
        for (d1, d2), interaction in known_interactions.items():
            if any(d1 in dl for dl in drug_lower) and any(d2 in dl for dl in drug_lower):
                interactions.append({
                    "drug_a": d1,
                    "drug_b": d2,
                    **interaction,
                    "evidence_quality": "moderate",
                    "management": "Monitor closely or consider alternative",
                })
        return interactions

    def _clinical_rec(self, interactions: list[dict]) -> str:
        if not interactions:
            return "No significant interactions identified"
        severities = [i.get("severity", "Unknown") for i in interactions]
        if "Contraindicated" in severities:
            return "CONTRAINDICATED combination detected — do not use together"
        if "Major" in severities:
            return "MAJOR interaction(s) present — clinical monitoring required"
        if "Moderate" in severities:
            return "Moderate interaction(s) — consider dose adjustment or monitoring"
        return "Minor interactions only — standard precautions apply"
