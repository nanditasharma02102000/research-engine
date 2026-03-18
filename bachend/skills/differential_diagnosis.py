"""Skill 14: Differential Diagnosis — symptom-to-disease probabilistic ranking."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class DifferentialDiagnosisSkill(BaseSkill):
    """
    Generate ranked differential diagnosis list from symptoms/findings.
    Integrates literature evidence with LLM clinical reasoning.
    """

    skill_name = "differential_diagnosis"
    skill_description = "Rank probable diagnoses from clinical symptoms and findings"

    SYSTEM_PROMPT = """You are an attending physician and clinical expert with subspecialty knowledge.
Construct differential diagnosis lists using Bayesian reasoning, base rates, and discriminating features.
Cite pathophysiological mechanisms. Flag red flags requiring urgent workup.
Return ONLY valid JSON."""

    def execute(
        self,
        symptoms: list[str],
        patient_context: dict | None = None,
        max_ddx: int = 8,
    ) -> dict:
        if not symptoms:
            return self._error_result("No symptoms provided")

        ctx = patient_context or {}
        symptom_str = "; ".join(symptoms)
        query = f"differential diagnosis {symptom_str}"

        # Search supporting literature
        literature = []
        if self.fetcher:
            try:
                results = self.fetcher.search_all_flat(query, max_per_source=4)
                literature = results[:12]
            except Exception as exc:
                logger.warning(f"Literature fetch failed: {exc}")

        # Wikipedia for disease background
        wiki_context = ""
        if self.fetcher:
            try:
                for term in symptoms[:2]:
                    entry = self.fetcher.wikipedia.get_summary(term)
                    if entry and entry.get("extract"):
                        wiki_context += entry["extract"][:400] + " "
            except Exception:
                pass

        # LLM differential
        if self._llm_available():
            ddx = self._build_ddx(symptoms, ctx, literature, wiki_context, max_ddx)
        else:
            ddx = _algorithmic_ddx(symptoms, max_ddx)

        # Identify red flags
        red_flags = _extract_red_flags(symptoms)

        return self._base_result(
            symptoms=symptoms,
            patient_context=ctx,
            differential_diagnosis=ddx,
            red_flags=red_flags,
            supporting_literature_count=len(literature),
        )

    def _build_ddx(
        self,
        symptoms: list[str],
        ctx: dict,
        literature: list[dict],
        wiki: str,
        max_ddx: int,
    ) -> list[dict]:
        lit_snippets = "\n".join(
            f"- [{r.get('source','')}] {r.get('title','')} | {str(r.get('abstract',''))[:120]}"
            for r in literature[:6]
        )
        age = ctx.get("age", "unknown")
        sex = ctx.get("sex", "unknown")
        hx = ctx.get("history", "none provided")

        prompt = f"""Clinical presentation:
Symptoms: {', '.join(symptoms)}
Patient: Age {age}, Sex {sex}
Relevant history: {hx}

Supporting evidence:
{lit_snippets}
{wiki[:300] if wiki else ''}

Generate a ranked differential diagnosis (top {max_ddx}).
Return JSON:
{{
  "differentials": [
    {{
      "rank": 1,
      "diagnosis": "...",
      "probability": "high|moderate|low",
      "supporting_features": ["feature1", "feature2"],
      "against_features": ["feature1"],
      "recommended_workup": ["test1", "test2"],
      "urgency": "emergent|urgent|routine"
    }}
  ],
  "most_likely": "top diagnosis name",
  "cannot_miss": ["diagnosis that must be ruled out regardless of probability"],
  "clinical_reasoning": "brief summary of reasoning process"
}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("differentials", [])
        except Exception as exc:
            logger.warning(f"DDx LLM failed: {exc}")
            return _algorithmic_ddx(symptoms, max_ddx)


def _algorithmic_ddx(symptoms: list[str], max_ddx: int) -> list[dict]:
    """Minimal rule-based DDx when LLM unavailable."""
    symptom_map = {
        "chest pain": [("Angina/ACS", "high"), ("GERD", "moderate"), ("PE", "moderate"), ("MSK", "low")],
        "dyspnea": [("Asthma", "high"), ("COPD", "moderate"), ("Heart failure", "moderate"), ("Anemia", "low")],
        "headache": [("Tension headache", "high"), ("Migraine", "high"), ("Meningitis", "low"), ("SAH", "low")],
        "fever": [("Infection (viral)", "high"), ("Infection (bacterial)", "moderate"), ("Inflammatory", "low")],
    }
    ddx = []
    for s in symptoms:
        sl = s.lower()
        for key, diagnoses in symptom_map.items():
            if key in sl:
                for diag, prob in diagnoses[:max_ddx]:
                    ddx.append({"diagnosis": diag, "probability": prob, "triggering_symptom": s})
    return ddx[:max_ddx] if ddx else [{"diagnosis": "Undetermined — insufficient data", "probability": "unknown"}]


def _extract_red_flags(symptoms: list[str]) -> list[str]:
    """Return clinically urgent symptoms from list."""
    red_flag_terms = [
        "chest pain", "syncope", "unilateral weakness", "sudden headache",
        "hemoptysis", "hematemesis", "melena", "altered consciousness",
        "stridor", "anaphylaxis", "sepsis", "high fever",
    ]
    flags = []
    for sym in symptoms:
        sl = sym.lower()
        for term in red_flag_terms:
            if term in sl:
                flags.append(sym)
                break
    return flags
