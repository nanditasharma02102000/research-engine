"""Skill 13: Adverse Event Analysis — FDA FAERS signal detection and causality assessment."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class AdverseEventSkill(BaseSkill):
    """
    Adverse drug event signal detection from FDA FAERS data.
    Applies: Reporting Odds Ratio (ROR) proxy, WHO-UMC causality categories.
    """

    skill_name = "adverse_event"
    skill_description = "Detect adverse drug event signals from FDA FAERS data"

    SYSTEM_PROMPT = """You are a pharmacovigilance expert and clinical safety physician.
Analyze adverse drug event data using disproportionality analysis and causality assessment.
Apply WHO-UMC causality criteria and CTCAE grading where applicable.
Return ONLY valid JSON."""

    def execute(
        self,
        drug: str,
        compare_drug: str = "",
        signal_threshold: int = 5,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Get adverse event summary from FDA FAERS
        ae_summary = self.fetcher.openfda.get_adverse_event_summary(drug)

        # Get individual AE reports for detailed analysis
        ae_reports = self.fetcher.openfda.get_drug_adverse_events(drug, max_results=20)

        # Compare drug AEs if provided
        compare_summary = {}
        if compare_drug:
            compare_summary = self.fetcher.openfda.get_adverse_event_summary(compare_drug)

        # Get drug label for expected AEs
        drug_label = self.fetcher.openfda.get_drug_label(drug)

        # Signal detection — identify disproportionate reactions
        signals = _detect_signals(ae_summary, signal_threshold)

        # Serious vs. non-serious
        serious_count = sum(1 for r in ae_reports if r.get("serious"))
        total = len(ae_reports)

        # LLM causality assessment
        causality_assessment = {}
        if self._llm_available() and ae_summary:
            causality_assessment = self._assess_causality(
                drug, ae_summary, signals, drug_label, compare_summary
            )

        return self._base_result(
            drug=drug,
            compare_drug=compare_drug or None,
            total_reports_sampled=total,
            serious_reports=serious_count,
            serious_rate=round(serious_count / max(total, 1), 3),
            top_reactions=ae_summary.get("top_reactions", [])[:10],
            detected_signals=signals,
            compare_top_reactions=compare_summary.get("top_reactions", [])[:5],
            drug_label_warnings=drug_label.get("warnings", "")[:300] if drug_label else "",
            causality_assessment=causality_assessment,
        )

    def _assess_causality(
        self, drug: str, ae_summary: dict, signals: list, label: dict, compare: dict
    ) -> dict:
        top_rxns = [r["reaction"] for r in ae_summary.get("top_reactions", [])[:8]]
        signal_rxns = [s["reaction"] for s in signals[:5]]
        label_warnings = (label or {}).get("warnings", "")[:300] if label else ""
        compare_rxns = [r["reaction"] for r in compare.get("top_reactions", [])[:5]] if compare else []

        prompt = f"""Pharmacovigilance analysis for: {drug}

Top reported reactions: {', '.join(top_rxns[:6])}
Detected signals (above threshold): {', '.join(signal_rxns[:4])}
FDA label warnings: {label_warnings[:200]}
{f'Comparator ({self.fetcher.openfda}) top reactions: ' + str(compare_rxns[:4]) if compare_rxns else ''}

Perform causality assessment.
Return JSON:
{{
  "signal_interpretation": "clinical interpretation of top signals",
  "high_priority_signals": [
    {{"reaction": "name", "causality": "Certain|Probable|Possible|Unlikely", "severity_grade": 1-5, "action": "monitor|warn|contraindicate"}}
  ],
  "labeling_gaps": ["reactions reported but not in label"],
  "benefit_risk_assessment": "current benefit-risk balance summary",
  "regulatory_implication": "action required|monitor|no action needed"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Adverse event causality LLM failed: {exc}")
            return {}


def _detect_signals(ae_summary: dict, threshold: int) -> list[dict]:
    """Flag reactions reported more than threshold times — basic signal detection."""
    reactions = ae_summary.get("top_reactions", [])
    signals = []
    for r in reactions:
        count = r.get("count", 0)
        if count >= threshold:
            signals.append({
                "reaction": r.get("reaction", ""),
                "count": count,
                "signal_strength": "strong" if count >= threshold * 5 else "moderate",
            })
    return signals
