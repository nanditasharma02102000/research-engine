"""
Skill 8: Protocol Analysis — analyzes clinical trial protocols for design quality.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class ProtocolAnalysisSkill(BaseSkill):
    """
    Analyzes clinical trial protocols for:
    - Design quality (randomization, blinding, allocation concealment)
    - Sample size adequacy
    - Outcome appropriateness
    - Risk of bias assessment
    - Regulatory compliance indicators
    """

    skill_name = "protocol_analysis"
    skill_description = "Assess clinical trial protocol quality and risk of bias"

    SYSTEM_PROMPT = """You are a clinical trial methodologist and biostatistician.
Assess clinical trial protocols using Cochrane Risk of Bias criteria and CONSORT guidelines.
Identify methodological strengths and weaknesses.
Return ONLY valid JSON."""

    def execute(self, nct_id: str = "", condition: str = "", max_trials: int = 5) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        trials = []
        if nct_id:
            trial = self.fetcher.clinicaltrials.get_trial(nct_id)
            if trial:
                trials = [trial]
        elif condition:
            trials = self.fetcher.clinicaltrials.search_by_condition(
                condition, max_results=max_trials
            )

        if not trials:
            return self._base_result(
                nct_id=nct_id,
                condition=condition,
                protocols_analyzed=0,
                message="No trials found",
            )

        analyses = []
        for trial in trials[:max_trials]:
            analysis = self._analyze_protocol(trial)
            analyses.append(analysis)

        return self._base_result(
            nct_id=nct_id,
            condition=condition,
            protocols_analyzed=len(analyses),
            analyses=analyses,
            summary=_aggregate_quality_scores(analyses),
        )

    def _analyze_protocol(self, trial: dict) -> dict:
        # Algorithmic quality scoring
        quality_scores = {}

        # 1. Randomization assessment
        title = (trial.get("title") or "").lower()
        desc = (trial.get("brief_summary") or "").lower()
        study_type = (trial.get("study_type") or "").lower()

        quality_scores["randomized"] = (
            "randomized" in title or "randomized" in desc
            or "INTERVENTIONAL" in (trial.get("study_type") or "")
        )
        quality_scores["has_control"] = (
            "placebo" in desc or "control" in desc or "comparator" in desc
        )
        quality_scores["has_blinding"] = (
            "blind" in desc or "double-blind" in desc or "masked" in desc
        )
        quality_scores["has_primary_outcome"] = bool(trial.get("primary_outcomes"))
        quality_scores["has_enrollment"] = (trial.get("enrollment", 0) or 0) > 10
        quality_scores["phase_specified"] = trial.get("phase", "N/A") not in ["N/A", ""]

        # Compute overall quality score (0-1)
        score = sum(1 for v in quality_scores.values() if v) / len(quality_scores)

        # Risk of bias assessment
        rob = _assess_risk_of_bias(quality_scores, trial)

        # LLM enhancement
        llm_assessment = {}
        if self._llm_available():
            llm_assessment = self._llm_assess_protocol(trial)

        return {
            "nct_id": trial.get("nct_id", ""),
            "title": trial.get("title", "")[:100],
            "phase": trial.get("phase", "N/A"),
            "status": trial.get("status", ""),
            "enrollment": trial.get("enrollment", 0),
            "quality_scores": quality_scores,
            "overall_quality_score": round(score, 2),
            "risk_of_bias": rob,
            "primary_outcomes": trial.get("primary_outcomes", [])[:3],
            "llm_assessment": llm_assessment,
        }

    def _llm_assess_protocol(self, trial: dict) -> dict:
        prompt = f"""Assess this clinical trial protocol:
NCT: {trial.get('nct_id', '')}
Title: {trial.get('title', '')[:150]}
Phase: {trial.get('phase', 'N/A')}
Summary: {trial.get('brief_summary', '')[:500]}
Primary outcomes: {trial.get('primary_outcomes', [])}
Enrollment: {trial.get('enrollment', 0)}
Eligibility: {trial.get('eligibility', '')[:400]}

Assess protocol quality and risk of bias.
Return JSON:
{{
  "design_strengths": ["strength1"],
  "design_weaknesses": ["weakness1"],
  "bias_risks": ["bias1"],
  "overall_verdict": "high_quality|moderate_quality|low_quality|insufficient_info",
  "consort_compliance": "high|moderate|low|unknown",
  "recommendations": ["recommendation1"]
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Protocol analysis LLM failed: {exc}")
            return {}


def _assess_risk_of_bias(quality_scores: dict, trial: dict) -> dict:
    rob = {}
    rob["selection_bias"] = "low" if quality_scores.get("randomized") else "high"
    rob["performance_bias"] = "low" if quality_scores.get("has_blinding") else "unclear"
    rob["detection_bias"] = "low" if quality_scores.get("has_blinding") else "unclear"
    rob["attrition_bias"] = "unclear"  # Cannot determine without full protocol
    rob["reporting_bias"] = "low" if quality_scores.get("has_primary_outcome") else "high"
    return rob


def _aggregate_quality_scores(analyses: list[dict]) -> dict:
    if not analyses:
        return {}
    scores = [a.get("overall_quality_score", 0) for a in analyses]
    avg = sum(scores) / len(scores)
    return {
        "total_protocols": len(analyses),
        "average_quality": round(avg, 2),
        "high_quality": sum(1 for s in scores if s >= 0.7),
        "low_quality": sum(1 for s in scores if s < 0.4),
    }
