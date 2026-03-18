"""Skill 17: GRADE Evidence Grading — systematic evidence quality assessment."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class GradeEvidenceSkill(BaseSkill):
    """
    Apply GRADE methodology to a body of literature for a clinical question.
    Produces: evidence quality (high/moderate/low/very_low) + recommendation strength.
    Part of ResearchSynthesisAgent (exactly 2 skills).
    """

    skill_name = "grade_evidence"
    skill_description = "Apply GRADE methodology to rate evidence quality and recommendation strength"

    SYSTEM_PROMPT = """You are a systematic review methodologist trained in GRADE (Grading of Recommendations Assessment, Development and Evaluation).
Evaluate evidence bodies for: risk of bias, inconsistency, indirectness, imprecision, and publication bias.
Upgrade for: large effect, dose-response, residual confounding favoring null.
Produce structured GRADE summary tables and clinical recommendations.
Return ONLY valid JSON."""

    def execute(
        self,
        clinical_question: str,
        intervention: str = "",
        outcome: str = "",
        query: str = "",
    ) -> dict:
        if not clinical_question:
            return self._error_result("Clinical question required for GRADE assessment")

        # Build search query
        search_query = query or f"{intervention} {outcome} {clinical_question}"

        # Retrieve evidence
        literature = []
        if self.fetcher:
            try:
                results = self.fetcher.search_all_flat(search_query, max_per_source=5)
                literature = results[:20]
            except Exception as exc:
                logger.warning(f"GRADE literature fetch: {exc}")

        # Apply algorithmic GRADE scoring
        from ..algorithms.grade_scorer import GRADEScorer as GradeScorer
        scorer = GradeScorer(self.ollama)
        grade_results = []
        if literature:
            try:
                grade_result = scorer.score_evidence(literature[:10])
                result_dict = grade_result.to_dict()
                result_dict["overall_grade"] = result_dict.get("evidence_level", "very_low")
                result_dict["evidence_score"] = result_dict.get("score", 0.0)
                grade_results = [result_dict]
            except Exception as exc:
                logger.debug(f"GRADE scoring failed: {exc}")

        # Aggregate across evidence body
        aggregate = _aggregate_grade(grade_results)

        # LLM GRADE summary table
        grade_table = {}
        if self._llm_available() and literature:
            grade_table = self._build_grade_table(
                clinical_question, intervention, outcome, literature, grade_results, aggregate
            )

        return self._base_result(
            clinical_question=clinical_question,
            intervention=intervention or "as described",
            outcome=outcome or "as described",
            articles_assessed=len(grade_results),
            total_literature_found=len(literature),
            article_grades=grade_results[:5],
            aggregate_grade=aggregate,
            grade_table=grade_table,
        )

    def _build_grade_table(
        self,
        question: str,
        intervention: str,
        outcome: str,
        literature: list[dict],
        grades: list[dict],
        aggregate: dict,
    ) -> dict:
        study_types = _count_study_types(literature)
        rct_count = study_types.get("RCT", 0)
        obs_count = sum(v for k, v in study_types.items() if k != "RCT")
        article_summaries = "\n".join(
            f"- [{r.get('source','')}] {r.get('title','')[:80]} | Grade: {r.get('overall_grade','unknown')}"
            for r in grades[:6]
        )
        prompt = f"""GRADE systematic review:
Clinical question: {question}
Intervention: {intervention or 'N/A'}
Outcome: {outcome or 'N/A'}

Evidence base:
- RCTs: {rct_count}
- Observational: {obs_count}
- Aggregate grade: {aggregate.get('overall_grade')}
- Mean evidence score: {aggregate.get('mean_score', 0):.2f}

Article assessments:
{article_summaries}

Produce a GRADE summary of findings.
Return JSON:
{{
  "grade_summary": {{
    "quality_of_evidence": "high|moderate|low|very_low",
    "certainty_statement": "We are [high/moderate/low/very low] confident that...",
    "reasons_for_downgrade": ["reason1"],
    "reasons_for_upgrade": [],
    "number_of_studies": {len(grades)},
    "study_design_breakdown": {study_types},
    "effect_estimate": "qualitative summary of effect direction/magnitude",
    "recommendation_strength": "strong|conditional|weak",
    "recommendation_direction": "for|against",
    "recommendation_statement": "We recommend/suggest..."
  }},
  "key_uncertainties": ["uncertainty1", "uncertainty2"],
  "future_research_priorities": ["priority1"],
  "clinical_bottom_line": "one-sentence key message for clinicians"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"GRADE table LLM failed: {exc}")
            return {}


def _aggregate_grade(grade_results: list[dict]) -> dict:
    if not grade_results:
        return {"overall_grade": "very_low", "mean_score": 0.0, "article_count": 0}

    scores = [r.get("evidence_score", 0.0) for r in grade_results]
    mean = sum(scores) / len(scores)

    if mean >= 0.75:
        grade = "high"
    elif mean >= 0.55:
        grade = "moderate"
    elif mean >= 0.35:
        grade = "low"
    else:
        grade = "very_low"

    return {
        "overall_grade": grade,
        "mean_score": round(mean, 3),
        "article_count": len(grade_results),
        "score_range": [round(min(scores), 3), round(max(scores), 3)],
    }


def _count_study_types(literature: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for r in literature:
        st = r.get("study_type", "Unknown")
        counts[st] = counts.get(st, 0) + 1
    return counts
