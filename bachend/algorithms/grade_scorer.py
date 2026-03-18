"""
GRADE Evidence Scorer — Grading of Recommendations Assessment, Development and Evaluation.
https://www.gradeworkinggroup.org/

GRADE is the international standard for appraising medical evidence quality.
Domains: Study design, Risk of bias, Inconsistency, Indirectness, Imprecision, Publication bias.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from loguru import logger


@dataclass
class GRADEResult:
    evidence_level: str    # "high" | "moderate" | "low" | "very_low"
    score: float           # 0.0 - 1.0
    starting_level: str    # "high" (RCT) or "low" (observational)
    downgrade_reasons: list[str] = field(default_factory=list)
    upgrade_reasons: list[str] = field(default_factory=list)
    recommendation_strength: str = ""   # "strong" | "conditional"
    narrative: str = ""

    def to_dict(self) -> dict:
        return {
            "evidence_level": self.evidence_level,
            "score": round(self.score, 3),
            "starting_level": self.starting_level,
            "downgrade_reasons": self.downgrade_reasons,
            "upgrade_reasons": self.upgrade_reasons,
            "recommendation_strength": self.recommendation_strength,
            "narrative": self.narrative,
        }


class GRADEScorer:
    """
    Automated GRADE evidence quality assessment.
    
    GRADE levels:
      High     = Further research unlikely to change confidence in estimate
      Moderate = Further research likely to change estimate
      Low      = Further research very likely to change estimate
      Very Low = Estimate very uncertain
    
    Starting level:
      RCT / meta-analysis of RCTs → HIGH
      Observational / cohort → LOW
    """

    SYSTEM_PROMPT = """You are a clinical epidemiologist expert in GRADE evidence assessment.
Given a set of studies, assess evidence quality using GRADE criteria:
1. Study design (RCT=high start, observational=low start)
2. Risk of bias (downgrade if high)
3. Inconsistency (downgrade if results vary widely)
4. Indirectness (downgrade if population/outcomes differ from target)
5. Imprecision (downgrade if wide CIs or small samples)
6. Publication bias (downgrade if suspected)
7. Large effect size (upgrade)
8. Dose-response (upgrade)
Return ONLY valid JSON."""

    def __init__(self, ollama_client=None):
        self.ollama = ollama_client

    def score_evidence(
        self,
        articles: list[dict],
        intervention: str = "",
        outcome: str = "",
    ) -> GRADEResult:
        """
        Score a collection of articles using GRADE criteria.
        articles: list from data sources (must have study_type, citation_count)
        """
        if not articles:
            return GRADEResult(
                evidence_level="very_low",
                score=0.1,
                starting_level="unknown",
                downgrade_reasons=["No evidence found"],
                narrative="No articles to assess.",
            )

        # Step 1: Determine starting level from study types
        study_types = [a.get("study_type", "unknown") for a in articles]
        starting_level, initial_score = self._determine_starting_level(study_types)

        # Step 2: Algorithmic downgrade/upgrade
        downgrades, upgrades = self._assess_grade_domains(articles, study_types)

        final_score = initial_score
        for _ in downgrades:
            final_score -= 0.15
        for upgrade_reason in upgrades:
            final_score += 0.1
            if "large effect" in upgrade_reason.lower():
                final_score += 0.05

        final_score = max(0.0, min(1.0, final_score))

        # Step 3: Convert score to GRADE level
        evidence_level = _score_to_grade(final_score)

        # Recommendation strength
        strength = "strong" if evidence_level in ["high", "moderate"] else "conditional"

        # Narrative summary
        narrative = self._build_narrative(
            articles, evidence_level, downgrades, upgrades, intervention, outcome
        )

        # LLM enhancement if available
        if self.ollama and self.ollama.is_available() and len(articles) > 0:
            enhanced = self._llm_enhance_grade(articles[:5], evidence_level, narrative)
            if enhanced and "narrative" in enhanced:
                narrative = enhanced["narrative"]

        return GRADEResult(
            evidence_level=evidence_level,
            score=final_score,
            starting_level=starting_level,
            downgrade_reasons=downgrades,
            upgrade_reasons=upgrades,
            recommendation_strength=strength,
            narrative=narrative,
        )

    def _determine_starting_level(self, study_types: list[str]) -> tuple[str, float]:
        """Highest quality study type in the set determines starting level."""
        if "meta-analysis" in study_types or "systematic-review" in study_types:
            return "high", 0.95
        if "rct" in study_types:
            return "high", 0.85
        if "cohort" in study_types:
            return "low", 0.55
        if "case-control" in study_types:
            return "low", 0.45
        if "review" in study_types:
            return "low", 0.50
        if "preprint" in study_types:
            return "very_low", 0.30
        return "very_low", 0.25

    def _assess_grade_domains(
        self, articles: list[dict], study_types: list[str]
    ) -> tuple[list[str], list[str]]:
        downgrades = []
        upgrades = []
        n = len(articles)

        # --- DOWNGRADE CRITERIA ---

        # 1. Risk of bias: preprints and case reports are high risk
        high_risk_count = sum(
            1 for st in study_types if st in ["preprint", "case-report", "unknown"]
        )
        if high_risk_count / max(n, 1) > 0.5:
            downgrades.append("Risk of bias: majority of studies are preprints or case reports")

        # 2. Inconsistency: if multiple study designs mix — proxy for heterogeneity
        unique_study_types = set(st for st in study_types if st != "unknown")
        if len(unique_study_types) >= 3:
            downgrades.append("Inconsistency: heterogeneous study designs (proxy for I² concern)")

        # 3. Imprecision: small total sample
        total_citations = sum(a.get("citation_count", 0) for a in articles)
        if total_citations < 10 and n < 5:
            downgrades.append("Imprecision: very limited evidence base (low citations, few studies)")

        # 4. Publication bias proxy: all studies show positive results
        abstracts = [a.get("abstract", "").lower() for a in articles]
        positive_count = sum(
            1 for ab in abstracts
            if ab and any(w in ab for w in ["significant", "improved", "reduced", "effective"])
        )
        if n >= 5 and positive_count / n > 0.95:
            downgrades.append("Publication bias suspected: uniformly positive results")

        # --- UPGRADE CRITERIA ---

        # 1. Large effect size indicators
        effect_words = ["dramatic", "substantial", "large effect", "strong association",
                        "markedly", "significantly reduced", "major improvement"]
        if any(any(w in ab for w in effect_words) for ab in abstracts):
            upgrades.append("Large effect size language detected")

        # 2. High citation impact (proxy for replication)
        high_citation = [a for a in articles if a.get("citation_count", 0) >= 100]
        if len(high_citation) >= 3:
            upgrades.append(f"High-impact evidence: {len(high_citation)} articles with ≥100 citations")

        # 3. Dose-response relationship
        dose_words = ["dose-response", "dose response", "dose-dependent", "concentration-dependent"]
        if any(any(w in ab for w in dose_words) for ab in abstracts):
            upgrades.append("Dose-response relationship reported")

        return downgrades, upgrades

    def _llm_enhance_grade(
        self, articles: list[dict], grade_level: str, current_narrative: str
    ) -> dict:
        summaries = "\n".join(
            f"- [{a.get('study_type','?')}] {a.get('title','(no title)')[:120]}"
            for a in articles
        )
        prompt = f"""Given these studies (evidence level assessed as {grade_level.upper()}):
{summaries}

Current narrative: {current_narrative[:400]}

Enhance the GRADE narrative with clinical context. Return JSON:
{{"narrative": "improved clinical narrative text (2-3 sentences)"}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"GRADE LLM enhancement failed: {exc}")
            return {}

    def _build_narrative(
        self,
        articles: list[dict],
        level: str,
        downgrades: list[str],
        upgrades: list[str],
        intervention: str,
        outcome: str,
    ) -> str:
        desc = (
            f"Evidence quality for '{intervention}' on '{outcome}': "
            if intervention and outcome
            else "Evidence quality: "
        )
        desc += f"GRADE {level.upper().replace('_', ' ')} ({len(articles)} studies reviewed). "
        if downgrades:
            desc += f"Downgraded for: {'; '.join(downgrades[:2])}. "
        if upgrades:
            desc += f"Upgraded for: {'; '.join(upgrades[:1])}. "
        return desc.strip()


def _score_to_grade(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.55:
        return "moderate"
    if score >= 0.35:
        return "low"
    return "very_low"
