"""
Skill 3: Systematic Review — automated PRISMA-aligned systematic review workflow.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from ..algorithms.pico_extractor import PICOExtractor
from ..algorithms.grade_scorer import GRADEScorer
from ..algorithms.contradiction_resolver import ContradictionResolver
from loguru import logger


class SystematicReviewSkill(BaseSkill):
    """
    PRISMA-aligned systematic review automation.
    Phases: Identification → Screening → Eligibility → Inclusion → Synthesis → GRADE
    """

    skill_name = "systematic_review"
    skill_description = "Automated PRISMA systematic review with PICO + GRADE"

    SYSTEM_PROMPT = """You are a clinical epidemiologist conducting a systematic review.
Apply PRISMA guidelines for evidence synthesis. Be rigorous and methodical.
Return ONLY valid JSON."""

    def execute(
        self,
        query: str,
        pico_population: str = "",
        pico_intervention: str = "",
        pico_outcome: str = "",
        max_articles: int = 30,
        min_year: int = 2010,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # --- PHASE 1: Identification ---
        source_results = self.fetcher.search_literature(
            query, max_per_source=max_articles // 3
        )
        all_articles = []
        for arts in source_results.values():
            all_articles.extend(arts)

        identified_count = len(all_articles)

        # --- PHASE 2: Screening (year filter + abstract presence) ---
        screened = [
            a for a in all_articles
            if a.get("year") and a.get("year") >= min_year
            and a.get("abstract", "").strip()
        ]

        # --- PHASE 3: Eligibility (study design filter — exclude case reports alone) ---
        eligible_types = {
            "meta-analysis", "systematic-review", "rct", "cohort",
            "case-control", "review", "unknown"
        }
        eligible = [a for a in screened if a.get("study_type", "unknown") in eligible_types]

        # --- PHASE 4: PICO extraction ---
        pico_extractor = PICOExtractor(self.ollama)
        picos = pico_extractor.extract_batch(eligible[:20])

        # --- PHASE 5: GRADE scoring ---
        grade_scorer = GRADEScorer(self.ollama)
        grade_result = grade_scorer.score_evidence(
            eligible, intervention=pico_intervention, outcome=pico_outcome
        )

        # --- PHASE 6: Contradiction detection ---
        resolver = ContradictionResolver(self.ollama)
        contradictions = resolver.detect_contradictions(eligible[:20])

        # --- PHASE 7: LLM synthesis conclusion ---
        conclusion = ""
        if self._llm_available() and eligible:
            conclusion = self._generate_conclusion(
                query, eligible[:10], grade_result, contradictions
            )

        return self._base_result(
            query=query,
            pico={
                "population": pico_population or "not specified",
                "intervention": pico_intervention or "not specified",
                "outcome": pico_outcome or "not specified",
            },
            prisma_flow={
                "identified": identified_count,
                "screened": len(screened),
                "eligible": len(eligible),
                "included": len(eligible),
            },
            grade=grade_result.to_dict(),
            pico_extractions=picos[:5],
            contradictions=[c for c in contradictions],
            conclusion=conclusion,
            included_studies=eligible[:10],
        )

    def _generate_conclusion(
        self, query: str, articles: list[dict], grade_result, contradictions: list[dict]
    ) -> str:
        titles = "\n".join(f"- {a.get('title','')[:100]}" for a in articles[:5])
        prompt = f"""Systematic review topic: "{query}"
Grade level: {grade_result.evidence_level.upper()}
Contradictions found: {len(contradictions)}
Key studies:
{titles}

Write a clinical conclusion for this systematic review.
Return JSON: {{"conclusion": "clinical conclusion text (3-4 sentences)"}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("conclusion", "")
        except Exception as exc:
            logger.warning(f"Systematic review conclusion failed: {exc}")
            return ""
