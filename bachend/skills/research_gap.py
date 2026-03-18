"""Skill 18: Research Gap Mining — systematic identification of knowledge voids."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class ResearchGapSkill(BaseSkill):
    """
    Mine research gaps from a body of literature.
    Uses 5 strategies: temporal, density, population, contradiction-derived, semantic.
    Part of ResearchSynthesisAgent (exactly 2 skills).
    """

    skill_name = "research_gap"
    skill_description = "Identify high-priority research gaps and knowledge voids in medical literature"

    SYSTEM_PROMPT = """You are a research strategist and grant review expert at a major medical research institute.
Identify genuine knowledge gaps by analyzing what is NOT studied, which populations are excluded, 
what outcomes are unmeasured, and where evidence is contradictory.
Distinguish knowledge gaps (no data) from evidence gaps (existing data insufficient).
Return ONLY valid JSON."""

    def execute(
        self,
        topic: str,
        focus_population: str = "",
        time_horizon_years: int = 5,
    ) -> dict:
        if not topic:
            return self._error_result("Topic required for gap mining")

        # Retrieve literature
        literature = []
        if self.fetcher:
            try:
                results = self.fetcher.search_all_flat(topic, max_per_source=5)
                literature = results[:25]
            except Exception as exc:
                logger.warning(f"Gap mining lit fetch: {exc}")

        # Run algorithmic gap miners
        from ..algorithms.gap_miner import ResearchGapMiner as GapMiner
        miner = GapMiner(self.ollama)
        algorithmic_gaps = []
        try:
            algorithmic_gaps = miner.mine_gaps(literature, topic)
        except Exception as exc:
            logger.warning(f"Gap miner algorithm failed: {exc}")

        # Temporal trend: year distribution
        year_trend = _year_distribution(literature)
        recent_count = sum(c for yr, c in year_trend.items() if yr >= 2020)
        old_count = sum(c for yr, c in year_trend.items() if yr < 2015)

        # Population coverage analysis
        population_gaps = _population_gaps(literature, focus_population)

        # LLM strategic gap analysis
        strategic_gaps = {}
        if self._llm_available() and literature:
            strategic_gaps = self._llm_gap_analysis(
                topic, literature, algorithmic_gaps, population_gaps,
                year_trend, focus_population, time_horizon_years
            )

        return self._base_result(
            topic=topic,
            focus_population=focus_population or "general population",
            literature_analyzed=len(literature),
            recent_publications_count=recent_count,
            older_literature_count=old_count,
            publication_year_distribution=year_trend,
            algorithmic_gaps=[g.__dict__ if hasattr(g, "__dict__") else g for g in algorithmic_gaps[:8]],
            population_coverage_gaps=population_gaps,
            strategic_analysis=strategic_gaps,
            time_horizon_years=time_horizon_years,
        )

    def _llm_gap_analysis(
        self,
        topic: str,
        literature: list[dict],
        algo_gaps: list,
        pop_gaps: list[str],
        year_dist: dict,
        focus_pop: str,
        time_horizon: int,
    ) -> dict:
        lit_titles = "\n".join(
            f"- [{r.get('source','')} {r.get('year','')}] {r.get('title','')[:80]}"
            for r in literature[:10]
        )
        algo_str = "; ".join(str(g) for g in algo_gaps[:4])
        prompt = f"""Research gap analysis for: {topic}
Focus population: {focus_pop or 'general'}
Time horizon: {time_horizon} years

Literature sample ({len(literature)} articles):
{lit_titles}

Algorithmically identified gaps: {algo_str}
Population coverage gaps: {', '.join(pop_gaps[:4])}
Publication trend: {dict(list(year_dist.items())[-5:])}

Identify strategic research gaps.
Return JSON:
{{
  "knowledge_gaps": [
    {{
      "gap_id": 1,
      "gap_type": "knowledge|evidence|population|methodology|translational",
      "gap_description": "specific gap description",
      "why_it_matters": "clinical/scientific significance",
      "feasibility": "high|medium|low",
      "priority_score": 0-10,
      "suggested_study_design": "RCT|cohort|meta-analysis|etc",
      "estimated_timeline_years": 1-10
    }}
  ],
  "highest_priority_gap": "single most important gap",
  "emerging_opportunities": ["opportunity1", "opportunity2"],
  "funding_landscape": "assessment of research investment vs. need",
  "collaboration_needs": ["type of expertise needed"],
  "roadmap_suggestion": "2-3 sentence research roadmap for next {time_horizon} years"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Research gap LLM failed: {exc}")
            return {}


def _year_distribution(literature: list[dict]) -> dict[int, int]:
    dist: dict[int, int] = {}
    for r in literature:
        yr = r.get("year")
        if yr:
            try:
                y = int(str(yr)[:4])
                dist[y] = dist.get(y, 0) + 1
            except (ValueError, TypeError):
                pass
    return dict(sorted(dist.items()))


def _population_gaps(literature: list[dict], focus_pop: str) -> list[str]:
    """Identify underrepresented populations based on literature abstracts."""
    underrep = []
    vulnerable_pops = [
        "pediatric", "elderly", "geriatric", "pregnant", "women", "female",
        "rural", "low-income", "developing countries", "minority", "indigenous",
        "elderly over 80", "neonatal",
    ]
    # Count mentions in all abstracts
    all_text = " ".join(r.get("abstract", "") or "" for r in literature).lower()
    for pop in vulnerable_pops:
        if pop not in all_text:
            underrep.append(f"Underrepresented: {pop} population")
    if focus_pop and focus_pop.lower() not in all_text:
        underrep.append(f"Target population '{focus_pop}' not found in literature")
    return underrep[:6]
