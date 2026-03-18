"""
Skill 2: Evidence Synthesis — cross-source evidence aggregation with credibility weighting.
"""
from __future__ import annotations
from collections import defaultdict
from .base_skill import BaseSkill
from loguru import logger


class EvidenceSynthesisSkill(BaseSkill):
    """
    Multi-source evidence synthesis using credibility-weighted aggregation.
    Automatically deduplicates articles by PMID/DOI across sources.
    """

    skill_name = "evidence_synthesis"
    skill_description = "Synthesize evidence from PubMed, Europe PMC, and Semantic Scholar"

    SYSTEM_PROMPT = """You are a clinical research synthesizer.
Given multiple studies on a medical topic, synthesize the evidence into a coherent summary.
Focus on: consensus findings, effect sizes, clinical significance, and limitations.
Return ONLY valid JSON."""

    def execute(
        self,
        query: str,
        max_per_source: int = 10,
        min_credibility: float = 0.0,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Fetch from all sources
        source_results = self.fetcher.search_literature(query, max_per_source=max_per_source)

        # Deduplicate by PMID (same paper indexed in multiple sources)
        all_articles = _deduplicate_by_pmid(source_results)

        # Filter by credibility
        if min_credibility > 0:
            all_articles = [a for a in all_articles if a.get("credibility", 0) >= min_credibility]

        # Stratify by study quality
        stratified = _stratify_by_quality(all_articles)

        # LLM synthesis
        synthesis_text = ""
        if self._llm_available() and all_articles:
            synthesis_text = self._synthesize_with_llm(query, all_articles[:10])

        return self._base_result(
            query=query,
            total_articles=len(all_articles),
            source_breakdown={src: len(arts) for src, arts in source_results.items()},
            quality_stratification=stratified,
            synthesis=synthesis_text,
            top_articles=all_articles[:15],
        )

    def _synthesize_with_llm(self, query: str, articles: list[dict]) -> str:
        summaries = "\n".join(
            f"[{a.get('study_type','?')}][{a.get('source','?')}] "
            f"{a.get('title','')[:100]}: {a.get('abstract','')[:200]}"
            for a in articles[:8]
        )
        prompt = f"""Synthesize evidence for: "{query}"

Studies:
{summaries}

Return JSON: {{"synthesis": "2-3 sentence clinical synthesis of key findings"}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("synthesis", "")
        except Exception as exc:
            logger.warning(f"Evidence synthesis LLM failed: {exc}")
            return ""


def _deduplicate_by_pmid(source_results: dict[str, list[dict]]) -> list[dict]:
    seen_pmids = set()
    seen_titles = set()
    deduped = []
    for articles in source_results.values():
        for a in articles:
            pmid = a.get("pmid", "")
            title_key = a.get("title", "")[:50].lower()
            if pmid and pmid in seen_pmids:
                continue
            if title_key and title_key in seen_titles:
                continue
            if pmid:
                seen_pmids.add(pmid)
            if title_key:
                seen_titles.add(title_key)
            deduped.append(a)
    return deduped


def _stratify_by_quality(articles: list[dict]) -> dict:
    strata = defaultdict(list)
    for a in articles:
        st = a.get("study_type", "unknown")
        strata[st].append(a.get("title", "")[:80])
    return {k: {"count": len(v), "titles": v[:3]} for k, v in strata.items()}
