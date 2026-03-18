"""
Research Gap Miner — identifies under-researched areas in medical literature.

Innovation: Uses knowledge graph density analysis + LLM semantic reasoning
to find genuine gaps — not just "no papers found" but
"mechanistically plausible connections with insufficient evidence."
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from typing import Optional
from loguru import logger


@dataclass
class ResearchGap:
    topic: str
    gap_type: str        # "low_evidence" | "contradictory" | "mechanistic" | "population" | "temporal"
    gap_score: float     # 0.0-1.0 (higher = bigger gap = bigger opportunity)
    description: str
    suggested_studies: list[str] = field(default_factory=list)
    related_entities: list[str] = field(default_factory=list)
    priority: str = "medium"  # low | medium | high | critical

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "gap_type": self.gap_type,
            "gap_score": round(self.gap_score, 3),
            "description": self.description,
            "suggested_studies": self.suggested_studies,
            "related_entities": self.related_entities,
            "priority": self.priority,
        }


class ResearchGapMiner:
    """
    Multi-strategy research gap identification.
    
    Strategy 1: Evidence density — topics with few/weak studies
    Strategy 2: Temporal gaps — no recent publications on old topics
    Strategy 3: Population gaps — studied in adults but not children/elderly/etc.
    Strategy 4: Contradiction gaps — unresolved contradictory evidence
    Strategy 5: LLM semantic gap analysis — novel mechanistic hypotheses
    """

    SYSTEM_PROMPT = """You are a senior medical researcher and innovation strategist.
Identify genuine research gaps — areas where scientific evidence is absent, weak, or contradictory.
Focus on gaps that are:
1. Clinically important (patient impact if gap was filled)
2. Scientifically tractable (feasible to study)
3. Novel (not just replicating known work)
Return ONLY valid JSON."""

    def __init__(self, ollama_client=None):
        self.ollama = ollama_client

    def mine_gaps(
        self,
        articles: list[dict],
        query: str,
        contradictions: Optional[list[dict]] = None,
    ) -> list[ResearchGap]:
        """
        Main entry point — runs all gap mining strategies.
        Returns sorted list of ResearchGap objects (highest priority first).
        """
        gaps = []

        # Strategy 1: Evidence density gaps
        gaps.extend(self._density_gaps(articles, query))

        # Strategy 2: Temporal gaps
        gaps.extend(self._temporal_gaps(articles, query))

        # Strategy 3: Population gaps
        gaps.extend(self._population_gaps(articles, query))

        # Strategy 4: Contradiction-derived gaps
        if contradictions:
            gaps.extend(self._contradiction_gaps(contradictions))

        # Strategy 5: LLM semantic gap discovery
        if self.ollama and self.ollama.is_available():
            llm_gaps = self._llm_gap_discovery(articles, query, contradictions or [])
            gaps.extend(llm_gaps)

        # Deduplicate and rank
        gaps = _deduplicate_gaps(gaps)
        gaps.sort(key=lambda g: g.gap_score, reverse=True)

        logger.info(f"ResearchGapMiner: {len(gaps)} gaps found for '{query[:60]}'")
        return gaps

    def _density_gaps(self, articles: list[dict], query: str) -> list[ResearchGap]:
        gaps = []
        if not articles:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="low_evidence",
                gap_score=0.95,
                description=f"No evidence found for '{query}'. This is a complete research gap.",
                suggested_studies=["Systematic review needed", "Exploratory RCT"],
                priority="critical",
            ))
            return gaps

        # Low citation count = under-evidenced
        citations = [a.get("citation_count", 0) for a in articles]
        avg_citations = sum(citations) / len(citations) if citations else 0
        if avg_citations < 5 and len(articles) < 10:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="low_evidence",
                gap_score=0.80,
                description=(
                    f"Very limited evidence base: {len(articles)} articles, "
                    f"avg {avg_citations:.1f} citations. Needs more robust studies."
                ),
                suggested_studies=["Prospective cohort study", "Multi-center RCT"],
                priority="high",
            ))

        # Only observational evidence (no RCTs)
        study_types = [a.get("study_type", "unknown") for a in articles]
        type_counts = Counter(study_types)
        if type_counts.get("rct", 0) == 0 and type_counts.get("meta-analysis", 0) == 0:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="low_evidence",
                gap_score=0.70,
                description=(
                    f"No RCTs found for '{query}'. Evidence limited to observational studies "
                    f"({dict(type_counts)}). Causal inference is weak."
                ),
                suggested_studies=["Randomized controlled trial", "Pragmatic trial"],
                priority="high",
            ))

        return gaps

    def _temporal_gaps(self, articles: list[dict], query: str) -> list[ResearchGap]:
        gaps = []
        years = [a.get("year") for a in articles if a.get("year") is not None]
        if not years:
            return gaps

        max_year = max(years)
        current_year = 2026  # hardcoded per system context

        if max_year < current_year - 5:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="temporal",
                gap_score=0.65,
                description=(
                    f"Most recent study for '{query}' is from {max_year} "
                    f"({current_year - max_year} years ago). "
                    "Evidence may not reflect current standard of care or new therapeutic options."
                ),
                suggested_studies=[
                    f"Updated systematic review (post-{max_year})",
                    "Contemporary cohort with modern treatment protocols",
                ],
                priority="medium",
            ))

        # Sparse recent publications
        recent = [y for y in years if y >= current_year - 3]
        if len(recent) < 2 and len(years) >= 5:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="temporal",
                gap_score=0.55,
                description=(
                    f"Only {len(recent)} recent publications (≥{current_year-3}) for '{query}'. "
                    "Research momentum has stalled."
                ),
                suggested_studies=["Renewed research effort with current populations"],
                priority="medium",
            ))

        return gaps

    def _population_gaps(self, articles: list[dict], query: str) -> list[ResearchGap]:
        """Identify missing population subgroup studies."""
        gaps = []
        abstracts_combined = " ".join(
            a.get("abstract", "").lower() for a in articles
        )

        # Pediatric gap
        if "adult" in abstracts_combined and "child" not in abstracts_combined and "pediatric" not in abstracts_combined:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="population",
                gap_score=0.60,
                description=f"Evidence for '{query}' mainly from adult populations. Pediatric data absent.",
                suggested_studies=["Pediatric safety and efficacy trial"],
                related_entities=["pediatric population", "children", "adolescents"],
                priority="medium",
            ))

        # Elderly gap
        if "elderly" not in abstracts_combined and "older adults" not in abstracts_combined and "geriatric" not in abstracts_combined:
            if len(articles) >= 5:
                gaps.append(ResearchGap(
                    topic=query,
                    gap_type="population",
                    gap_score=0.55,
                    description=f"No geriatric-specific studies for '{query}'. Older adults are a critical population.",
                    suggested_studies=["Geriatric pharmacology study", "Age-stratified analysis"],
                    related_entities=["elderly", "geriatric", "polypharmacy"],
                    priority="medium",
                ))

        # Diverse ethnicity / sex gap
        diversity_terms = ["women", "female", "sex-specific", "racial", "ethnic", "black", "hispanic", "asian"]
        if not any(t in abstracts_combined for t in diversity_terms) and len(articles) >= 5:
            gaps.append(ResearchGap(
                topic=query,
                gap_type="population",
                gap_score=0.50,
                description=(
                    f"No sex-specific or ethnicity-specific data for '{query}'. "
                    "Pharmacogenomic differences may matter clinically."
                ),
                suggested_studies=["Sex-stratified analysis", "Diverse population cohort"],
                priority="low",
            ))

        return gaps

    def _contradiction_gaps(self, contradictions: list[dict]) -> list[ResearchGap]:
        """Turn unresolved contradictions into research opportunities."""
        gaps = []
        for c in contradictions:
            if c.get("resolution") in [None, "inconclusive"]:
                topic = c.get("topic", "")
                gaps.append(ResearchGap(
                    topic=topic,
                    gap_type="contradictory",
                    gap_score=0.75,
                    description=(
                        f"Unresolved contradiction for '{topic}': "
                        f"{len(c.get('supporting_evidence', []))} supporting vs "
                        f"{len(c.get('opposing_evidence', []))} opposing studies. "
                        "Definitive evidence urgently needed."
                    ),
                    suggested_studies=[
                        "Head-to-head RCT to resolve contradiction",
                        "Individual Patient Data meta-analysis",
                        "Pre-registered replication study",
                    ],
                    priority="high",
                ))
        return gaps

    def _llm_gap_discovery(
        self, articles: list[dict], query: str, contradictions: list[dict]
    ) -> list[ResearchGap]:
        """LLM-powered semantic gap discovery — finds non-obvious opportunities."""
        sample_titles = "\n".join(
            f"- {a.get('title', '')[:100]} [{a.get('study_type', '?')}] {a.get('year', '')}"
            for a in articles[:10]
        )
        contradiction_text = ""
        if contradictions:
            contradiction_text = f"\nKnown contradictions: {len(contradictions)} found."

        prompt = f"""Research area: "{query}"

Current evidence base ({len(articles)} articles):
{sample_titles}{contradiction_text}

Identify 2-3 specific, novel research gaps that are:
1. Not obvious from existing titles
2. Clinically important
3. Mechanistically plausible

Return JSON:
{{
  "gaps": [
    {{
      "topic": "specific gap topic",
      "gap_type": "mechanistic|population|temporal|contradictory|low_evidence",
      "gap_score": 0.0-1.0,
      "description": "detailed description",
      "suggested_studies": ["study design 1", "study design 2"],
      "priority": "high|medium|low"
    }}
  ]
}}"""

        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            llm_gaps = []
            for g in result.get("gaps", []):
                llm_gaps.append(ResearchGap(
                    topic=g.get("topic", query),
                    gap_type=g.get("gap_type", "low_evidence"),
                    gap_score=float(g.get("gap_score", 0.5)),
                    description=g.get("description", ""),
                    suggested_studies=g.get("suggested_studies", []),
                    priority=g.get("priority", "medium"),
                ))
            return llm_gaps
        except Exception as exc:
            logger.warning(f"LLM gap discovery failed: {exc}")
            return []


def _deduplicate_gaps(gaps: list[ResearchGap]) -> list[ResearchGap]:
    """Remove near-duplicate gaps by topic similarity."""
    seen_topics = set()
    deduped = []
    for gap in gaps:
        key = gap.topic.lower()[:40]
        if key not in seen_topics:
            seen_topics.add(key)
            deduped.append(gap)
    return deduped
