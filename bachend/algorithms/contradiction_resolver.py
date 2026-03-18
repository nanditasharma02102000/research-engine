"""
Contradiction Resolver — detects and resolves conflicting medical claims.
Uses LLM reasoning to adjudicate contradictions with clinical context.
"""
from __future__ import annotations

from typing import Optional
from loguru import logger


class ContradictionResolver:
    """
    Identifies and resolves contradictions in medical literature.
    
    Contradiction types:
    - Direct contradiction (A says X treats Y, B says X doesn't treat Y)
    - Dosage contradiction (A: 10mg optimal, B: 50mg optimal)
    - Population contradiction (works in adults, harms in children)
    - Temporal contradiction (effective short-term, harmful long-term)
    """

    SYSTEM_PROMPT = """You are a clinical pharmacologist and evidence synthesis expert.
Your task is to adjudicate contradictory medical claims using Bayesian reasoning and
clinical context. Always prioritize higher-quality evidence (RCTs > observational).
Return ONLY valid JSON."""

    def __init__(self, ollama_client=None):
        self.ollama = ollama_client

    def detect_contradictions(self, articles: list[dict]) -> list[dict]:
        """
        Detect contradictory claims within a corpus of articles.
        Uses title/abstract similarity + opposing keywords.
        """
        contradictions = []

        # Group by similar topics
        groups = self._group_by_topic(articles)

        for topic, group_articles in groups.items():
            if len(group_articles) < 2:
                continue

            positive = []
            negative = []

            for art in group_articles:
                sentiment = _classify_sentiment(art.get("abstract", ""))
                if sentiment == "positive":
                    positive.append(art)
                elif sentiment == "negative":
                    negative.append(art)

            if positive and negative:
                contradiction = {
                    "topic": topic,
                    "supporting_evidence": [
                        {
                            "title": a.get("title", "")[:100],
                            "source": a.get("source", ""),
                            "study_type": a.get("study_type", ""),
                            "year": a.get("year"),
                            "citations": a.get("citation_count", 0),
                        }
                        for a in positive[:3]
                    ],
                    "opposing_evidence": [
                        {
                            "title": a.get("title", "")[:100],
                            "source": a.get("source", ""),
                            "study_type": a.get("study_type", ""),
                            "year": a.get("year"),
                            "citations": a.get("citation_count", 0),
                        }
                        for a in negative[:3]
                    ],
                    "resolution": None,  # Filled by resolve()
                    "confidence": 0.0,
                }
                contradictions.append(contradiction)

        logger.info(f"ContradictionResolver: detected {len(contradictions)} contradictions")
        return contradictions

    def resolve(self, contradiction: dict) -> dict:
        """
        Use LLM to resolve a single contradiction.
        Returns the contradiction dict with 'resolution' and 'confidence' filled.
        """
        if not (self.ollama and self.ollama.is_available()):
            return self._resolve_algorithmically(contradiction)

        supporting = contradiction.get("supporting_evidence", [])
        opposing = contradiction.get("opposing_evidence", [])
        topic = contradiction.get("topic", "")

        support_text = "\n".join(
            f"  [{i+1}] [{s.get('study_type','?')}] {s.get('title','')} "
            f"(citations: {s.get('citations',0)}, year: {s.get('year','?')})"
            for i, s in enumerate(supporting)
        )
        oppose_text = "\n".join(
            f"  [{i+1}] [{s.get('study_type','?')}] {s.get('title','')} "
            f"(citations: {s.get('citations',0)}, year: {s.get('year','?')})"
            for i, s in enumerate(opposing)
        )

        prompt = f"""Medical contradiction detected on topic: "{topic}"

SUPPORTING evidence (claims intervention is beneficial):
{support_text}

OPPOSING evidence (claims intervention is harmful/ineffective):
{oppose_text}

Adjudicate this contradiction. Consider:
1. Study design hierarchy (meta-analysis > RCT > observational)
2. Citation count as proxy for scientific consensus
3. Recency (newer evidence may supersede)
4. Possible population subgroup explanations
5. Dosage/context differences

Return JSON:
{{
  "verdict": "supports_benefit|supports_harm|inconclusive|context_dependent",
  "confidence": 0.0-1.0,
  "reasoning": "explanation of adjudication",
  "recommended_action": "clinical action or further research needed",
  "population_caveats": ["any population-specific caveats"]
}}"""

        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            if result and "verdict" in result:
                contradiction["resolution"] = result.get("verdict", "inconclusive")
                contradiction["confidence"] = result.get("confidence", 0.5)
                contradiction["reasoning"] = result.get("reasoning", "")
                contradiction["recommended_action"] = result.get("recommended_action", "")
                contradiction["population_caveats"] = result.get("population_caveats", [])
                logger.info(
                    f"Contradiction '{topic[:50]}' resolved: {contradiction['resolution']} "
                    f"(conf={contradiction['confidence']:.2f})"
                )
        except Exception as exc:
            logger.warning(f"LLM contradiction resolution failed: {exc}")
            return self._resolve_algorithmically(contradiction)

        return contradiction

    def _resolve_algorithmically(self, contradiction: dict) -> dict:
        """
        Score-based resolution without LLM.
        Higher-quality evidence (by study type + citation rank) wins.
        """
        def _evidence_score(e: dict) -> float:
            type_scores = {
                "meta-analysis": 5.0, "systematic-review": 4.5,
                "rct": 4.0, "cohort": 2.5, "case-control": 2.0,
                "review": 2.0, "case-report": 0.5, "unknown": 1.0,
            }
            ts = type_scores.get(e.get("study_type", "unknown"), 1.0)
            citation_factor = min(1.0, e.get("citations", 0) / 100.0)
            return ts + citation_factor

        supporting = contradiction.get("supporting_evidence", [])
        opposing = contradiction.get("opposing_evidence", [])

        support_score = sum(_evidence_score(e) for e in supporting)
        oppose_score = sum(_evidence_score(e) for e in opposing)
        total = support_score + oppose_score

        if total == 0:
            verdict = "inconclusive"
            confidence = 0.0
        elif support_score > oppose_score * 1.5:
            verdict = "supports_benefit"
            confidence = round(support_score / total, 2)
        elif oppose_score > support_score * 1.5:
            verdict = "supports_harm"
            confidence = round(oppose_score / total, 2)
        else:
            verdict = "inconclusive"
            confidence = 0.5

        contradiction["resolution"] = verdict
        contradiction["confidence"] = confidence
        contradiction["reasoning"] = (
            f"Algorithmic: supporting score={support_score:.1f}, "
            f"opposing score={oppose_score:.1f}"
        )
        return contradiction

    def resolve_all(self, contradictions: list[dict]) -> list[dict]:
        return [self.resolve(c) for c in contradictions]

    def _group_by_topic(self, articles: list[dict]) -> dict[str, list[dict]]:
        """
        Simple keyword-based topic grouping.
        Groups articles sharing prominent terms in titles.
        """
        topics: dict[str, list[dict]] = {}
        for article in articles:
            title = article.get("title", "").lower()
            # Extract key noun phrases as topic key
            topic_key = _extract_topic_key(title)
            if topic_key:
                if topic_key not in topics:
                    topics[topic_key] = []
                topics[topic_key].append(article)
        return topics


def _classify_sentiment(abstract: str) -> str:
    """
    Classify abstract as positive (supports intervention), negative (opposes),
    or neutral.
    """
    if not abstract:
        return "neutral"
    text = abstract.lower()

    positive_terms = [
        "significant improvement", "significantly improved", "reduced mortality",
        "effective treatment", "beneficial effect", "positive outcome",
        "demonstrated efficacy", "superior to placebo", "statistically significant",
        "significantly reduced", "showed efficacy", "therapy was effective",
    ]
    negative_terms = [
        "no significant difference", "failed to demonstrate", "no benefit",
        "no significant improvement", "not effective", "ineffective",
        "adverse effect", "harmful", "increased risk", "significantly increased risk",
        "did not improve", "did not reduce", "no statistically significant",
    ]

    pos_score = sum(1 for t in positive_terms if t in text)
    neg_score = sum(1 for t in negative_terms if t in text)

    if pos_score > neg_score:
        return "positive"
    if neg_score > pos_score:
        return "negative"
    return "neutral"


def _extract_topic_key(title: str) -> str:
    """Extract a simple topic key from a title (first meaningful noun phrase)."""
    # Remove common stop words and take first 2-3 meaningful words
    stop_words = {
        "a", "an", "the", "of", "in", "for", "with", "and", "or",
        "to", "on", "at", "by", "as", "is", "are", "was", "were",
        "study", "trial", "analysis", "review", "effects", "effect",
        "patients", "treatment", "therapy",
    }
    words = title.lower().split()
    meaningful = [w for w in words if w not in stop_words and len(w) > 3]
    if len(meaningful) >= 2:
        return " ".join(meaningful[:2])
    return " ".join(meaningful[:1]) if meaningful else ""
