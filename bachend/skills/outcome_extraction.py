"""
Skill 9: Outcome Extraction — extracts and standardizes clinical outcomes from trial data.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class OutcomeExtractionSkill(BaseSkill):
    """
    Extracts and harmonizes clinical outcomes from trial records and abstracts.
    Classifies by outcome type: primary, secondary, safety, surrogate, patient-reported.
    """

    skill_name = "outcome_extraction"
    skill_description = "Extract and classify clinical outcomes from trials and literature"

    SYSTEM_PROMPT = """You are a clinical outcomes researcher and biostatistician.
Extract and classify clinical outcomes from medical text.
Categories: Primary efficacy | Secondary efficacy | Safety/AE | Surrogate | Patient-reported | Biomarker
Return ONLY valid JSON."""

    def execute(
        self,
        condition: str,
        source: str = "both",  # "trials" | "literature" | "both"
        max_results: int = 10,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        outcomes_collection = []

        if source in ("trials", "both"):
            trials = self.fetcher.clinicaltrials.search_by_condition(
                condition, max_results=max_results
            )
            for trial in trials:
                extracted = self._extract_from_trial(trial)
                outcomes_collection.append(extracted)

        if source in ("literature", "both"):
            articles = self.fetcher.pubmed.search(
                f"{condition} outcomes endpoint", max_results=max_results
            )
            for article in articles[:5]:
                extracted = self._extract_from_abstract(article)
                outcomes_collection.append(extracted)

        # Aggregate outcome types across studies
        aggregated = _aggregate_outcomes(outcomes_collection)

        # LLM synthesis of outcome landscape
        landscape = ""
        if self._llm_available() and outcomes_collection:
            landscape = self._synthesize_outcome_landscape(condition, aggregated)

        return self._base_result(
            condition=condition,
            outcomes_extracted=len(outcomes_collection),
            individual_outcomes=outcomes_collection[:max_results],
            aggregated_outcomes=aggregated,
            outcome_landscape=landscape,
        )

    def _extract_from_trial(self, trial: dict) -> dict:
        primary = trial.get("primary_outcomes", [])
        return {
            "source_type": "clinical_trial",
            "source_id": trial.get("nct_id", ""),
            "title": trial.get("title", "")[:80],
            "primary_outcomes": primary[:5],
            "secondary_outcomes": [],
            "phase": trial.get("phase", "N/A"),
            "classified": [
                {"outcome": o, "type": _classify_outcome(o)} for o in primary[:5]
            ],
        }

    def _extract_from_abstract(self, article: dict) -> dict:
        abstract = article.get("abstract", "")
        outcomes = _extract_outcomes_regex(abstract)
        return {
            "source_type": "literature",
            "source_id": article.get("pmid", ""),
            "title": article.get("title", "")[:80],
            "extracted_outcomes": outcomes[:5],
            "classified": [
                {"outcome": o, "type": _classify_outcome(o)} for o in outcomes[:5]
            ],
        }

    def _synthesize_outcome_landscape(self, condition: str, aggregated: dict) -> str:
        prompt = f"""Clinical outcome landscape for: "{condition}"

Most common outcomes:
{_format_aggregated(aggregated)}

Provide a brief synthesis of the outcome measurement landscape.
Return JSON: {{"landscape": "2-3 sentence outcome landscape summary"}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("landscape", "")
        except Exception as exc:
            logger.warning(f"Outcome landscape synthesis failed: {exc}")
            return ""


import re
from collections import Counter


def _extract_outcomes_regex(abstract: str) -> list[str]:
    patterns = [
        r"primary (?:endpoint|outcome)[s]? (?:was|were|included?) ([^\.;]+)",
        r"(?:measured|assessed) ([^\.;]*(?:mortality|survival|response|remission|relapse|progression|score)[^\.;]*)",
        r"(?:overall survival|progression-free survival|disease-free survival|overall response rate)",
    ]
    outcomes = []
    for pat in patterns:
        matches = re.findall(pat, abstract.lower())
        outcomes.extend(matches[:2])
    return [o.strip()[:100] for o in outcomes]


def _classify_outcome(outcome: str) -> str:
    o = outcome.lower()
    if any(w in o for w in ["survival", "mortality", "death"]):
        return "primary_efficacy"
    if any(w in o for w in ["response rate", "remission", "cure"]):
        return "primary_efficacy"
    if any(w in o for w in ["adverse", "toxicity", "safety", "side effect"]):
        return "safety"
    if any(w in o for w in ["biomarker", "protein", "gene expression", "level"]):
        return "biomarker"
    if any(w in o for w in ["quality of life", "qol", "patient-reported", "proms"]):
        return "patient_reported"
    if any(w in o for w in ["secondary", "exploratory"]):
        return "secondary_efficacy"
    return "unclassified"


def _aggregate_outcomes(collection: list[dict]) -> dict:
    all_outcomes = []
    for item in collection:
        for cls in item.get("classified", []):
            all_outcomes.append((cls.get("outcome", ""), cls.get("type", "unclassified")))
    type_counts = Counter(t for _, t in all_outcomes)
    return {t: count for t, count in type_counts.most_common()}


def _format_aggregated(agg: dict) -> str:
    return "\n".join(f"  {k}: {v}" for k, v in agg.items())
