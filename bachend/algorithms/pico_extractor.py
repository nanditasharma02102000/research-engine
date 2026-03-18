"""
PICO Extractor — Population, Intervention, Comparison, Outcome.
PICO is the gold standard framework for framing clinical research questions.

This extractor uses DeepSeek via Ollama to extract structured PICO elements
from abstracts and titles, with regex fallbacks for offline operation.
"""
from __future__ import annotations

import re
from typing import Optional
from loguru import logger


class PICOExtractor:
    """
    Uses LLM to extract PICO elements from medical text.
    Falls back to pattern matching when LLM is unavailable.
    
    P - Population/Problem: Who are the patients? What condition?
    I - Intervention: What treatment, test, or exposure?
    C - Comparison: Alternative intervention or control?
    O - Outcome: What are the measured results?
    S - Study design: What is the evidence type? (PICOS extension)
    """

    SYSTEM_PROMPT = """You are an expert clinical researcher with deep knowledge of evidence-based medicine.
Extract PICO elements from the given medical text.
PICO = Population, Intervention, Comparison, Outcome (+ Study_design).
Return ONLY valid JSON with these keys:
{
  "population": "description of patients/subjects",
  "condition": "primary disease or condition",
  "intervention": "treatment, drug, or procedure being studied",
  "comparison": "control or alternative (null if not mentioned)",
  "outcomes": ["list", "of", "outcomes"],
  "study_design": "rct|meta-analysis|cohort|case-control|review|other",
  "pico_quality": 0.0-1.0
}"""

    def __init__(self, ollama_client=None):
        self.ollama = ollama_client

    def extract(self, text: str, title: str = "") -> dict:
        """
        Extract PICO from abstract text.
        Returns structured PICO dict.
        """
        combined = f"Title: {title}\n\nAbstract: {text}" if title else text

        if self.ollama and self.ollama.is_available():
            result = self._extract_with_llm(combined)
            if result and "error" not in result:
                return result

        # Fallback: regex-based extraction
        return self._extract_regex(combined)

    def extract_batch(self, articles: list[dict]) -> list[dict]:
        """Extract PICO from a list of article dicts (must have 'abstract' key)."""
        results = []
        for article in articles:
            text = article.get("abstract", "")
            title = article.get("title", "")
            if not text:
                pico = self._empty_pico()
            else:
                pico = self.extract(text, title)
            pico["pmid"] = article.get("pmid", "")
            pico["source"] = article.get("source", "")
            results.append(pico)
        return results

    def _extract_with_llm(self, text: str) -> dict:
        prompt = f"""Extract PICO elements from this medical text:

{text[:3000]}

Return JSON only."""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"PICO LLM extraction failed: {exc}")
            return {}

    def _extract_regex(self, text: str) -> dict:
        """
        Regex-based PICO extraction — handles common patterns.
        Not as accurate as LLM but reliable offline.
        """
        text_lower = text.lower()

        # Population patterns
        pop_patterns = [
            r"patients? with ([^,\.;]+(?:disease|disorder|syndrome|cancer|diabetes|hypertension|infection)[^,\.;]*)",
            r"adults? with ([^,\.;]+)",
            r"children? with ([^,\.;]+)",
            r"(\d+)\s*patients?",
            r"n\s*=\s*(\d+)",
        ]
        population = self._first_match(pop_patterns, text_lower)

        # Intervention patterns
        inter_patterns = [
            r"treated with ([^,\.;]+)",
            r"administered ([^,\.;]+)",
            r"received ([^,\.;]+)",
            r"treatment with ([^,\.;]+)",
            r"randomized to ([^,\.;]+)",
        ]
        intervention = self._first_match(inter_patterns, text_lower)

        # Comparison patterns
        comp_patterns = [
            r"compared (?:to|with) ([^,\.;]+)",
            r"versus ([^,\.;]+)",
            r"vs\.? ([^,\.;]+)",
            r"placebo",
            r"control group",
        ]
        comparison = self._first_match(comp_patterns, text_lower)

        # Outcome patterns
        outcome_patterns = [
            r"(?:primary )?outcome[s]? (?:was|were|included?) ([^\.;]+)",
            r"(?:significant(?:ly)?) (?:reduced?|improved?|increased?) ([^\.;]+)",
            r"(?:mortality|survival|response rate|remission|progression)[^\.;]*",
        ]
        outcomes = []
        for pat in outcome_patterns:
            matches = re.findall(pat, text_lower)
            outcomes.extend(matches[:2])

        # Study design inference
        study_design = _infer_study_design_text(text_lower)

        # Condition extraction
        condition_patterns = [
            r"(type [12] diabetes|t2dm|t1dm)",
            r"(breast cancer|lung cancer|colorectal cancer|prostate cancer)",
            r"(heart failure|myocardial infarction|coronary artery disease)",
            r"(alzheimer['\s]s disease|dementia|parkinson['\s]s)",
            r"(hypertension|high blood pressure)",
            r"(covid-19|sars-cov-2|coronavirus)",
            r"(depression|anxiety|schizophrenia)",
            r"(stroke|cerebrovascular disease)",
        ]
        condition = self._first_match(condition_patterns, text_lower)

        pico_quality = _score_pico_completeness(population, intervention, comparison, outcomes)

        return {
            "population": population or "not extracted",
            "condition": condition or "not extracted",
            "intervention": intervention or "not extracted",
            "comparison": comparison,
            "outcomes": outcomes[:5],
            "study_design": study_design,
            "pico_quality": round(pico_quality, 2),
            "extraction_method": "regex",
        }

    def _first_match(self, patterns: list[str], text: str) -> Optional[str]:
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                return m.group(1).strip()[:200] if m.lastindex else m.group(0).strip()[:200]
        return None

    def _empty_pico(self) -> dict:
        return {
            "population": None,
            "condition": None,
            "intervention": None,
            "comparison": None,
            "outcomes": [],
            "study_design": "unknown",
            "pico_quality": 0.0,
            "extraction_method": "empty",
        }


def _infer_study_design_text(text: str) -> str:
    if "meta-analysis" in text:
        return "meta-analysis"
    if "systematic review" in text:
        return "systematic-review"
    if "randomized" in text and ("controlled" in text or "rct" in text):
        return "rct"
    if "clinical trial" in text:
        return "rct"
    if "cohort study" in text or "prospective cohort" in text:
        return "cohort"
    if "case-control" in text or "case control" in text:
        return "case-control"
    if "case report" in text or "case series" in text:
        return "case-report"
    if "review" in text:
        return "review"
    if "observational" in text:
        return "observational"
    return "unknown"


def _score_pico_completeness(
    population: Optional[str],
    intervention: Optional[str],
    comparison: Optional[str],
    outcomes: list,
) -> float:
    score = 0.0
    if population:
        score += 0.3
    if intervention:
        score += 0.3
    if comparison:
        score += 0.2
    if outcomes:
        score += 0.2
    return score
