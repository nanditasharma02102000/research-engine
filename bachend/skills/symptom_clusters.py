"""Skill 15: Symptom Cluster Analysis — pattern recognition and phenotypic grouping."""
from __future__ import annotations
import math
from itertools import combinations
from .base_skill import BaseSkill
from loguru import logger


class SymptomClustersSkill(BaseSkill):
    """
    Identify co-occurring symptom clusters, phenotypic patterns, and
    disease associations using co-occurrence analysis + LLM reasoning.
    """

    skill_name = "symptom_clusters"
    skill_description = "Identify phenotypic symptom clusters and disease pattern associations"

    SYSTEM_PROMPT = """You are a clinical phenomics expert and medical AI researcher.
Analyze symptom co-occurrence patterns to identify distinct disease phenotypes and clusters.
Apply medical knowledge of pathophysiology, systems-based medicine, and syndromic diagnoses.
Return ONLY valid JSON."""

    def execute(
        self,
        symptom_list: list[str],
        disease_query: str = "",
    ) -> dict:
        if not symptom_list or len(symptom_list) < 2:
            return self._error_result("Need at least 2 symptoms for cluster analysis")

        # Build pairwise co-occurrence proxy from symptom semantics
        pairs = list(combinations(symptom_list, 2))
        co_occurrence = _build_co_occurrence(symptom_list)

        # Literature evidence
        query = disease_query or f"symptom cluster {' '.join(symptom_list[:3])}"
        literature = []
        if self.fetcher:
            try:
                results = self.fetcher.search_all_flat(query, max_per_source=4)
                literature = results[:10]
            except Exception as exc:
                logger.warning(f"Literature fetch: {exc}")

        # Extract entities: possible syndromes from Wikipedia
        wiki_syndromes = []
        if self.fetcher and symptom_list:
            try:
                results = self.fetcher.wikipedia.search(
                    f"syndrome {symptom_list[0]} {symptom_list[1] if len(symptom_list) > 1 else ''}",
                    max_results=3,
                )
                wiki_syndromes = [r.get("title", "") for r in results] if isinstance(results, list) else []
            except Exception:
                pass

        # Known clusters (rule-based)
        rule_clusters = _rule_clusters(symptom_list)

        # LLM cluster analysis
        cluster_analysis = {}
        if self._llm_available():
            cluster_analysis = self._llm_cluster(symptom_list, co_occurrence, rule_clusters, literature, wiki_syndromes)

        return self._base_result(
            symptom_list=symptom_list,
            pairwise_count=len(pairs),
            co_occurrence_scores=co_occurrence[:10],
            rule_based_clusters=rule_clusters,
            candidate_syndromes=wiki_syndromes,
            llm_cluster_analysis=cluster_analysis,
            literature_references=len(literature),
        )

    def _llm_cluster(
        self,
        symptoms: list[str],
        co_occur: list[dict],
        rule_clusters: list[dict],
        literature: list[dict],
        syndromes: list[str],
    ) -> dict:
        top_pairs = "; ".join(
            f"{c['symptom_a']}+{c['symptom_b']}({c['score']:.2f})" for c in co_occur[:6]
        )
        rule_str = "; ".join(c.get("cluster_name", "") for c in rule_clusters)
        lit_str = "\n".join(
            f"- {r.get('source','')} | {r.get('title','')[:80]}" for r in literature[:5]
        )
        prompt = f"""Symptom cluster analysis:
Symptoms: {', '.join(symptoms)}
High co-occurrence pairs: {top_pairs}
Rule-based cluster matches: {rule_str if rule_str else 'none'}
Candidate syndromes from Wikipedia: {', '.join(syndromes[:3])}
Literature:
{lit_str}

Identify distinct symptom clusters and their clinical phenotypes.
Return JSON:
{{
  "clusters": [
    {{
      "cluster_id": 1,
      "symptoms_in_cluster": ["s1", "s2"],
      "proposed_phenotype": "clinical name",
      "pathophysiology": "brief mechanism",
      "associated_diagnoses": ["dx1", "dx2"],
      "confidence": "high|moderate|low"
    }}
  ],
  "dominant_cluster": "most clinically significant cluster",
  "rare_syndrome_flags": ["any rare syndrome suggested by combination"],
  "recommended_specialties": ["specialist1", "specialist2"],
  "clinical_summary": "overall pattern interpretation"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Symptom cluster LLM failed: {exc}")
            return {}


# ────────────────────── helpers ──────────────────────

def _build_co_occurrence(symptoms: list[str]) -> list[dict]:
    """Semantic co-occurrence score based on known symptom groupings (proxy for real epidemiology)."""
    known_co = {
        frozenset(["fever", "chills", "rigors"]): 0.95,
        frozenset(["chest pain", "dyspnea", "diaphoresis"]): 0.90,
        frozenset(["headache", "photophobia", "neck stiffness"]): 0.92,
        frozenset(["nausea", "vomiting", "diarrhea"]): 0.88,
        frozenset(["fatigue", "weight loss", "night sweats"]): 0.85,
        frozenset(["polyuria", "polydipsia", "weight loss"]): 0.93,
        frozenset(["rash", "fever", "arthralgia"]): 0.80,
        frozenset(["edema", "dyspnea", "orthopnea"]): 0.87,
    }
    results = []
    pairs = list(combinations(symptoms, 2))
    for a, b in pairs:
        key = frozenset([a.lower(), b.lower()])
        score = known_co.get(key, 0.0)
        if score == 0.0:
            # Penalised default
            score = 0.1 + 0.1 * _symptom_system_overlap(a, b)
        results.append({"symptom_a": a, "symptom_b": b, "score": round(score, 3)})
    return sorted(results, key=lambda x: -x["score"])


def _symptom_system_overlap(a: str, b: str) -> float:
    """Heuristic system overlap for unknown pairs."""
    system_map = {
        "cardiovascular": ["chest pain", "palpitations", "edema", "syncope", "dyspnea"],
        "respiratory": ["dyspnea", "cough", "wheezing", "hemoptysis", "stridor"],
        "neuro": ["headache", "dizziness", "weakness", "confusion", "seizure"],
        "gi": ["nausea", "vomiting", "diarrhea", "abdominal pain", "jaundice"],
        "constitutional": ["fever", "fatigue", "weight loss", "night sweats", "chills"],
    }
    for sys, terms in system_map.items():
        if any(t in a.lower() for t in terms) and any(t in b.lower() for t in terms):
            return 1.0
    return 0.0


def _rule_clusters(symptoms: list[str]) -> list[dict]:
    """Named clinical syndrome pattern matching."""
    SYNDROME_PATTERNS = [
        {"cluster_name": "Meningitis triad", "required": {"headache", "fever", "neck stiffness"}, "min_match": 2},
        {"cluster_name": "Cardiac ischemia", "required": {"chest pain", "dyspnea", "diaphoresis"}, "min_match": 2},
        {"cluster_name": "Diabetic presentation", "required": {"polyuria", "polydipsia", "weight loss"}, "min_match": 2},
        {"cluster_name": "Constitutional B symptoms", "required": {"fever", "night sweats", "weight loss"}, "min_match": 2},
        {"cluster_name": "GI gastroenteritis", "required": {"nausea", "vomiting", "diarrhea"}, "min_match": 2},
        {"cluster_name": "Heart failure", "required": {"dyspnea", "edema", "fatigue"}, "min_match": 2},
        {"cluster_name": "Sepsis", "required": {"fever", "tachycardia", "confusion"}, "min_match": 2},
    ]
    sl = {s.lower() for s in symptoms}
    matches = []
    for pattern in SYNDROME_PATTERNS:
        overlap = len(sl & pattern["required"])
        if overlap >= pattern["min_match"]:
            matches.append({
                "cluster_name": pattern["cluster_name"],
                "matched_symptoms": list(sl & pattern["required"]),
                "match_score": overlap / len(pattern["required"]),
            })
    return sorted(matches, key=lambda x: -x["match_score"])
