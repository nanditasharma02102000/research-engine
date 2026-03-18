"""Skill 16: Biomarker Interpretation — clinical significance and disease association."""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class BiomarkerInterpretationSkill(BaseSkill):
    """
    Clinical biomarker interpretation: reference ranges, disease associations,
    multi-marker panels, and prognostic significance.
    """

    skill_name = "biomarker_interpretation"
    skill_description = "Interpret clinical biomarkers for diagnostic and prognostic significance"

    SYSTEM_PROMPT = """You are a clinical laboratory specialist, pathologist, and biomarker researcher.
Interpret biomarker levels considering clinical context, pre-test probability, and test performance.
Apply likelihood ratios, Bayes theorem, and evidence-based reference ranges.
Consider pre-analytical variables and assay-specific limitations.
Return ONLY valid JSON."""

    def execute(
        self,
        biomarkers: dict[str, float | str],
        clinical_context: str = "",
        disease_hypothesis: str = "",
    ) -> dict:
        if not biomarkers:
            return self._error_result("No biomarkers provided")

        # Classify each marker against known reference ranges
        classified = {name: _classify_marker(name, value) for name, value in biomarkers.items()}

        # Literature lookup
        literature = []
        if self.fetcher:
            query_terms = list(biomarkers.keys())[:3]
            query = f"biomarker {' '.join(query_terms)} {disease_hypothesis or clinical_context}"
            try:
                lit = self.fetcher.search_all_flat(query, max_per_source=4)
                literature = lit[:10]
            except Exception as exc:
                logger.warning(f"Biomarker lit fetch: {exc}")

            # Also check UniProt for protein biomarkers
            for name in list(biomarkers.keys())[:3]:
                try:
                    proteins = self.fetcher.uniprot.search_proteins(name, max_results=2)
                    for p in proteins:
                        literature.append({
                            "source": "UniProt",
                            "title": p.get("protein_name", name),
                            "abstract": p.get("function", ""),
                            "url": f"https://www.uniprot.org/uniprot/{p.get('accession','')}"
                        })
                except Exception:
                    pass

        # LLM interpretation
        interpretation = {}
        if self._llm_available():
            interpretation = self._llm_interpret(
                biomarkers, classified, clinical_context, disease_hypothesis, literature
            )

        # Algorithmic pattern
        if not interpretation:
            interpretation = _algorithmic_interpretation(classified)

        return self._base_result(
            biomarkers_submitted=biomarkers,
            individual_classification=classified,
            abnormal_count=sum(1 for c in classified.values() if c.get("status") != "normal"),
            literature_found=len(literature),
            interpretation=interpretation,
            clinical_context=clinical_context or None,
        )

    def _llm_interpret(
        self,
        markers: dict,
        classified: dict,
        context: str,
        hypothesis: str,
        literature: list,
    ) -> dict:
        marker_str = "; ".join(
            f"{k}={v} ({classified.get(k, {}).get('status', 'unknown')}, ref: {classified.get(k, {}).get('reference_range', '?')})"
            for k, v in markers.items()
        )
        lit_str = "\n".join(
            f"- [{r.get('source','')}] {r.get('title','')[:80]}" for r in literature[:5]
        )
        prompt = f"""Biomarker panel interpretation:
Markers: {marker_str}
Clinical context: {context or 'not provided'}
Disease hypothesis: {hypothesis or 'none stated'}

Supporting literature:
{lit_str}

Provide comprehensive biomarker interpretation.
Return JSON:
{{
  "overall_pattern": "description of multi-marker pattern",
  "disease_associations": [
    {{"disease": "name", "likelihood": "high|moderate|low", "supporting_markers": ["m1"], "conflicting_markers": []}}
  ],
  "critical_values": [
    {{"marker": "name", "value": "value", "action_required": "immediate action"}}
  ],
  "prognostic_implications": "prognosis based on marker levels",
  "recommended_follow_up": ["test1", "test2"],
  "confounders_to_consider": ["confounder1"],
  "confidence": "high|moderate|low"
}}"""
        try:
            return self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning(f"Biomarker LLM failed: {exc}")
            return {}


# ────────────────────── reference ranges ──────────────────────

REFERENCE_RANGES: dict[str, dict] = {
    # Metabolic
    "glucose": {"low": 70, "high": 100, "unit": "mg/dL", "critical_high": 500, "critical_low": 50},
    "hba1c": {"low": 0, "high": 5.7, "unit": "%", "critical_high": 14},
    "creatinine": {"low": 0.6, "high": 1.2, "unit": "mg/dL", "critical_high": 10},
    "bun": {"low": 7, "high": 20, "unit": "mg/dL"},
    # Liver
    "alt": {"low": 0, "high": 56, "unit": "U/L", "critical_high": 1000},
    "ast": {"low": 0, "high": 40, "unit": "U/L", "critical_high": 1000},
    "bilirubin": {"low": 0, "high": 1.2, "unit": "mg/dL", "critical_high": 20},
    # Cardiac
    "troponin": {"low": 0, "high": 0.04, "unit": "ng/mL", "critical_high": 1.0},
    "bnp": {"low": 0, "high": 100, "unit": "pg/mL", "critical_high": 1000},
    "ck_mb": {"low": 0, "high": 5, "unit": "ng/mL"},
    # Blood count
    "hemoglobin": {"low": 12.0, "high": 17.5, "unit": "g/dL", "critical_low": 7.0},
    "wbc": {"low": 4.5, "high": 11.0, "unit": "x10^9/L", "critical_high": 30},
    "platelets": {"low": 150, "high": 400, "unit": "x10^9/L", "critical_low": 20},
    # Thyroid
    "tsh": {"low": 0.4, "high": 4.0, "unit": "mIU/L"},
    "free_t4": {"low": 0.9, "high": 1.8, "unit": "ng/dL"},
    # Inflammatory
    "crp": {"low": 0, "high": 3.0, "unit": "mg/L"},
    "esr": {"low": 0, "high": 20, "unit": "mm/hr"},
    "ferritin": {"low": 12, "high": 300, "unit": "ng/mL"},
}


def _classify_marker(name: str, value: float | str) -> dict:
    key = name.lower().replace(" ", "_").replace("-", "_")
    ref = REFERENCE_RANGES.get(key)
    try:
        val = float(value)
    except (ValueError, TypeError):
        return {"status": "non_numeric", "value": value, "reference_range": "N/A"}

    if ref is None:
        return {"status": "no_reference", "value": val, "reference_range": "unknown"}

    low, high = ref.get("low", 0), ref.get("high", float("inf"))
    c_high = ref.get("critical_high")
    c_low = ref.get("critical_low")
    unit = ref.get("unit", "")
    ref_str = f"{low}-{high} {unit}"

    if c_low is not None and val < c_low:
        status = "critically_low"
    elif c_high is not None and val > c_high:
        status = "critically_high"
    elif val < low:
        status = "low"
    elif val > high:
        status = "high"
    else:
        status = "normal"

    return {"status": status, "value": val, "reference_range": ref_str, "unit": unit}


def _algorithmic_interpretation(classified: dict) -> dict:
    abnormals = {k: v for k, v in classified.items() if v.get("status") not in ("normal", "no_reference", "non_numeric")}
    criticals = {k: v for k, v in classified.items() if "critical" in v.get("status", "")}
    pattern = "All markers within normal limits" if not abnormals else f"{len(abnormals)} abnormal marker(s): {', '.join(abnormals.keys())}"
    return {
        "overall_pattern": pattern,
        "critical_values": [{"marker": k, "value": v["value"], "action_required": "Immediate clinical review"} for k, v in criticals.items()],
        "note": "LLM unavailable — rule-based classification only",
    }
