"""
OpenFDA API client — free, no auth required (1000 req/day without key).
https://open.fda.gov/apis/
Covers: drug adverse events, drug labels, drug recalls, device events.
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


OPENFDA_BASE = "https://api.fda.gov"


class OpenFDAClient:
    """
    OpenFDA — most authoritative source for US drug safety data.
    Adverse events from FDA FAERS database.
    Drug labels from SPL (Structured Product Labeling).
    """

    SOURCE_NAME = "openfda"
    CREDIBILITY = 0.95

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalResearchEngine/1.0"})
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 1.0:  # Conservative: 1 req/s for no-key usage
            time.sleep(1.0 - elapsed)
        self._last_request = time.time()

    def get_drug_adverse_events(
        self,
        drug_name: str,
        max_results: int = 20,
    ) -> list[dict]:
        """
        Get adverse event reports for a specific drug from FAERS.
        Returns deduplicated reaction terms with counts.
        """
        self._rate_limit()
        params = {
            "search": f'patient.drug.medicinalproduct:"{drug_name}"',
            "limit": min(max_results, 100),
        }
        try:
            resp = self._session.get(
                f"{OPENFDA_BASE}/drug/event.json", params=params, timeout=self.timeout
            )
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            return [self._parse_adverse_event(r, drug_name) for r in results]
        except Exception as exc:
            logger.error(f"OpenFDA adverse events error for {drug_name}: {exc}")
            return []

    def get_adverse_event_summary(self, drug_name: str) -> dict:
        """Get aggregated reaction counts for drug top adverse events."""
        self._rate_limit()
        params = {
            "search": f'patient.drug.medicinalproduct:"{drug_name}"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": 20,
        }
        try:
            resp = self._session.get(
                f"{OPENFDA_BASE}/drug/event.json", params=params, timeout=self.timeout
            )
            if resp.status_code == 404:
                return {}
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            return {
                "drug": drug_name,
                "top_reactions": [
                    {"reaction": r.get("term", ""), "count": r.get("count", 0)}
                    for r in results
                ],
                "source": self.SOURCE_NAME,
            }
        except Exception as exc:
            logger.error(f"OpenFDA summary error for {drug_name}: {exc}")
            return {}

    def get_drug_label(self, drug_name: str) -> Optional[dict]:
        """
        Get FDA-approved drug label (prescribing information).
        Contains: indications, contraindications, warnings, dosing.
        """
        self._rate_limit()
        params = {
            "search": f"openfda.brand_name:{drug_name}+openfda.generic_name:{drug_name}",
            "limit": 1,
        }
        try:
            resp = self._session.get(
                f"{OPENFDA_BASE}/drug/label.json", params=params, timeout=self.timeout
            )
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if not results:
                return None
            label = results[0]
            return {
                "drug": drug_name,
                "brand_names": label.get("openfda", {}).get("brand_name", []),
                "generic_name": label.get("openfda", {}).get("generic_name", []),
                "indications": " ".join(label.get("indications_and_usage", [])),
                "contraindications": " ".join(label.get("contraindications", [])),
                "warnings": " ".join(label.get("warnings", []))[:2000],
                "dosage": " ".join(label.get("dosage_and_administration", [])),
                "drug_interactions": " ".join(label.get("drug_interactions", [])),
                "adverse_reactions": " ".join(label.get("adverse_reactions", []))[:2000],
                "mechanism": " ".join(label.get("clinical_pharmacology", []))[:1000],
                "source": self.SOURCE_NAME,
                "credibility": self.CREDIBILITY,
            }
        except Exception as exc:
            logger.error(f"OpenFDA label error for {drug_name}: {exc}")
            return None

    def get_drug_recalls(self, drug_name: str, max_results: int = 10) -> list[dict]:
        """Get FDA drug recalls."""
        self._rate_limit()
        params = {
            "search": f"product_description:{drug_name}",
            "limit": min(max_results, 100),
        }
        try:
            resp = self._session.get(
                f"{OPENFDA_BASE}/drug/enforcement.json", params=params, timeout=self.timeout
            )
            if resp.status_code == 404:
                return []
            resp.raise_for_status()
            data = resp.json()
            return [
                {
                    "recall_number": r.get("recall_number", ""),
                    "product": r.get("product_description", ""),
                    "reason": r.get("reason_for_recall", ""),
                    "status": r.get("status", ""),
                    "classification": r.get("classification", ""),  # Class I/II/III
                    "date": r.get("recall_initiation_date", ""),
                    "source": self.SOURCE_NAME,
                }
                for r in data.get("results", [])
            ]
        except Exception as exc:
            logger.error(f"OpenFDA recalls error for {drug_name}: {exc}")
            return []

    def _parse_adverse_event(self, raw: dict, drug_name: str) -> dict:
        patient = raw.get("patient", {})
        reactions = [
            r.get("reactionmeddrapt", "")
            for r in patient.get("reaction", [])
            if isinstance(r, dict)
        ]
        serious = raw.get("serious", 0)
        return {
            "report_id": raw.get("safetyreportid", ""),
            "drug": drug_name,
            "reactions": reactions,
            "serious": bool(int(serious)) if str(serious).isdigit() else False,
            "patient_age": patient.get("patientonsetage", None),
            "patient_sex": patient.get("patientsex", None),
            "outcome": patient.get("patientdeath", None),
            "report_date": raw.get("receivedate", ""),
            "source": self.SOURCE_NAME,
            "credibility": self.CREDIBILITY,
        }
