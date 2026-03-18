"""
ClinicalTrials.gov API v2 client — free, no auth required.
API docs: https://clinicaltrials.gov/data-api/api
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


CTGOV_BASE = "https://clinicaltrials.gov/api/v2"


class ClinicalTrialsClient:
    """
    ClinicalTrials.gov v2 REST API.
    Returns real trial records: NCT IDs, phases, conditions, interventions,
    eligibility criteria, enrollment, status, results.
    """

    SOURCE_NAME = "clinicaltrials"
    CREDIBILITY = 0.90

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "MedicalResearchEngine/1.0"})
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        self._last_request = time.time()

    def search(
        self,
        query: str,
        condition: Optional[str] = None,
        intervention: Optional[str] = None,
        status: Optional[str] = None,
        phase: Optional[str] = None,
        max_results: int = 20,
    ) -> list[dict]:
        """
        Search clinical trials.
        status: RECRUITING | COMPLETED | ACTIVE_NOT_RECRUITING | TERMINATED
        phase: PHASE1 | PHASE2 | PHASE3 | PHASE4 | NA
        """
        self._rate_limit()
        params: dict = {
            "format": "json",
            "pageSize": min(max_results, 1000),
        }
        if query:
            params["query.term"] = query
        if condition:
            params["query.cond"] = condition
        if intervention:
            params["query.intr"] = intervention
        if status:
            params["filter.overallStatus"] = status
        if phase:
            params["filter.phase"] = phase

        try:
            resp = self._session.get(
                f"{CTGOV_BASE}/studies", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            studies = data.get("studies", [])
            results = [self._parse_study(s) for s in studies]
            logger.info(f"ClinicalTrials '{query[:60]}' → {len(results)} trials")
            return results
        except Exception as exc:
            logger.error(f"ClinicalTrials search error: {exc}")
            return []

    def get_trial(self, nct_id: str) -> Optional[dict]:
        """Fetch a single trial by NCT ID."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{CTGOV_BASE}/studies/{nct_id}",
                params={"format": "json"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return self._parse_study(resp.json())
        except Exception as exc:
            logger.error(f"ClinicalTrials fetch {nct_id} error: {exc}")
            return None

    def search_by_condition(self, condition: str, max_results: int = 15) -> list[dict]:
        return self.search("", condition=condition, max_results=max_results)

    def search_recruiting(self, condition: str, max_results: int = 10) -> list[dict]:
        return self.search("", condition=condition, status="RECRUITING",
                           max_results=max_results)

    def _parse_study(self, study: dict) -> dict:
        proto = study.get("protocolSection", {})
        id_mod = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        desc_mod = proto.get("descriptionModule", {})
        cond_mod = proto.get("conditionsModule", {})
        inter_mod = proto.get("armsInterventionsModule", {})
        elig_mod = proto.get("eligibilityModule", {})
        outcomes_mod = proto.get("outcomesModule", {})
        design_mod = proto.get("designModule", {})
        sponsor_mod = proto.get("sponsorCollaboratorsModule", {})

        interventions = [
            i.get("interventionName", "")
            for i in inter_mod.get("interventions", [])
            if isinstance(i, dict)
        ]

        primary_outcomes = [
            o.get("measure", "")
            for o in outcomes_mod.get("primaryOutcomes", [])
            if isinstance(o, dict)
        ]

        phases = design_mod.get("phases", [])

        return {
            "nct_id": id_mod.get("nctId", ""),
            "title": id_mod.get("briefTitle", ""),
            "official_title": id_mod.get("officialTitle", ""),
            "status": status_mod.get("overallStatus", ""),
            "phase": phases[0] if phases else "N/A",
            "conditions": cond_mod.get("conditions", []),
            "interventions": interventions[:5],
            "eligibility": elig_mod.get("eligibilityCriteria", "")[:1000],
            "brief_summary": desc_mod.get("briefSummary", ""),
            "detailed_description": desc_mod.get("detailedDescription", "")[:2000],
            "primary_outcomes": primary_outcomes[:5],
            "enrollment": design_mod.get("enrollmentInfo", {}).get("count", 0),
            "study_type": design_mod.get("studyType", ""),
            "start_date": status_mod.get("startDateStruct", {}).get("date", ""),
            "completion_date": status_mod.get("completionDateStruct", {}).get("date", ""),
            "sponsor": sponsor_mod.get("leadSponsor", {}).get("name", ""),
            "has_results": study.get("hasResults", False),
            "url": f"https://clinicaltrials.gov/study/{id_mod.get('nctId', '')}",
            "source": self.SOURCE_NAME,
            "credibility": self.CREDIBILITY,
        }
