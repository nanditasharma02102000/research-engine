"""
ChEMBL REST API client — free, no auth required.
https://www.ebi.ac.uk/chembl/api/
World's largest bioactivity database: drugs, targets, bioassays.
"""
from __future__ import annotations

import time
from typing import Optional
import requests
from loguru import logger


CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"


class ChEMBLClient:
    """
    ChEMBL — bioactivity database for drug discovery.
    Covers: compounds, targets, bioactivities, mechanisms, drug indications.
    """

    SOURCE_NAME = "chembl"
    CREDIBILITY = 0.90

    def __init__(self, timeout: int = 30):
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "MedicalResearchEngine/1.0",
            "Accept": "application/json",
        })
        self._last_request = 0.0

    def _rate_limit(self):
        elapsed = time.time() - self._last_request
        if elapsed < 0.5:
            time.sleep(0.5 - elapsed)
        self._last_request = time.time()

    def search_compound(self, name: str, max_results: int = 10) -> list[dict]:
        """Search for compounds by name/synonym."""
        self._rate_limit()
        params = {
            "pref_name__icontains": name,
            "format": "json",
            "limit": min(max_results, 1000),
        }
        try:
            resp = self._session.get(
                f"{CHEMBL_BASE}/molecule.json", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            mols = data.get("molecules", [])
            logger.info(f"ChEMBL compound '{name}' → {len(mols)} results")
            return [self._parse_molecule(m) for m in mols]
        except Exception as exc:
            logger.error(f"ChEMBL compound search error: {exc}")
            return []

    def get_compound(self, chembl_id: str) -> Optional[dict]:
        """Get compound by ChEMBL ID (e.g. 'CHEMBL25' for aspirin)."""
        self._rate_limit()
        try:
            resp = self._session.get(
                f"{CHEMBL_BASE}/molecule/{chembl_id}.json", timeout=self.timeout
            )
            resp.raise_for_status()
            return self._parse_molecule(resp.json())
        except Exception as exc:
            logger.error(f"ChEMBL get {chembl_id} error: {exc}")
            return None

    def get_drug_mechanisms(self, chembl_id: str) -> list[dict]:
        """Get mechanisms of action for a drug."""
        self._rate_limit()
        params = {"molecule_chembl_id": chembl_id, "format": "json"}
        try:
            resp = self._session.get(
                f"{CHEMBL_BASE}/mechanism.json", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            mechs = data.get("mechanisms", [])
            return [
                {
                    "mechanism": m.get("mechanism_of_action", ""),
                    "target_name": m.get("target_name", ""),
                    "target_type": m.get("target_type", ""),
                    "action_type": m.get("action_type", ""),
                    "chembl_id": chembl_id,
                    "source": self.SOURCE_NAME,
                }
                for m in mechs
            ]
        except Exception as exc:
            logger.error(f"ChEMBL mechanisms error: {exc}")
            return []

    def get_drug_indications(self, chembl_id: str) -> list[dict]:
        """Get approved/trial indications for a drug."""
        self._rate_limit()
        params = {"molecule_chembl_id": chembl_id, "format": "json"}
        try:
            resp = self._session.get(
                f"{CHEMBL_BASE}/drug_indication.json", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            indications = data.get("drug_indications", [])
            return [
                {
                    "indication": ind.get("efo_term", ""),
                    "disease_id": ind.get("efo_id", ""),
                    "max_phase": ind.get("max_phase_for_ind", 0),
                    "references": [r.get("ref_id", "") for r in ind.get("indication_refs", [])],
                    "chembl_id": chembl_id,
                    "source": self.SOURCE_NAME,
                }
                for ind in indications
            ]
        except Exception as exc:
            logger.error(f"ChEMBL indications error: {exc}")
            return []

    def get_bioactivities(
        self,
        target_name: str,
        activity_type: str = "IC50",
        max_results: int = 20,
    ) -> list[dict]:
        """Get bioactivity data for compounds against a target."""
        self._rate_limit()
        params = {
            "target_pref_name__icontains": target_name,
            "standard_type": activity_type,
            "format": "json",
            "limit": min(max_results, 1000),
        }
        try:
            resp = self._session.get(
                f"{CHEMBL_BASE}/activity.json", params=params, timeout=self.timeout
            )
            resp.raise_for_status()
            data = resp.json()
            activities = data.get("activities", [])
            return [
                {
                    "molecule": a.get("molecule_pref_name", ""),
                    "chembl_id": a.get("molecule_chembl_id", ""),
                    "activity_type": a.get("standard_type", ""),
                    "value": a.get("standard_value"),
                    "units": a.get("standard_units", ""),
                    "relation": a.get("standard_relation", ""),
                    "target": a.get("target_pref_name", ""),
                    "assay_description": a.get("assay_description", ""),
                    "source": self.SOURCE_NAME,
                }
                for a in activities
            ]
        except Exception as exc:
            logger.error(f"ChEMBL bioactivities error: {exc}")
            return []

    def _parse_molecule(self, m: dict) -> dict:
        props = m.get("molecule_properties") or {}
        structures = m.get("molecule_structures") or {}
        return {
            "chembl_id": m.get("molecule_chembl_id", ""),
            "name": m.get("pref_name", ""),
            "type": m.get("molecule_type", ""),
            "max_phase": m.get("max_phase", 0),
            "oral": m.get("oral", False),
            "therapeutic_flag": m.get("therapeutic_flag", False),
            "first_approval": m.get("first_approval"),
            "smiles": structures.get("canonical_smiles", ""),
            "molecular_weight": props.get("full_mwt"),
            "alogp": props.get("alogp"),
            "hbd": props.get("hbd"),
            "hba": props.get("hba"),
            "ro5_violations": props.get("num_ro5_violations"),
            "url": f"https://www.ebi.ac.uk/chembl/compound_report_card/{m.get('molecule_chembl_id', '')}",
            "source": self.SOURCE_NAME,
            "credibility": self.CREDIBILITY,
        }
