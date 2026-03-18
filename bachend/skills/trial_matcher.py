"""
Skill 7: Trial Matcher — matches patient profiles to relevant clinical trials.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class TrialMatcherSkill(BaseSkill):
    """
    Matches clinical scenarios to relevant open clinical trials.
    Analyzes eligibility criteria using LLM interpretation.
    """

    skill_name = "trial_matcher"
    skill_description = "Match patient conditions to recruiting clinical trials"

    SYSTEM_PROMPT = """You are a clinical research coordinator and oncologist.
Match patient profiles to clinical trial eligibility criteria.
Consider: diagnosis, stage, prior treatments, age, performance status, biomarkers.
Return ONLY valid JSON."""

    def execute(
        self,
        condition: str,
        patient_profile: dict = None,
        max_trials: int = 10,
        recruiting_only: bool = True,
    ) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Fetch trials
        if recruiting_only:
            trials = self.fetcher.clinicaltrials.search_recruiting(condition, max_results=max_trials)
        else:
            trials = self.fetcher.clinicaltrials.search_by_condition(condition, max_results=max_trials)

        if not trials:
            return self._base_result(
                condition=condition,
                trials_found=0,
                matched_trials=[],
                message="No trials found for this condition",
            )

        # If patient profile provided, use LLM for eligibility matching
        matched = trials
        eligibility_analysis = []
        if patient_profile and self._llm_available():
            matched, eligibility_analysis = self._match_patient_to_trials(
                patient_profile, trials[:10]
            )

        return self._base_result(
            condition=condition,
            patient_profile=patient_profile,
            trials_found=len(trials),
            matched_trials=matched[:max_trials],
            eligibility_analysis=eligibility_analysis,
            recruitment_summary=_summarize_trial_phases(matched),
        )

    def _match_patient_to_trials(
        self, profile: dict, trials: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        trial_summaries = "\n".join(
            f"[{t.get('nct_id','')}] {t.get('title','')[:80]}\n"
            f"  Phase: {t.get('phase','?')}, Status: {t.get('status','?')}\n"
            f"  Eligibility: {t.get('eligibility','')[:200]}"
            for t in trials[:8]
        )

        prompt = f"""Patient profile:
{_profile_to_text(profile)}

Available trials:
{trial_summaries}

For each trial, assess if this patient is likely eligible.
Return JSON:
{{
  "matches": [
    {{
      "nct_id": "NCTXXXXXXXX",
      "match_score": 0.0-1.0,
      "eligibility_verdict": "likely_eligible|possibly_eligible|likely_ineligible",
      "reasons": ["reason1"],
      "key_criteria_met": ["criteria1"],
      "key_criteria_not_met": ["criteria2"]
    }}
  ]
}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            matches = result.get("matches", [])
            # Map scores back to trials
            nct_scores = {m.get("nct_id", ""): m for m in matches}
            matched_trials = []
            for trial in trials:
                nct = trial.get("nct_id", "")
                match_info = nct_scores.get(nct, {})
                trial["match_score"] = match_info.get("match_score", 0.0)
                trial["eligibility_verdict"] = match_info.get("eligibility_verdict", "unknown")
                matched_trials.append(trial)
            matched_trials.sort(key=lambda x: x.get("match_score", 0), reverse=True)
            return matched_trials, matches
        except Exception as exc:
            logger.warning(f"Trial matching LLM failed: {exc}")
            return trials, []


def _profile_to_text(profile: dict) -> str:
    lines = []
    for k, v in profile.items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines) if lines else "No profile provided"


def _summarize_trial_phases(trials: list[dict]) -> dict:
    from collections import Counter
    phases = Counter(t.get("phase", "N/A") for t in trials)
    statuses = Counter(t.get("status", "N/A") for t in trials)
    return {"phases": dict(phases), "statuses": dict(statuses)}
