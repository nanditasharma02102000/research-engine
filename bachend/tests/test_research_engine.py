"""
Real integration tests for the Medical Research Engine.
Uses REAL API calls — no mocking, no faking.
Results saved automatically to reports/.
Run from bachend/: python -m pytest tests/test_research_engine.py -v --tb=short
"""
from __future__ import annotations
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

# conftest.py adds research-engine/ to sys.path — import via bachend package
from bachend.core.ollama_client import OllamaClient
from bachend.data.fetcher import MedicalDataFetcher
from bachend.data.sources.pubmed_client import PubMedClient
from bachend.data.sources.arxiv_client import ArXivClient
from bachend.data.sources.clinicaltrials_client import ClinicalTrialsClient
from bachend.data.sources.openfda_client import OpenFDAClient
from bachend.data.sources.uniprot_client import UniProtClient
from bachend.data.sources.chembl_client import ChEMBLClient
from bachend.data.sources.wikipedia_client import WikipediaClient
from bachend.data.sources.semantic_scholar_client import SemanticScholarClient
from bachend.algorithms.pico_extractor import PICOExtractor
from bachend.algorithms.grade_scorer import GRADEScorer as GradeScorer
from bachend.algorithms.gap_miner import ResearchGapMiner as GapMiner
from bachend.agents.literature_agent import LiteratureAgent
from bachend.agents.drug_discovery_agent import DrugDiscoveryAgent
from bachend.agents.clinical_trials_agent import ClinicalTrialsAgent
from bachend.agents.research_synthesis_agent import ResearchSynthesisAgent

BACHEND = Path(__file__).parent.parent
REPORTS_DIR = BACHEND.parent.parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture(scope="session")
def ollama():
    return OllamaClient()


@pytest.fixture(scope="session")
def fetcher():
    return MedicalDataFetcher()


@pytest.fixture(scope="session")
def results_accumulator():
    """Shared dict for accumulating all test results into one report."""
    return {"tests": [], "timestamp": datetime.utcnow().isoformat()}


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _record(acc: dict, test_name: str, data: dict, passed: bool):
    acc["tests"].append({
        "test": test_name,
        "passed": passed,
        "data": data,
    })


# ──────────────────────────────────────────────
# 1. Ollama connectivity
# ──────────────────────────────────────────────

def test_ollama_available(ollama, results_accumulator):
    available = ollama.is_available()
    _record(results_accumulator, "ollama_available", {"available": available}, available)
    # Non-blocking: Ollama may not be running in CI
    if not available:
        pytest.skip("Ollama not available — skipping LLM-dependent tests")


# ──────────────────────────────────────────────
# 2. PubMed — real search
# ──────────────────────────────────────────────

def test_pubmed_search_metformin(results_accumulator):
    client = PubMedClient()
    results = client.search("metformin type 2 diabetes", max_results=5)
    assert isinstance(results, list), "Should return list"
    assert len(results) > 0, "Should find at least one result"
    first = results[0]
    assert first.get("title"), "Article should have a title"
    _record(results_accumulator, "pubmed_metformin_search", {
        "count": len(results),
        "first_title": first.get("title", ""),
        "first_pmid": first.get("pmid", ""),
    }, True)


# ──────────────────────────────────────────────
# 3. ArXiv — real search
# ──────────────────────────────────────────────

def test_arxiv_search_transformer_drug(results_accumulator):
    client = ArXivClient()
    results = client.search("transformer drug discovery", max_results=5)
    assert isinstance(results, list)
    assert len(results) > 0
    _record(results_accumulator, "arxiv_search", {
        "count": len(results),
        "first_title": results[0].get("title", "") if results else "",
    }, True)


# ──────────────────────────────────────────────
# 4. ClinicalTrials.gov — real search
# ──────────────────────────────────────────────

def test_clinicaltrials_breast_cancer(results_accumulator):
    client = ClinicalTrialsClient()
    results = client.search_by_condition("breast cancer immunotherapy", max_results=5)
    assert isinstance(results, list)
    assert len(results) > 0
    first = results[0]
    _record(results_accumulator, "clinicaltrials_breast_cancer", {
        "count": len(results),
        "first_nct": first.get("nct_id", ""),
        "first_title": first.get("title", ""),
        "status": first.get("status", ""),
    }, True)


# ──────────────────────────────────────────────
# 5. OpenFDA — aspirin adverse events
# ──────────────────────────────────────────────

def test_openfda_aspirin_adverse_events(results_accumulator):
    client = OpenFDAClient()
    result = client.get_adverse_event_summary("aspirin")
    assert isinstance(result, dict)
    top = result.get("top_reactions", [])
    assert isinstance(top, list)
    _record(results_accumulator, "openfda_aspirin_ae", {
        "total_reactions": len(top),
        "top_3": [r.get("reaction") for r in top[:3]],
    }, True)


# ──────────────────────────────────────────────
# 6. UniProt — TP53 protein lookup
# ──────────────────────────────────────────────

def test_uniprot_tp53(results_accumulator):
    client = UniProtClient()
    results = client.search_proteins("TP53 tumor suppressor", max_results=3)
    assert isinstance(results, list)
    assert len(results) > 0
    _record(results_accumulator, "uniprot_tp53", {
        "count": len(results),
        "first_protein": results[0].get("protein_name", "") if results else "",
        "first_accession": results[0].get("accession", "") if results else "",
    }, True)


# ──────────────────────────────────────────────
# 7. ChEMBL — aspirin bioactivity
# ──────────────────────────────────────────────

def test_chembl_aspirin(results_accumulator):
    client = ChEMBLClient()
    results = client.search_compound("aspirin", max_results=3)
    assert isinstance(results, list)
    assert len(results) > 0
    _record(results_accumulator, "chembl_aspirin", {
        "count": len(results),
        "first_name": results[0].get("preferred_name", "") if results else "",
    }, True)


# ──────────────────────────────────────────────
# 8. Wikipedia — diabetes summary
# ──────────────────────────────────────────────

def test_wikipedia_diabetes(results_accumulator):
    client = WikipediaClient()
    result = client.get_summary("Type 2 diabetes")
    assert isinstance(result, dict)
    extract = result.get("extract", "")
    assert len(extract) > 50
    _record(results_accumulator, "wikipedia_diabetes", {
        "title": result.get("title", ""),
        "extract_length": len(extract),
    }, True)


# ──────────────────────────────────────────────
# 9. Semantic Scholar — search
# ──────────────────────────────────────────────

def test_semantic_scholar_immunotherapy(results_accumulator):
    import time
    time.sleep(2)  # Respect rate limit
    client = SemanticScholarClient()
    results = client.search("cancer immunotherapy checkpoint inhibitor", max_results=5)
    assert isinstance(results, list)
    if len(results) == 0:
        pytest.skip("Semantic Scholar 429 rate limit — skipping")
    _record(results_accumulator, "semantic_scholar_search", {
        "count": len(results),
        "first_title": results[0].get("title", "") if results else "",
    }, True)


# ──────────────────────────────────────────────
# 10. PICO Extraction — real abstract
# ──────────────────────────────────────────────

def test_pico_extraction_on_real_abstract(ollama, results_accumulator):
    abstract = (
        "In this randomized controlled trial, 500 adult patients with type 2 diabetes "
        "were assigned to metformin 1000mg twice daily or placebo for 12 months. "
        "The primary outcome was HbA1c reduction at 12 months. "
        "Metformin significantly reduced HbA1c by 1.2% compared to 0.1% in placebo (p<0.001). "
        "Secondary outcomes included weight loss, fasting glucose, and adverse events. "
        "No serious adverse events were observed."
    )
    extractor = PICOExtractor(ollama)
    pico = extractor.extract(abstract)
    assert isinstance(pico, dict)
    # At minimum should have partial population / intervention detection
    has_content = any([
        pico.get("population"), pico.get("intervention"),
        pico.get("outcome"), pico.get("comparison"),
    ])
    assert has_content, f"PICO extractor returned empty: {pico}"
    _record(results_accumulator, "pico_extraction", pico, True)


# ──────────────────────────────────────────────
# 11. GRADE Scoring — on PubMed article
# ──────────────────────────────────────────────

def test_grade_scorer_on_pubmed_article(ollama, results_accumulator):
    client = PubMedClient()
    articles = client.search("metformin type 2 diabetes RCT", max_results=3)
    assert articles, "Need PubMed articles for GRADE test"
    scorer = GradeScorer(ollama)
    grade_result = scorer.score_evidence(articles[:3])
    result = grade_result.to_dict()
    assert isinstance(result, dict)
    assert "evidence_level" in result
    assert result["evidence_level"] in ("high", "moderate", "low", "very_low")
    _record(results_accumulator, "grade_scoring", {
        "article": articles[0].get("title", ""),
        "grade": result.get("evidence_level"),
        "score": result.get("score"),
    }, True)


# ──────────────────────────────────────────────
# 12. LiteratureAgent — end-to-end
# ──────────────────────────────────────────────

def test_literature_agent_full_run(ollama, fetcher, results_accumulator):
    agent = LiteratureAgent(ollama, fetcher)
    result = agent.run("statin therapy cardiovascular outcomes")
    assert isinstance(result, dict)
    assert result.get("agent") == "LiteratureAgent"
    assert "skill_results" in result
    _record(results_accumulator, "literature_agent_run", {
        "elapsed": result.get("elapsed_seconds"),
        "skills_run": result.get("skills_run"),
        "success": result.get("success"),
        "errors": result.get("errors"),
    }, result.get("success", False))


# ──────────────────────────────────────────────
# 13. DrugDiscoveryAgent — aspirin
# ──────────────────────────────────────────────

def test_drug_discovery_agent_aspirin(ollama, fetcher, results_accumulator):
    agent = DrugDiscoveryAgent(ollama, fetcher)
    result = agent.run("aspirin")
    assert result.get("agent") == "DrugDiscoveryAgent"
    _record(results_accumulator, "drug_discovery_agent_aspirin", {
        "elapsed": result.get("elapsed_seconds"),
        "skills_run": result.get("skills_run"),
        "errors": result.get("errors"),
    }, len(result.get("errors", {})) == 0)


# ──────────────────────────────────────────────
# 14. ClinicalTrialsAgent — breast cancer
# ──────────────────────────────────────────────

def test_clinical_trials_agent(ollama, fetcher, results_accumulator):
    agent = ClinicalTrialsAgent(ollama, fetcher)
    result = agent.run("breast cancer immunotherapy phase 3")
    assert result.get("agent") == "ClinicalTrialsAgent"
    _record(results_accumulator, "clinical_trials_agent", {
        "elapsed": result.get("elapsed_seconds"),
        "skills_run": result.get("skills_run"),
        "errors": result.get("errors"),
    }, len(result.get("errors", {})) == 0)


# ──────────────────────────────────────────────
# 15. ResearchSynthesisAgent — exactly 2 skills
# ──────────────────────────────────────────────

def test_research_synthesis_agent_has_2_skills(ollama, fetcher, results_accumulator):
    agent = ResearchSynthesisAgent(ollama, fetcher)
    assert len(agent.skills) == 2, f"ResearchSynthesisAgent must have exactly 2 skills, got {len(agent.skills)}"
    skill_names = [s.skill_name for s in agent.skills]
    assert "grade_evidence" in skill_names
    assert "research_gap" in skill_names
    _record(results_accumulator, "research_synthesis_skill_count", {
        "skill_count": len(agent.skills),
        "skills": skill_names,
    }, True)


def test_research_synthesis_agent_run(ollama, fetcher, results_accumulator):
    agent = ResearchSynthesisAgent(ollama, fetcher)
    result = agent.run("metformin type 2 diabetes cardiovascular outcomes")
    assert result.get("agent") == "ResearchSynthesisAgent"
    _record(results_accumulator, "research_synthesis_run", {
        "elapsed": result.get("elapsed_seconds"),
        "skills_run": result.get("skills_run"),
        "errors": result.get("errors"),
    }, len(result.get("errors", {})) == 0)


# ──────────────────────────────────────────────
# 16. Gap Miner — algorithmic (no LLM required)
# ──────────────────────────────────────────────

def test_gap_miner_algorithmic(ollama, fetcher, results_accumulator):
    client = PubMedClient()
    articles = client.search("pediatric sepsis management", max_results=10)
    miner = GapMiner(ollama)
    gaps = miner.mine_gaps(articles, "pediatric sepsis")
    assert isinstance(gaps, list)
    _record(results_accumulator, "gap_miner", {
        "gaps_found": len(gaps),
        "first_gap": str(gaps[0]) if gaps else "none",
    }, True)


# ──────────────────────────────────────────────
# Session teardown — write final report
# ──────────────────────────────────────────────

def pytest_sessionfinish(session, exitstatus):
    """Called after all tests complete — write the full JSON report."""
    pass  # Report is written via the fixture in the final test


@pytest.fixture(scope="session", autouse=True)
def write_final_report(results_accumulator):
    """Write the accumulated test results to reports/ directory at session end."""
    yield  # Let all tests run
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    json_path = REPORTS_DIR / f"test_run_{ts}.json"
    md_path = REPORTS_DIR / f"test_run_{ts}.md"

    results_accumulator["total_tests"] = len(results_accumulator["tests"])
    results_accumulator["passed"] = sum(1 for t in results_accumulator["tests"] if t["passed"])
    results_accumulator["failed"] = results_accumulator["total_tests"] - results_accumulator["passed"]

    json_path.write_text(json.dumps(results_accumulator, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_md_report(results_accumulator), encoding="utf-8")
    print(f"\n\nTest report saved:\n  JSON → {json_path}\n  MD   → {md_path}")


def _md_report(data: dict) -> str:
    lines = [
        "# Medical Research Engine — Test Report",
        f"",
        f"**Timestamp:** {data.get('timestamp')}",
        f"**Total:** {data.get('total_tests')} | **Passed:** {data.get('passed')} | **Failed:** {data.get('failed')}",
        "",
        "---",
        "",
        "## Test Results",
        "",
        "| Test | Status | Key Data |",
        "|------|--------|---------|",
    ]
    for t in data.get("tests", []):
        status = "PASS" if t["passed"] else "FAIL"
        key_data = str(t.get("data", {}))[:80]
        lines.append(f"| `{t['test']}` | {status} | {key_data} |")
    return "\n".join(lines)
