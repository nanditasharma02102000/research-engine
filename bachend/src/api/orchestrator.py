"""
Research Engine Orchestrator — coordinates all 6 agents, memory, and reporting.
Can be run as a standalone script or imported by the FastAPI layer.
"""
from __future__ import annotations
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from loguru import logger

from ...core.ollama_client import OllamaClient
from ...core.knowledge_graph import MedicalKnowledgeGraph
from ...data.fetcher import MedicalDataFetcher
from ...agents.literature_agent import LiteratureAgent
from ...agents.drug_discovery_agent import DrugDiscoveryAgent
from ...agents.clinical_trials_agent import ClinicalTrialsAgent
from ...agents.genomics_agent import GenomicsAgent
from ...agents.diagnostics_agent import DiagnosticsAgent
from ...agents.research_synthesis_agent import ResearchSynthesisAgent
from ...memory.research_memory import ResearchMemory


class ResearchEngineOrchestrator:
    """
    Top-level orchestrator.
    Instantiates all 6 agents, routes queries, manages memory, builds knowledge graphs,
    and writes structured reports.
    """

    def __init__(self, reports_dir: str | Path | None = None):
        logger.info("Initializing Research Engine Orchestrator...")
        self.ollama = OllamaClient()
        self.fetcher = MedicalDataFetcher()
        self.memory = ResearchMemory()
        self.kg = MedicalKnowledgeGraph()

        # Reports directory
        default_reports = Path(__file__).parents[4] / "reports"
        self.reports_dir = Path(reports_dir) if reports_dir else default_reports
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Agents
        self.literature = LiteratureAgent(self.ollama, self.fetcher)
        self.drug_discovery = DrugDiscoveryAgent(self.ollama, self.fetcher)
        self.clinical_trials = ClinicalTrialsAgent(self.ollama, self.fetcher)
        self.genomics = GenomicsAgent(self.ollama, self.fetcher)
        self.diagnostics = DiagnosticsAgent(self.ollama, self.fetcher)
        self.research_synthesis = ResearchSynthesisAgent(self.ollama, self.fetcher)

        self._agents = {
            "literature": self.literature,
            "drug_discovery": self.drug_discovery,
            "clinical_trials": self.clinical_trials,
            "genomics": self.genomics,
            "diagnostics": self.diagnostics,
            "research_synthesis": self.research_synthesis,
        }
        logger.info(f"Engine ready — {len(self._agents)} agents, reports → {self.reports_dir}")

    # ──────────────────── Core API ────────────────────

    def run_agent(self, agent_name: str, query: str, **kwargs) -> dict:
        """Run a single agent by name."""
        agent = self._agents.get(agent_name)
        if not agent:
            return {"error": f"Unknown agent: {agent_name}. Available: {list(self._agents)}"}
        result = agent.run(query, **kwargs)
        self.memory.store(query, agent_name, "all_skills", result)
        return result

    def run_all(self, query: str, **kwargs) -> dict:
        """Run ALL 6 agents for a query. Returns unified report."""
        t0 = time.perf_counter()
        results = {}
        for name, agent in self._agents.items():
            logger.info(f"Running agent: {name}")
            try:
                r = agent.run(query, **kwargs)
                results[name] = r
                self.memory.store(query, name, "all_skills", r)
            except Exception as exc:
                logger.error(f"Agent {name} failed: {exc}")
                results[name] = {"error": str(exc)}

        elapsed = round(time.perf_counter() - t0, 2)
        report = {
            "query": query,
            "timestamp": datetime.utcnow().isoformat(),
            "elapsed_seconds": elapsed,
            "agents_ran": list(results.keys()),
            "results": results,
            "memory_stats": self.memory.stats(),
        }
        return report

    def run_skill(self, agent_name: str, skill_name: str, **kwargs) -> dict:
        """Target a specific skill on a specific agent."""
        agent = self._agents.get(agent_name)
        if not agent:
            return {"error": f"Unknown agent: {agent_name}"}
        return agent.run_skill(skill_name, **kwargs)

    def health_check(self) -> dict:
        """Full system health: all agents + Ollama + data sources."""
        ollama_ok = False
        try:
            ollama_ok = self.ollama.is_available()
        except Exception:
            pass
        source_health = {}
        try:
            source_health = self.fetcher.ping_sources()
        except Exception:
            pass
        agent_health = {name: len(agent.skills) for name, agent in self._agents.items()}
        return {
            "status": "healthy" if ollama_ok else "degraded",
            "ollama_available": ollama_ok,
            "data_sources": source_health,
            "agents": agent_health,
            "total_skills": sum(agent_health.values()),
            "memory_entries": self.memory.stats().get("total_entries", 0),
        }

    # ──────────────────── Reports ────────────────────

    def save_report(self, data: dict, prefix: str = "report") -> tuple[Path, Path]:
        """Save JSON + Markdown report to reports/ directory."""
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        json_path = self.reports_dir / f"{prefix}_{ts}.json"
        md_path = self.reports_dir / f"{prefix}_{ts}.md"

        # JSON
        json_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

        # Markdown
        md_path.write_text(_build_markdown_report(data), encoding="utf-8")

        logger.info(f"Report saved: {json_path.name} + {md_path.name}")
        return json_path, md_path


def _build_markdown_report(data: dict) -> str:
    ts = data.get("timestamp", datetime.utcnow().isoformat())
    query = data.get("query", "N/A")
    elapsed = data.get("elapsed_seconds", 0)

    lines = [
        f"# Medical Research Engine Report",
        f"",
        f"**Query:** {query}",
        f"**Timestamp:** {ts}",
        f"**Total elapsed:** {elapsed}s",
        f"",
        f"---",
        f"",
    ]

    results = data.get("results", {})
    for agent_name, agent_result in results.items():
        lines.append(f"## Agent: `{agent_name}`")
        if agent_result.get("error"):
            lines.append(f"> **Error:** {agent_result['error']}")
        else:
            lines.append(f"- Elapsed: {agent_result.get('elapsed_seconds', '?')}s")
            lines.append(f"- Success: {agent_result.get('success', '?')}")
            skill_results = agent_result.get("skill_results", {})
            for skill_name, skill_result in skill_results.items():
                lines.append(f"")
                lines.append(f"### Skill: `{skill_name}`")
                if isinstance(skill_result, dict):
                    for k, v in skill_result.items():
                        if k in ("error",) and v:
                            lines.append(f"> **Error:** {v}")
                        elif isinstance(v, (str, int, float, bool)) and k not in ("query",):
                            lines.append(f"- **{k}:** {v}")
                        elif isinstance(v, list) and v:
                            lines.append(f"- **{k}:** {len(v)} items")
                        elif isinstance(v, dict) and v:
                            lines.append(f"- **{k}:** {json.dumps(v)[:120]}...")
        lines.append("")

    # Memory stats
    mem_stats = data.get("memory_stats")
    if mem_stats:
        lines += [
            "---",
            "## Memory Stats",
            f"```json",
            json.dumps(mem_stats, indent=2),
            "```",
        ]

    return "\n".join(lines)
