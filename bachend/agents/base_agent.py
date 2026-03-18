"""Base agent — shared orchestration logic for all research agents."""
from __future__ import annotations
import time
from abc import ABC, abstractmethod
from typing import Any
from loguru import logger


class BaseAgent(ABC):
    """
    Abstract agent base.
    Every agent:
    - Holds a list of Skill instances
    - Maintains reference to OllamaClient and MedicalDataFetcher
    - Exposes run(query, **kwargs) -> dict
    - Reports timing, skill results, and agent metadata
    """

    agent_name: str = "BaseAgent"
    agent_description: str = "Abstract medical research agent"

    def __init__(self, ollama_client, data_fetcher):
        self.ollama = ollama_client
        self.fetcher = data_fetcher
        self.skills: list = self._register_skills()
        logger.info(f"[{self.agent_name}] initialized with {len(self.skills)} skill(s): "
                    f"{[s.skill_name for s in self.skills]}")

    @abstractmethod
    def _register_skills(self) -> list:
        """Instantiate and return ordered list of skill objects."""
        ...

    def run(self, query: str, **kwargs) -> dict:
        """Run all skills for query, aggregate, return structured result."""
        t0 = time.perf_counter()
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}

        for skill in self.skills:
            skill_t0 = time.perf_counter()
            try:
                logger.info(f"[{self.agent_name}] running skill: {skill.skill_name}")
                result = skill.execute(query=query, **kwargs)
                results[skill.skill_name] = result
            except Exception as exc:
                logger.error(f"[{self.agent_name}] skill {skill.skill_name} failed: {exc}")
                errors[skill.skill_name] = str(exc)
            elapsed = round(time.perf_counter() - skill_t0, 2)
            logger.debug(f"[{self.agent_name}] {skill.skill_name} completed in {elapsed}s")

        total_time = round(time.perf_counter() - t0, 2)
        return {
            "agent": self.agent_name,
            "query": query,
            "kwargs": kwargs,
            "skill_results": results,
            "errors": errors,
            "skills_run": [s.skill_name for s in self.skills],
            "elapsed_seconds": total_time,
            "success": len(errors) == 0,
        }

    def run_skill(self, skill_name: str, **kwargs) -> dict:
        """Run a single named skill directly."""
        for skill in self.skills:
            if skill.skill_name == skill_name:
                try:
                    return skill.execute(**kwargs)
                except Exception as exc:
                    return {"error": str(exc), "skill": skill_name}
        return {"error": f"Skill '{skill_name}' not found in {self.agent_name}"}

    def health(self) -> dict:
        """Return agent health: Ollama status + data source pings."""
        ollama_ok = False
        try:
            ollama_ok = self.ollama.is_available()
        except Exception:
            pass

        source_health = {}
        if self.fetcher:
            try:
                source_health = self.fetcher.ping_sources()
            except Exception:
                pass

        return {
            "agent": self.agent_name,
            "ollama_available": ollama_ok,
            "skills": [s.skill_name for s in self.skills],
            "data_sources": source_health,
        }
