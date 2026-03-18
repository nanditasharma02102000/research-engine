"""
Base Skill — all 18 skills inherit from this.
Provides: LLM call, result schema, logging, execution timing.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Optional
from loguru import logger


class BaseSkill(ABC):
    """
    Abstract base for all medical research skills.
    Each skill wraps a specific medical reasoning capability.
    """

    skill_name: str = "base_skill"
    skill_description: str = ""
    requires_llm: bool = True

    def __init__(self, ollama_client=None, data_fetcher=None):
        self.ollama = ollama_client
        self.fetcher = data_fetcher

    @abstractmethod
    def execute(self, **kwargs) -> dict:
        """Execute the skill. Returns a structured result dict."""
        ...

    def _llm_available(self) -> bool:
        return self.ollama is not None and self.ollama.is_available()

    def _timed_execute(self, **kwargs) -> dict:
        """Execute with timing."""
        start = time.time()
        result = self.execute(**kwargs)
        elapsed = time.time() - start
        result["execution_time_s"] = round(elapsed, 2)
        result["skill"] = self.skill_name
        return result

    def _base_result(self, **extra) -> dict:
        return {
            "skill": self.skill_name,
            "status": "ok",
            **extra,
        }

    def _error_result(self, message: str) -> dict:
        logger.error(f"Skill {self.skill_name} error: {message}")
        return {
            "skill": self.skill_name,
            "status": "error",
            "message": message,
        }
