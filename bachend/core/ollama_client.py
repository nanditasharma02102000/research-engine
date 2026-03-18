"""
Ollama client for local deepseek-v3.1:671b-cloud model.
Host: localhost:11435 (custom port as configured by user).

Uses the Ollama REST API directly:
  POST /api/chat  -> streaming/non-streaming chat completion
  POST /api/generate -> raw generate
"""
import json
import os
from typing import Generator, Optional
import requests
from dotenv import load_dotenv
from loguru import logger

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11435")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-v3.1:671b-cloud")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))


class OllamaClient:
    """
    Thin, reliable wrapper around the Ollama REST API.
    All medical agent skills call this to invoke the local LLM.
    """

    def __init__(
        self,
        host: str = OLLAMA_HOST,
        model: str = OLLAMA_MODEL,
        timeout: int = REQUEST_TIMEOUT,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    # ------------------------------------------------------------------
    # Public chat interface (primary method used by agents)
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 4096,
        stream: bool = False,
    ) -> str:
        """
        Send a list of {role, content} messages and return the assistant reply.
        temperature=0.3 is deliberately low for medical factual tasks.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        url = f"{self.host}/api/chat"
        try:
            response = self._session.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            content = data.get("message", {}).get("content", "")
            logger.debug(f"Ollama response [{len(content)} chars]")
            return content
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.host}. "
                "Ensure 'ollama serve' is running on port 11435."
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"Ollama timed out after {self.timeout}s. "
                "The model may need more time — increase REQUEST_TIMEOUT in .env."
            )
        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(f"Ollama HTTP error: {exc.response.status_code} - {exc.response.text}")

    # ------------------------------------------------------------------
    # Convenience: single-turn prompt
    # ------------------------------------------------------------------

    def ask(self, prompt: str, system: str = "", temperature: float = 0.3) -> str:
        """Single-turn question. Optionally provide a system prompt."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, temperature=temperature)

    # ------------------------------------------------------------------
    # Structured JSON extraction helper
    # ------------------------------------------------------------------

    def ask_json(self, prompt: str, system: str = "", retries: int = 2) -> dict:
        """
        Ask the model to return valid JSON.
        Retries up to `retries` times on parse failure.
        """
        json_system = (
            (system + "\n\n" if system else "")
            + "IMPORTANT: Respond ONLY with valid JSON. No explanation, no markdown fences."
        )
        for attempt in range(retries + 1):
            raw = self.ask(prompt, system=json_system, temperature=0.1)
            # Strip markdown fences if model adds them despite instructions
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.rstrip("`").strip()
            try:
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                logger.warning(f"JSON parse failed (attempt {attempt+1}): {exc}")
                if attempt == retries:
                    logger.error(f"Raw response was: {raw[:500]}")
                    return {"error": f"JSON parse failed: {exc}", "raw": raw[:2000]}
        return {}

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return True if Ollama is reachable and the model is loaded."""
        try:
            resp = self._session.get(f"{self.host}/api/tags", timeout=5)
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return any(self.model in m for m in models)
        except Exception:
            return False
