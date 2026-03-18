"""Research Memory — session state, result caching, and research history."""
from __future__ import annotations
import json
import hashlib
import time
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from loguru import logger


@dataclass
class ResearchEntry:
    """A single completed research query stored in memory."""
    entry_id: str
    timestamp: str
    query: str
    agent: str
    skill: str
    result_summary: str
    full_result: dict = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    quality_score: float = 0.0


class ResearchMemory:
    """
    Persistent research memory with:
    - In-memory LRU-style cache for hot results
    - JSON disk persistence in reports/ directory
    - Deduplication via query hash
    - Session timeline tracking
    """

    def __init__(self, storage_path: str | Path | None = None, cache_size: int = 100):
        self._cache: dict[str, ResearchEntry] = {}
        self._session_log: list[dict] = []
        self._cache_size = cache_size
        self._storage_path = Path(storage_path) if storage_path else None
        self._session_start = datetime.utcnow().isoformat()
        logger.info("ResearchMemory initialized (session: {self._session_start})")

    # ──────────────────── Store ────────────────────

    def store(
        self,
        query: str,
        agent: str,
        skill: str,
        result: dict,
        tags: list[str] | None = None,
    ) -> ResearchEntry:
        entry_id = _make_id(query, agent, skill)
        summary = _extract_summary(result)
        quality = _compute_quality(result)

        entry = ResearchEntry(
            entry_id=entry_id,
            timestamp=datetime.utcnow().isoformat(),
            query=query,
            agent=agent,
            skill=skill,
            result_summary=summary,
            full_result=result,
            tags=tags or [],
            quality_score=quality,
        )

        # Evict if cache full
        if len(self._cache) >= self._cache_size:
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]

        self._cache[entry_id] = entry
        self._session_log.append({"timestamp": entry.timestamp, "query": query, "agent": agent, "skill": skill})
        logger.debug(f"Memory stored: {entry_id[:12]}... quality={quality:.2f}")
        return entry

    # ──────────────────── Retrieve ────────────────────

    def get(self, query: str, agent: str, skill: str) -> ResearchEntry | None:
        entry_id = _make_id(query, agent, skill)
        return self._cache.get(entry_id)

    def search(self, keyword: str) -> list[ResearchEntry]:
        """Return entries whose query or tags contain keyword."""
        kw = keyword.lower()
        return [
            e for e in self._cache.values()
            if kw in e.query.lower() or any(kw in t.lower() for t in e.tags)
        ]

    def recent(self, n: int = 10) -> list[ResearchEntry]:
        all_entries = list(self._cache.values())
        all_entries.sort(key=lambda e: e.timestamp, reverse=True)
        return all_entries[:n]

    def session_log(self) -> list[dict]:
        return list(self._session_log)

    # ──────────────────── Persistence ────────────────────

    def save_session(self, output_dir: str | Path | None = None) -> Path | None:
        """Save full session to JSON."""
        target = Path(output_dir) if output_dir else self._storage_path
        if not target:
            logger.warning("No storage path configured for session save")
            return None
        target.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_file = target / f"memory_session_{ts}.json"
        payload = {
            "session_start": self._session_start,
            "session_end": datetime.utcnow().isoformat(),
            "entry_count": len(self._cache),
            "session_log": self._session_log,
            "entries": [asdict(e) for e in self._cache.values()],
        }
        out_file.write_text(json.dumps(payload, indent=2, default=str))
        logger.info(f"Memory session saved: {out_file}")
        return out_file

    def load_session(self, file_path: str | Path) -> int:
        """Load a previous session from JSON. Returns entries loaded."""
        fp = Path(file_path)
        if not fp.exists():
            logger.error(f"Session file not found: {fp}")
            return 0
        data = json.loads(fp.read_text())
        loaded = 0
        for raw in data.get("entries", []):
            try:
                entry = ResearchEntry(**raw)
                self._cache[entry.entry_id] = entry
                loaded += 1
            except Exception as exc:
                logger.warning(f"Failed to load entry: {exc}")
        logger.info(f"Loaded {loaded} entries from {fp}")
        return loaded

    # ──────────────────── Stats ────────────────────

    def stats(self) -> dict:
        entries = list(self._cache.values())
        if not entries:
            return {"total_entries": 0}
        agents = {}
        for e in entries:
            agents[e.agent] = agents.get(e.agent, 0) + 1
        avg_quality = sum(e.quality_score for e in entries) / len(entries)
        return {
            "total_entries": len(entries),
            "session_start": self._session_start,
            "agents_used": agents,
            "average_quality": round(avg_quality, 3),
            "recent_queries": [e.query for e in self.recent(5)],
        }


# ──────────────────── Helpers ────────────────────

def _make_id(query: str, agent: str, skill: str) -> str:
    raw = f"{agent}::{skill}::{query.lower().strip()}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _extract_summary(result: dict) -> str:
    """Extract a concise summary string from a skill result dict."""
    for key in ("summary", "synthesis", "conclusion", "clinical_bottom_line", "overall_pattern"):
        val = result.get(key)
        if isinstance(val, str) and val:
            return val[:200]
    # Fallback: first string value found
    for v in result.values():
        if isinstance(v, str) and len(v) > 20:
            return v[:200]
    return str(result)[:200]


def _compute_quality(result: dict) -> float:
    """Heuristic quality score 0-1 based on result richness."""
    if not result or result.get("error"):
        return 0.0
    score = 0.0
    # Has LLM-generated content
    for key in ("synthesis", "causality_assessment", "grade_table", "strategic_analysis", "differential_diagnosis"):
        if result.get(key):
            score += 0.2
    # Has literature references
    lit_count = result.get("literature_count") or result.get("supporting_literature_count") or result.get("articles_assessed") or 0
    if lit_count > 10:
        score += 0.2
    elif lit_count > 3:
        score += 0.1
    # Not an error
    if not result.get("error"):
        score += 0.1
    return min(round(score, 2), 1.0)
