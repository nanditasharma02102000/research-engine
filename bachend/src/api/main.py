"""FastAPI application — exposes the research engine as a REST API."""
from __future__ import annotations
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Any
import uvicorn

from .orchestrator import ResearchEngineOrchestrator

REPORTS_DIR = Path(__file__).parents[4] / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Medical Research Engine",
    description="AI-driven medical research with 6 agents and 18 specialized skills",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")

_engine: ResearchEngineOrchestrator | None = None


def get_engine() -> ResearchEngineOrchestrator:
    global _engine
    if _engine is None:
        _engine = ResearchEngineOrchestrator()
    return _engine


# ────────────────── Request models ──────────────────

class QueryRequest(BaseModel):
    query: str
    kwargs: dict[str, Any] = {}


class AgentRequest(BaseModel):
    agent_name: str
    query: str
    kwargs: dict[str, Any] = {}


class SkillRequest(BaseModel):
    agent_name: str
    skill_name: str
    kwargs: dict[str, Any] = {}


# ────────────────── Routes ──────────────────

@app.get("/health")
def health():
    """System health check — all agents, Ollama, and data sources."""
    engine = get_engine()
    return engine.health_check()


@app.get("/")
def index():
    """API index."""
    return {
        "name": "Medical Research Engine API",
        "version": "1.0.0",
        "reports_url": "/reports",
        "endpoints": ["/health", "/agents", "/research", "/agent", "/skill", "/reports-index"],
    }


@app.post("/research")
def run_all_agents(request: QueryRequest):
    """Run all 6 agents for a medical research query."""
    engine = get_engine()
    result = engine.run_all(request.query, **request.kwargs)
    json_path, md_path = engine.save_report(result, prefix="fullrun")
    result["report_files"] = {
        "json": f"/reports/{json_path.name}",
        "markdown": f"/reports/{md_path.name}",
        "json_path": str(json_path),
        "markdown_path": str(md_path),
    }
    return result


@app.post("/agent")
def run_agent(request: AgentRequest):
    """Run a specific agent."""
    engine = get_engine()
    result = engine.run_agent(request.agent_name, request.query, **request.kwargs)
    if result.get("error"):
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/skill")
def run_skill(request: SkillRequest):
    """Run a specific skill on a specific agent."""
    engine = get_engine()
    return engine.run_skill(request.agent_name, request.skill_name, **request.kwargs)


@app.get("/agents")
def list_agents():
    """List all available agents and their skills."""
    engine = get_engine()
    return {
        name: {
            "description": agent.agent_description,
            "skills": [s.skill_name for s in agent.skills],
        }
        for name, agent in engine._agents.items()
    }


@app.get("/reports-index")
def reports_index(limit: int = 20):
    """List latest saved reports with direct URLs."""
    files = sorted(REPORTS_DIR.glob("*"), key=lambda path: path.stat().st_mtime, reverse=True)
    entries = []
    for path in files[:limit]:
        entries.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "url": f"/reports/{path.name}",
            }
        )
    return {"reports_dir": str(REPORTS_DIR), "files": entries}


if __name__ == "__main__":
    uvicorn.run("bachend.src.api.main:app", host="0.0.0.0", port=8000, reload=False)
