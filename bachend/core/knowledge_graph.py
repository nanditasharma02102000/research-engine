"""
Medical Knowledge Graph - in-memory graph built at runtime from multi-source evidence.

Nodes: diseases, drugs, genes, proteins, symptoms, pathways, clinical trials
Edges: relationships with evidence weight (0-1), source credibility, citation count

Innovation: Evidence-Weighted Multi-Source Synthesis (EWMSRS)
  - Source credibility weights: PubMed(0.9) > Europe PMC(0.85) > Semantic Scholar(0.8) > ArXiv(0.7) > Wikipedia(0.5)
  - Edge weights reflect the strength and quality of evidence
  - Contradiction edges track conflicting claims for later resolution
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import networkx as nx
from loguru import logger


SOURCE_CREDIBILITY = {
    "pubmed": 0.92,
    "europepmc": 0.88,
    "semantic_scholar": 0.82,
    "arxiv": 0.72,
    "clinicaltrials": 0.90,
    "openfda": 0.95,  # regulatory source - highest credibility for drug safety
    "uniprot": 0.93,
    "chembl": 0.90,
    "kegg": 0.88,
    "wikipedia": 0.50,
    "unknown": 0.40,
}


@dataclass
class EvidenceEdge:
    """Represents a relationship between two medical entities."""
    source_node: str
    target_node: str
    relationship: str          # e.g. "treats", "causes", "inhibits", "associated_with"
    evidence_weight: float     # 0-1, computed from source credibility + study quality
    sources: list[str] = field(default_factory=list)
    citations: int = 0
    pmids: list[str] = field(default_factory=list)
    study_types: list[str] = field(default_factory=list)  # RCT, meta-analysis, etc.
    year: Optional[int] = None
    contradicted_by: list[str] = field(default_factory=list)


class MedicalKnowledgeGraph:
    """
    Runtime knowledge graph that grows as agents add evidence.
    Supports contradiction detection, gap mining, and evidence aggregation.
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.entity_metadata: dict[str, dict] = {}
        self.contradiction_log: list[dict] = []
        self.created_at = datetime.utcnow().isoformat()
        self._edge_id_counter = 0

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def add_entity(
        self,
        entity_id: str,
        entity_type: str,  # disease | drug | gene | protein | symptom | pathway | trial
        name: str,
        metadata: dict | None = None,
    ) -> str:
        """Add or update a medical entity node. Returns entity_id."""
        if entity_id not in self.graph:
            self.graph.add_node(entity_id, entity_type=entity_type, name=name)
            self.entity_metadata[entity_id] = metadata or {}
            logger.debug(f"KG: Added node {entity_type}::{entity_id} ({name})")
        else:
            # Merge metadata
            self.entity_metadata[entity_id].update(metadata or {})
        return entity_id

    # ------------------------------------------------------------------
    # Edge management
    # ------------------------------------------------------------------

    def add_evidence(
        self,
        source_node: str,
        target_node: str,
        relationship: str,
        source_name: str,
        citations: int = 0,
        pmids: list[str] | None = None,
        study_type: str = "unknown",
        year: int | None = None,
        raw_weight: float | None = None,
    ) -> str:
        """
        Add an evidence-weighted edge between two entities.
        Weight = source_credibility * study_type_multiplier * log_citation_bonus
        """
        import math

        credibility = SOURCE_CREDIBILITY.get(source_name.lower(), 0.40)
        study_multiplier = {
            "meta-analysis": 1.0,
            "systematic-review": 0.95,
            "rct": 0.90,
            "cohort": 0.75,
            "case-control": 0.65,
            "case-report": 0.45,
            "preprint": 0.55,
            "review": 0.70,
            "unknown": 0.50,
        }.get(study_type.lower(), 0.50)

        # Logarithmic citation bonus caps at 0.15
        citation_bonus = min(0.15, 0.03 * math.log1p(citations)) if citations > 0 else 0.0
        weight = raw_weight if raw_weight is not None else (
            credibility * study_multiplier + citation_bonus
        )
        weight = min(1.0, weight)

        edge_id = f"edge_{self._edge_id_counter}"
        self._edge_id_counter += 1

        self.graph.add_edge(
            source_node,
            target_node,
            key=edge_id,
            relationship=relationship,
            evidence_weight=weight,
            source=source_name,
            citations=citations,
            pmids=pmids or [],
            study_type=study_type,
            year=year,
        )
        logger.debug(
            f"KG: Edge [{edge_id}] {source_node} --{relationship}(w={weight:.3f})--> {target_node}"
        )
        return edge_id

    # ------------------------------------------------------------------
    # Contradiction detection
    # ------------------------------------------------------------------

    def detect_contradictions(self) -> list[dict]:
        """
        Find opposing relationship claims between the same node pairs.
        Returns list of contradiction records.
        """
        contradictions = []
        checked_pairs: set[tuple] = set()

        for u, v, data in self.graph.edges(data=True):
            pair = (u, v)
            if pair in checked_pairs:
                continue
            checked_pairs.add(pair)

            # Get all edges between u and v
            edges_uv = list(self.graph[u][v].values())

            # Check for conflicting relationships
            relationships = [e["relationship"] for e in edges_uv]
            opposing_pairs = [
                ("treats", "causes"),
                ("inhibits", "activates"),
                ("associated_with_positive", "associated_with_negative"),
                ("beneficial", "harmful"),
                ("effective", "ineffective"),
            ]
            for pos, neg in opposing_pairs:
                if pos in relationships and neg in relationships:
                    contradiction = {
                        "node_a": u,
                        "node_b": v,
                        "claim_a": pos,
                        "claim_b": neg,
                        "sources_a": [e["source"] for e in edges_uv if e["relationship"] == pos],
                        "sources_b": [e["source"] for e in edges_uv if e["relationship"] == neg],
                        "detected_at": datetime.utcnow().isoformat(),
                    }
                    contradictions.append(contradiction)
                    logger.warning(
                        f"CONTRADICTION: {u} → {v}: '{pos}' vs '{neg}'"
                    )

        self.contradiction_log.extend(contradictions)
        return contradictions

    # ------------------------------------------------------------------
    # Research gap mining
    # ------------------------------------------------------------------

    def find_research_gaps(self, min_gap_score: float = 0.4) -> list[dict]:
        """
        Identify sparse regions in the knowledge graph.
        Gap score = 1 - (average edge weight of a node's neighborhood)
        High gap score = poorly evidenced connections = research opportunity.
        """
        gaps = []
        for node in self.graph.nodes():
            neighbors = list(self.graph.neighbors(node))
            if not neighbors:
                continue
            edge_weights = []
            for neighbor in neighbors:
                for _, data in self.graph[node][neighbor].items():
                    edge_weights.append(data.get("evidence_weight", 0))
            if not edge_weights:
                continue
            avg_weight = sum(edge_weights) / len(edge_weights)
            gap_score = 1.0 - avg_weight
            if gap_score >= min_gap_score:
                gaps.append(
                    {
                        "entity": node,
                        "entity_type": self.graph.nodes[node].get("entity_type", "unknown"),
                        "name": self.graph.nodes[node].get("name", node),
                        "gap_score": round(gap_score, 4),
                        "num_connections": len(neighbors),
                        "avg_evidence_weight": round(avg_weight, 4),
                        "research_opportunity": (
                            f"Entity '{self.graph.nodes[node].get('name', node)}' has "
                            f"{len(neighbors)} connections but weak average evidence "
                            f"(score={avg_weight:.2f}). Targeted studies needed."
                        ),
                    }
                )

        gaps.sort(key=lambda x: x["gap_score"], reverse=True)
        return gaps

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize entire graph for report generation."""
        nodes = []
        for node_id, data in self.graph.nodes(data=True):
            nodes.append(
                {
                    "id": node_id,
                    **data,
                    "metadata": self.entity_metadata.get(node_id, {}),
                }
            )
        edges = []
        for u, v, key, data in self.graph.edges(keys=True, data=True):
            edges.append({"from": u, "to": v, "id": key, **data})

        return {
            "created_at": self.created_at,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
            "contradictions": self.contradiction_log,
        }

    def summary(self) -> str:
        return (
            f"KnowledgeGraph | nodes={self.graph.number_of_nodes()} "
            f"edges={self.graph.number_of_edges()} "
            f"contradictions={len(self.contradiction_log)}"
        )
