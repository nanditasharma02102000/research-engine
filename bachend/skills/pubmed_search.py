"""
Skill 1: PubMed Search — structured medical literature retrieval with MeSH terms.
"""
from __future__ import annotations
from .base_skill import BaseSkill
from loguru import logger


class PubMedSearchSkill(BaseSkill):
    """
    Intelligent PubMed search using LLM-generated MeSH queries.
    Optimizes queries for maximum recall and precision.
    """

    skill_name = "pubmed_search"
    skill_description = "Search PubMed with LLM-optimized MeSH queries"

    SYSTEM_PROMPT = """You are a medical librarian expert in PubMed and MeSH terminology.
Convert natural language queries into optimal PubMed search strings using MeSH terms.
Return ONLY valid JSON."""

    def execute(self, query: str, max_results: int = 20, use_mesh: bool = True) -> dict:
        if not self.fetcher:
            return self._error_result("No data fetcher configured")

        # Optionally optimize search with MeSH terms
        optimized_query = query
        if use_mesh and self._llm_available():
            optimized_query = self._optimize_query(query) or query

        articles = self.fetcher.pubmed.search(optimized_query, max_results=max_results)

        # Also get citation counts for top 5
        for article in articles[:5]:
            pmid = article.get("pmid", "")
            if pmid:
                article["citation_count"] = self.fetcher.pubmed.get_citations_count(pmid)

        return self._base_result(
            query=query,
            optimized_query=optimized_query,
            result_count=len(articles),
            articles=articles,
        )

    def _optimize_query(self, query: str) -> str:
        prompt = f"""Convert this medical query to an optimized PubMed search string with MeSH terms:
Query: "{query}"

Return JSON: {{"pubmed_query": "optimized PubMed search string with MeSH terms"}}"""
        try:
            result = self.ollama.ask_json(prompt, system=self.SYSTEM_PROMPT)
            return result.get("pubmed_query", query)
        except Exception as exc:
            logger.warning(f"PubMed query optimization failed: {exc}")
            return query
