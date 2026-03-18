"""
Core package for the Medical Research Engine.
"""
from .ollama_client import OllamaClient
from .knowledge_graph import MedicalKnowledgeGraph

__all__ = ["OllamaClient", "MedicalKnowledgeGraph"]
