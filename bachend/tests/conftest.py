"""Pytest configuration — adds research-engine/ to sys.path so 'bachend' is a proper package."""
import sys
from pathlib import Path

# Add research-engine/ so that `bachend` is a proper package and relative imports work
RESEARCH_ENGINE = Path(__file__).parent.parent.parent  # .../research-engine/
sys.path.insert(0, str(RESEARCH_ENGINE))
