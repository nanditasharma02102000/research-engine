"""Data sources package — individual API clients."""
from .pubmed_client import PubMedClient
from .arxiv_client import ArXivClient
from .europepmc_client import EuropePMCClient
from .clinicaltrials_client import ClinicalTrialsClient
from .openfda_client import OpenFDAClient
from .uniprot_client import UniProtClient
from .chembl_client import ChEMBLClient
from .wikipedia_client import WikipediaClient
from .semantic_scholar_client import SemanticScholarClient

__all__ = [
    "PubMedClient",
    "ArXivClient",
    "EuropePMCClient",
    "ClinicalTrialsClient",
    "OpenFDAClient",
    "UniProtClient",
    "ChEMBLClient",
    "WikipediaClient",
    "SemanticScholarClient",
]
