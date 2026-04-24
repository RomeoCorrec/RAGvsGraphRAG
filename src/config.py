"""Configuration centralisée du projet.

Toutes les constantes sont ici pour qu'on puisse les modifier en un seul endroit.
"""
from pathlib import Path

# Chemins
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / "cache"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# Modèles Gemini
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-2.5-flash-lite"
EMBEDDING_DIM = 768

# Dataset
PUBMEDQA_DATASET = "qiaojin/PubMedQA"
PUBMEDQA_SUBSET = "pqa_labeled"

# Retrieval
DEFAULT_TOP_K = 3
QDRANT_COLLECTION = "pubmedqa_abstracts"

# Reproductibilité
RANDOM_SEED = 42

# Rate limiting (secondes entre appels API)
API_SLEEP = 0.1
