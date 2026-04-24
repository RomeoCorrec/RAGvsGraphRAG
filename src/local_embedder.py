"""Embedder local basé sur sentence-transformers (BGE).

Fournit une interface compatible avec GeminiClient.embed_batch() pour permettre
de switcher facilement entre embeddings cloud (Gemini) et locaux (BGE).
"""
import hashlib
import time
from typing import Optional

import numpy as np
from diskcache import Cache
from tqdm import tqdm

from src.config import CACHE_DIR


# Prefixe utilisé par BGE pour les queries (convention officielle du modèle)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalEmbedder:
    """Embedder local via sentence-transformers (BGE par défaut).
    
    Interface compatible avec GeminiClient pour pouvoir être utilisé
    de manière interchangeable dans le pipeline RAG.
    
    Usage :
        embedder = LocalEmbedder()
        docs_emb = embedder.embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")
        query_emb = embedder.embed_single(question, task_type="RETRIEVAL_QUERY")
    """
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Optional[str] = None,
        device: Optional[str] = None
    ):
        """Initialise l'embedder local.
        
        Args:
            model_name: nom du modèle HuggingFace (défaut: bge-small-en-v1.5)
            cache_dir: dossier pour le cache disque (défaut: cache/embeddings_local)
            device: 'cpu', 'cuda', ou None pour auto-détection
        """
        # Import paresseux : sentence-transformers est lourd à charger
        from sentence_transformers import SentenceTransformer
        
        self.model_name = model_name
        print(f"Chargement du modèle {model_name}... (~130 MB, first run can take 1-2 min)")
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_embedding_dimension()
        print(f"  Modèle chargé sur {self.model.device}, dim={self.embedding_dim}")
        
        cache_path = cache_dir or str(CACHE_DIR / "embeddings_local")
        self.cache = Cache(cache_path)
    
    def _cache_key(self, text: str, task_type: str) -> str:
        """Clé de cache incluant le modèle et le task_type."""
        payload = f"{self.model_name}|{task_type}|{text}"
        h = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        return f"local_emb:{h}"
    
    def _prepare_text(self, text: str, task_type: str) -> str:
        """Applique le prefix BGE si c'est une query."""
        if task_type == "RETRIEVAL_QUERY":
            return BGE_QUERY_PREFIX + text
        return text  # RETRIEVAL_DOCUMENT : pas de prefix
    
    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dim: Optional[int] = None,  # ignoré pour BGE (dim fixe)
        show_progress: bool = True,
        batch_size: int = 32
    ) -> list[np.ndarray]:
        """Embedde une liste de textes avec cache.
        
        Args:
            texts: textes à embedder
            task_type: "RETRIEVAL_DOCUMENT" ou "RETRIEVAL_QUERY"
            output_dim: ignoré (BGE a une dimension fixe)
            show_progress: affiche la barre tqdm
            batch_size: taille de batch pour l'inférence
        
        Returns:
            Liste d'embeddings numpy float32.
        """
        if output_dim is not None and output_dim != self.embedding_dim:
            raise ValueError(
                f"LocalEmbedder a une dimension fixe {self.embedding_dim}, "
                f"output_dim={output_dim} n'est pas supporté."
            )
        
        results: list[Optional[np.ndarray]] = [None] * len(texts)
        to_compute_idx: list[int] = []
        to_compute_text: list[str] = []
        
        # 1. Check cache
        for i, text in enumerate(texts):
            key = self._cache_key(text, task_type)
            cached = self.cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                to_compute_idx.append(i)
                to_compute_text.append(text)
        
        # 2. Compute missing (en batch pour efficacité)
        if to_compute_text:
            prepared = [self._prepare_text(t, task_type) for t in to_compute_text]
            
            # sentence-transformers gère le batching en interne
            embeddings = self.model.encode(
                prepared,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True  # important : BGE est optimisé pour embeddings normalisés
            )
            
            # Store in cache + results
            for j, text in enumerate(to_compute_text):
                vec = embeddings[j].astype(np.float32)
                key = self._cache_key(text, task_type)
                self.cache.set(key, vec)
                results[to_compute_idx[j]] = vec
        
        return results  # type: ignore
    
    def embed_single(
        self,
        text: str,
        task_type: str = "RETRIEVAL_QUERY",
        output_dim: Optional[int] = None
    ) -> np.ndarray:
        """Raccourci pour embedder un seul texte."""
        return self.embed_batch([text], task_type, output_dim, show_progress=False)[0]
    
    def cache_stats(self) -> dict:
        """Infos sur le cache."""
        return {
            "n_entries": len(self.cache),
            "volume_mb": self.cache.volume() / (1024 ** 2)
        }
    
    def clear_cache(self) -> None:
        self.cache.clear()
