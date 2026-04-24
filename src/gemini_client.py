"""Wrappers autour de l'API Gemini avec retry automatique et cache disque.

Usage:
    from src.gemini_client import GeminiClient
    
    gc = GeminiClient()
    embeddings = gc.embed_batch(["text1", "text2"], task_type="RETRIEVAL_DOCUMENT")
    answer = gc.generate("What is photosynthesis?")
"""
import os
import time
import hashlib
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from diskcache import Cache
from tqdm import tqdm

from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception
)

from src.config import (
    CACHE_DIR, EMBEDDING_MODEL, GENERATION_MODEL,
    EMBEDDING_DIM, API_SLEEP
)


import httpx

def _is_retryable(exc: Exception) -> bool:
    """Retry sur 5xx, 429 (rate limit par minute), et erreurs réseau transitoires.
    
    Exception : pas de retry sur quota journalier (PerDay) qui ne se libère pas vite.
    """
    # Erreurs réseau httpx (déconnexion, timeout, etc.)
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.ConnectError, 
                        httpx.ReadTimeout, httpx.ConnectTimeout)):
        return True
    
    # Erreurs API Gemini 5xx
    if isinstance(exc, ServerError):
        return True
    
    # Erreurs API Gemini 4xx (on ne retry que 429)
    if isinstance(exc, ClientError):
        if getattr(exc, 'code', None) != 429:
            return False
        # 429 : distinguer quota journalier (pas retryable) vs minute (retryable)
        msg = str(exc).lower()
        if 'perday' in msg or 'per day' in msg:
            return False
        return True
    
    return False


class GeminiClient:
    """Client Gemini avec retry exponentiel et cache disque pour les embeddings.
    
    Le cache stocke les embeddings sur disque pour éviter de refaire des appels
    API quand on relance un notebook ou un script.
    """
    
    def __init__(self, api_key: Optional[str] = None, cache_dir: Optional[str] = None):
        load_dotenv()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY manquante (variable env ou argument)")
        
        self.client = genai.Client(api_key=self.api_key)
        
        cache_path = cache_dir or str(CACHE_DIR / "embeddings")
        self.embed_cache = Cache(cache_path)
        self.llm_cache = Cache(str(CACHE_DIR / "llm_responses"))
    
    # ---------- Embedding ----------
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        retry=retry_if_exception(_is_retryable),
        reraise=True
    )
    def _embed_single(self, text: str, task_type: str, output_dim: int):
        """Appel API brut avec retry, pas de cache."""
        return self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=output_dim
            )
        )
    
    def _cache_key(self, text: str, task_type: str, output_dim: int) -> str:
        """Clé de cache déterministe basée sur hash SHA-256."""
        payload = f"{EMBEDDING_MODEL}|{task_type}|{output_dim}|{text}"
        h = hashlib.sha256(payload.encode('utf-8')).hexdigest()
        return f"emb:{h}"
    
    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dim: int = EMBEDDING_DIM,
        show_progress: bool = True
    ) -> list[np.ndarray]:
        """Embedde une liste de textes en exploitant le cache disque.
        
        Args:
            texts: liste de textes à embedder
            task_type: "RETRIEVAL_DOCUMENT" pour les corpus, "RETRIEVAL_QUERY" pour les questions
            output_dim: dimension du vecteur (768 par défaut, peut aller jusqu'à 3072)
            show_progress: affiche la barre tqdm si True
        
        Returns:
            Liste d'embeddings numpy (float32), dans le même ordre que `texts`.
        """
        results: list[Optional[np.ndarray]] = [None] * len(texts)
        to_compute: list[tuple[int, str]] = []
        
        # Check cache
        for i, text in enumerate(texts):
            key = self._cache_key(text, task_type, output_dim)
            cached = self.embed_cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                to_compute.append((i, text))
        
        # Compute missing
        if to_compute:
            iterator = to_compute
            if show_progress:
                iterator = tqdm(to_compute, desc=f"Embedding {task_type}")
            
            for idx, text in iterator:
                resp = self._embed_single(text, task_type, output_dim)
                vec = np.array(resp.embeddings[0].values, dtype=np.float32)
                
                key = self._cache_key(text, task_type, output_dim)
                self.embed_cache.set(key, vec)
                
                results[idx] = vec
                time.sleep(API_SLEEP)
        
        return results  # type: ignore  # tous les None ont été remplis
    
    def embed_single(
        self,
        text: str,
        task_type: str = "RETRIEVAL_QUERY",
        output_dim: int = EMBEDDING_DIM
    ) -> np.ndarray:
        """Raccourci pour embedder un seul texte."""
        return self.embed_batch([text], task_type, output_dim, show_progress=False)[0]
    
    # ---------- Génération ----------
    
    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        retry=retry_if_exception(_is_retryable),
        reraise=True
    )
    def _generate_with_retry(self, prompt: str, model: str = GENERATION_MODEL) -> str:
        """Génère du texte avec retry automatique.
        
        Args:
            prompt: le prompt complet à envoyer au LLM
            model: nom du modèle Gemini
        
        Returns:
            Le texte de la réponse.
        """
        response = self.client.models.generate_content(
            model=model,
            contents=prompt
        )
        return response.text
    
    def generate(self, prompt: str, model: str = GENERATION_MODEL) -> str:
        key = f"gen:{hashlib.sha256(f'{model}|{prompt}'.encode()).hexdigest()}"
        cached = self.llm_cache.get(key)
        if cached is not None:
            return cached
        
        # L'ancien code avec retry
        answer = self._generate_with_retry(prompt, model)
        self.llm_cache.set(key, answer)
        return answer
    
    # ---------- Maintenance ----------
    
    def cache_stats(self) -> dict:
        """Infos sur le cache d'embeddings."""
        return {
            "n_entries": len(self.embed_cache),
            "volume_mb": self.embed_cache.volume() / (1024 ** 2)
        }
    
    def clear_cache(self) -> None:
        """Vide le cache d'embeddings (irréversible)."""
        self.embed_cache.clear()
