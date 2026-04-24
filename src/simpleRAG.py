"""Simple RAG : baseline avec retrieval dense (embeddings + Qdrant).

Architecture : question -> embedding -> Qdrant similarity search -> top K -> LLM.

L'embedder peut être n'importe quel objet qui expose embed_batch() et embed_single(),
permettant de switcher entre Gemini (cloud) et BGE (local) de manière transparente.
"""
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from src.config import QDRANT_COLLECTION, DEFAULT_TOP_K
from src.corpus import Corpus
from src.gemini_client import GeminiClient


PROMPT_TEMPLATE = """You are a biomedical assistant. Answer the question based only on the provided context.
Be concise and factual. If the context is insufficient, say so.

Context:
{context}

Question: {question}

Answer:"""


class Embedder(Protocol):
    """Interface minimale attendue d'un embedder (Gemini ou local).
    
    Tous les embedders du projet implémentent cette interface, ce qui permet
    de les interchanger sans modifier SimpleRAG.
    """
    embedding_dim: int
    
    def embed_batch(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dim: Optional[int] = None,
        show_progress: bool = True,
    ) -> list[np.ndarray]: ...
    
    def embed_single(
        self,
        text: str,
        task_type: str = "RETRIEVAL_QUERY",
        output_dim: Optional[int] = None,
    ) -> np.ndarray: ...
    
    def cache_stats(self) -> dict: ...


@dataclass
class RAGResult:
    """Résultat d'une requête RAG avec traces pour évaluation."""
    question: str
    answer: str
    retrieved_pubids: list[int]
    retrieved_indices: list[int]
    retrieved_texts: list[str]
    scores: list[float]


class SimpleRAG:
    """Pipeline RAG simple : retrieval dense par embeddings + génération LLM.
    
    Usage :
        from src.gemini_client import GeminiClient
        from src.local_embedder import LocalEmbedder
        
        gemini = GeminiClient()  # pour la génération
        
        # Option A : embeddings Gemini
        rag = SimpleRAG(embedder=gemini, generator=gemini, corpus=corpus)
        
        # Option B : embeddings locaux
        local = LocalEmbedder()
        rag = SimpleRAG(embedder=local, generator=gemini, corpus=corpus)
        
        rag.index()
        result = rag.query("Does vitamin D reduce cancer risk?")
    """
    
    def __init__(
        self,
        embedder: Embedder,
        generator: GeminiClient,
        corpus: Corpus,
        collection_name: str = QDRANT_COLLECTION,
        qdrant_location: str = ":memory:"
    ):
        self.embedder = embedder
        self.generator = generator
        self.corpus = corpus
        self.collection_name = collection_name
        self.embedding_dim = getattr(embedder, "embedding_dim", 768)
        self.qdrant = QdrantClient(qdrant_location)
        self._indexed = False
    
    def index(self) -> None:
        """Embedde le corpus et indexe dans Qdrant. À appeler une seule fois."""
        # 1. Embedding du corpus (cache automatique via l'embedder)
        embeddings = self.embedder.embed_batch(
            self.corpus.texts,
            task_type="RETRIEVAL_DOCUMENT"
        )
        
        # 2. Création de la collection Qdrant
        self.qdrant.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE)
        )
        
        # 3. Upload des points
        points = [
            PointStruct(
                id=doc.global_idx,
                vector=embeddings[doc.global_idx].tolist(),
                payload={
                    "pubid": doc.pubid,
                    "local_idx": doc.local_idx,
                    "label": doc.label,
                    "text": doc.text
                }
            )
            for doc in self.corpus.documents
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points)
        self._indexed = True
    
    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list:
        """Recherche les top_k passages les plus proches sans appeler le LLM."""
        if not self._indexed:
            raise RuntimeError("Appelle .index() avant .retrieve()")
        
        q_emb = self.embedder.embed_single(
            question,
            task_type="RETRIEVAL_QUERY"
        )
        
        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=q_emb.tolist(),
            limit=top_k
        )
        return result.points
    
    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> RAGResult:
        """Pipeline RAG complet : retrieve + generate."""
        hits = self.retrieve(question, top_k=top_k)
        
        retrieved_texts = [h.payload["text"] for h in hits]
        context_block = "\n\n---\n\n".join(
            f"[{i+1}] {txt}" for i, txt in enumerate(retrieved_texts)
        )
        
        prompt = PROMPT_TEMPLATE.format(context=context_block, question=question)
        answer = self.generator.generate(prompt)
        
        return RAGResult(
            question=question,
            answer=answer,
            retrieved_pubids=[h.payload["pubid"] for h in hits],
            retrieved_indices=[h.id for h in hits],
            retrieved_texts=retrieved_texts,
            scores=[h.score for h in hits]
        )