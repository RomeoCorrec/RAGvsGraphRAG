"""Graph RAG léger basé sur co-occurrence d'entités biomédicales.

Architecture :
    1. Extraction d'entités via SciSpaCy (BC5CDR + core_sci_md combinés)
    2. Construction d'un graphe NetworkX :
       - Nœuds = entités normalisées
       - Arêtes = co-occurrence dans un même abstract
       - Chaque nœud pointe vers la liste des abstracts qui le mentionnent
    3. Retrieval :
       - Extraire entités de la question
       - Collecter abstracts qui contiennent ces entités ou leurs voisins (1-hop)
       - Reranker par similarité sémantique (embedder)
       - Fallback Simple RAG si aucune entité reconnue

Interface identique à SimpleRAG (index/retrieve/query) pour pouvoir être
utilisé avec le même pipeline d'évaluation.
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import networkx as nx
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, HasIdCondition
from tqdm import tqdm

from src.config import EMBEDDING_DIM, DEFAULT_TOP_K
from src.corpus import Corpus
from src.gemini_client import GeminiClient
from src.simpleRAG import RAGResult, PROMPT_TEMPLATE, Embedder


# Paramètres du graphe
MAX_ENTITY_FREQUENCY = 0.30   # Ignorer entités présentes dans >30% du corpus (trop génériques)
MIN_ENTITY_LENGTH = 3         # Ignorer entités très courtes (DNA, ACE, ...) ambiguës
GRAPH_COLLECTION = "graph_rag_fallback"


@dataclass
class EntityInfo:
    """Métadonnées d'une entité dans le graphe."""
    text: str
    labels: set[str]                  # {'DISEASE', 'CHEMICAL', ...}
    doc_indices: set[int]             # indices globaux des abstracts qui la mentionnent
    
    @property
    def frequency(self) -> int:
        return len(self.doc_indices)


class EntityExtractor:
    """Wrapper qui combine plusieurs modèles SciSpaCy pour maximiser la couverture.
    
    Les modèles sont cumulatifs : chaque entité extraite par au moins un modèle
    est conservée. Le label conservé est celui du premier modèle qui la détecte
    (ordre : BC5CDR > BioNLP13CG > general).
    """
    
    def __init__(
        self,
        use_bc5cdr: bool = True,
        use_bionlp13cg: bool = False,
        use_general_model: bool = True,
    ):
        """
        Args:
            use_bc5cdr: modèle NER DISEASE/CHEMICAL (en_ner_bc5cdr_md)
            use_bionlp13cg: modèle NER 16 types biomédicaux étendus
                            (en_ner_bionlp13cg_md, inclut ORGAN, CELL, GENE, etc.)
            use_general_model: modèle général en_core_sci_md (large mais bruité)
        """
        import spacy
        
        self.models = []
        
        if use_bc5cdr:
            try:
                self.models.append(("bc5cdr", spacy.load("en_ner_bc5cdr_md")))
            except OSError:
                print("  (en_ner_bc5cdr_md non installé)")
        
        if use_bionlp13cg:
            try:
                self.models.append(("bionlp13cg", spacy.load("en_ner_bionlp13cg_md")))
            except OSError:
                print("  (en_ner_bionlp13cg_md non installé)")
        
        if use_general_model:
            try:
                self.models.append(("general", spacy.load("en_core_sci_md")))
            except OSError:
                print("  (en_core_sci_md non installé)")
        
        if not self.models:
            raise RuntimeError(
                "Aucun modèle SciSpaCy chargé. Installe au moins en_ner_bc5cdr_md."
            )
        
        print(f"  Modèles NER chargés : {[n for n, _ in self.models]}")
    
    def extract(self, text: str) -> list[tuple[str, str]]:
        """Extrait entités d'un texte en combinant tous les modèles chargés.
        
        Returns:
            Liste de (entity_text_normalisé, label). Doublons filtrés.
        """
        entities: dict[str, str] = {}  # text_norm -> label (premier modèle qui la trouve)
        
        for model_name, nlp in self.models:
            doc = nlp(text)
            for ent in doc.ents:
                norm = self._normalize(ent.text)
                if norm and norm not in entities:
                    entities[norm] = ent.label_
        
        return list(entities.items())
    
    @staticmethod
    def _normalize(text: str) -> Optional[str]:
        """Normalise une entité (lowercase, strip, filtrage)."""
        norm = text.lower().strip()
        if len(norm) < MIN_ENTITY_LENGTH or norm.isdigit():
            return None
        if not any(c.isalpha() for c in norm):
            return None
        return norm


class GraphRAG:
    """Pipeline Graph RAG léger : co-occurrence d'entités biomédicales + Qdrant fallback.
    
    Usage identique à SimpleRAG :
        gemini = GeminiClient()
        embedder = LocalEmbedder()  # ou gemini
        
        rag = GraphRAG(embedder=embedder, generator=gemini, corpus=corpus)
        rag.index()
        
        result = rag.query("Does vitamin D reduce cancer risk?")
    """
    
    def __init__(
        self,
        embedder: Embedder,
        generator: GeminiClient,
        corpus: Corpus,
        qdrant_location: str = ":memory:",
        use_bc5cdr: bool = True,
        use_bionlp13cg: bool = False,
        use_general_entity_model: bool = True,
        hop_neighbors: bool = True,
    ):
        self.embedder = embedder
        self.generator = generator
        self.corpus = corpus
        self.embedding_dim = getattr(embedder, "embedding_dim", EMBEDDING_DIM)
        self.hop_neighbors = hop_neighbors
        
        # Graphe et extracteur
        self.extractor = EntityExtractor(
            use_bc5cdr=use_bc5cdr,
            use_bionlp13cg=use_bionlp13cg,
            use_general_model=use_general_entity_model,
        )
        self.graph: nx.Graph = nx.Graph()
        self.entity_info: dict[str, EntityInfo] = {}
        
        # Qdrant pour fallback et reranking
        self.qdrant = QdrantClient(qdrant_location)
        self._indexed = False
    
    # ---------- Indexation ----------
    
    def index(self) -> None:
        """Construit le graphe d'entités ET indexe dans Qdrant pour fallback/reranking."""
        # 1. Extraction d'entités sur tout le corpus
        print("  Extraction d'entités SciSpaCy...")
        entities_per_doc: list[list[tuple[str, str]]] = []
        for doc in tqdm(self.corpus.documents, desc="  NER"):
            ents = self.extractor.extract(doc.text)
            entities_per_doc.append(ents)
        
        # 2. Construire l'index entité -> abstracts
        print("  Construction du graphe...")
        temp_entity_info: dict[str, EntityInfo] = {}
        for doc, ents in zip(self.corpus.documents, entities_per_doc):
            for ent_text, ent_label in ents:
                if ent_text not in temp_entity_info:
                    temp_entity_info[ent_text] = EntityInfo(
                        text=ent_text,
                        labels=set(),
                        doc_indices=set()
                    )
                temp_entity_info[ent_text].labels.add(ent_label)
                temp_entity_info[ent_text].doc_indices.add(doc.global_idx)
        
        # 3. Filtrer les entités trop fréquentes (trop génériques) ou trop rares (bruit)
        corpus_size = self.corpus.size
        max_freq_abs = int(corpus_size * MAX_ENTITY_FREQUENCY)
        self.entity_info = {
            ent_text: info
            for ent_text, info in temp_entity_info.items()
            if 1 <= info.frequency <= max_freq_abs
        }
        n_filtered = len(temp_entity_info) - len(self.entity_info)
        
        # 4. Construire le graphe NetworkX
        # Nœud = entité, arête = co-occurrence dans un même abstract
        for ent_text, info in self.entity_info.items():
            self.graph.add_node(ent_text, labels=info.labels)
        
        # Arêtes : pour chaque abstract, lier toutes les paires d'entités présentes
        for doc, ents in zip(self.corpus.documents, entities_per_doc):
            valid_ents = [e[0] for e in ents if e[0] in self.entity_info]
            for i, e1 in enumerate(valid_ents):
                for e2 in valid_ents[i + 1:]:
                    if self.graph.has_edge(e1, e2):
                        self.graph[e1][e2]["weight"] += 1
                    else:
                        self.graph.add_edge(e1, e2, weight=1)
        
        print(f"  Graphe : {self.graph.number_of_nodes()} entités, "
              f"{self.graph.number_of_edges()} arêtes")
        print(f"  ({n_filtered} entités filtrées : trop fréquentes ou trop rares)")
        
        # 5. Indexer dans Qdrant pour fallback et reranking
        print("  Indexation Qdrant (pour reranking et fallback)...")
        embeddings = self.embedder.embed_batch(
            self.corpus.texts,
            task_type="RETRIEVAL_DOCUMENT"
        )
        
        self.qdrant.recreate_collection(
            collection_name=GRAPH_COLLECTION,
            vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE)
        )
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
        self.qdrant.upsert(collection_name=GRAPH_COLLECTION, points=points)
        
        self._indexed = True
    
    # ---------- Retrieval ----------
    
    def _collect_candidates(self, question: str) -> tuple[set[int], list[str]]:
        """Identifie les abstracts candidats via traversée du graphe.
        
        Returns:
            (set d'indices globaux candidats, liste des entités trouvées dans la question)
        """
        # 1. Entités de la question
        q_entities = self.extractor.extract(question)
        matched_entities = [
            e_text for e_text, _ in q_entities if e_text in self.entity_info
        ]
        
        if not matched_entities:
            return set(), []
        
        # 2. Candidats hop-0 : abstracts contenant au moins une entité de la question
        candidates: set[int] = set()
        for ent in matched_entities:
            candidates.update(self.entity_info[ent].doc_indices)
        
        # 3. Candidats hop-1 : abstracts contenant les voisins de ces entités dans le graphe
        if self.hop_neighbors:
            for ent in matched_entities:
                if ent in self.graph:
                    for neighbor in self.graph.neighbors(ent):
                        candidates.update(self.entity_info[neighbor].doc_indices)
        
        return candidates, matched_entities
    
    def _rerank_by_similarity(
        self,
        question: str,
        candidate_indices: set[int],
        top_k: int
    ) -> list:
        """Reranke les candidats par similarité sémantique via Qdrant.
        
        On exploite le filtre Qdrant pour ne chercher que parmi les candidats.
        """
        q_emb = self.embedder.embed_single(question, task_type="RETRIEVAL_QUERY")
        
        # Construction du filtre typé Qdrant (API 1.10+)
        query_filter = None
        if candidate_indices:
            query_filter = Filter(
                must=[
                    HasIdCondition(has_id=list(candidate_indices))
                ]
            )
        
        # Filtrer Qdrant sur les IDs candidats
        result = self.qdrant.query_points(
            collection_name=GRAPH_COLLECTION,
            query=q_emb.tolist(),
            limit=top_k,
            query_filter=query_filter
        )
        return result.points
    
    def _fallback_simple_retrieval(self, question: str, top_k: int) -> list:
        """Retrieval Qdrant pur si aucune entité reconnue (fallback)."""
        q_emb = self.embedder.embed_single(question, task_type="RETRIEVAL_QUERY")
        result = self.qdrant.query_points(
            collection_name=GRAPH_COLLECTION,
            query=q_emb.tolist(),
            limit=top_k
        )
        return result.points
    
    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list:
        """Retrieval via graphe avec fallback Qdrant.
        
        Returns:
            Liste de points Qdrant (avec .id, .score, .payload).
        """
        if not self._indexed:
            raise RuntimeError("Appelle .index() avant .retrieve()")
        
        candidates, matched_entities = self._collect_candidates(question)
        
        if not candidates:
            # Aucune entité reconnue : fallback Simple RAG
            return self._fallback_simple_retrieval(question, top_k)
        
        if len(candidates) < top_k:
            # Pas assez de candidats via le graphe : élargir avec Qdrant pur
            graph_hits = self._rerank_by_similarity(question, candidates, len(candidates))
            fallback_hits = self._fallback_simple_retrieval(question, top_k)
            # Merge en évitant les doublons (priorité aux graph_hits)
            seen_ids = {h.id for h in graph_hits}
            merged = list(graph_hits)
            for h in fallback_hits:
                if h.id not in seen_ids and len(merged) < top_k:
                    merged.append(h)
            return merged
        
        # Cas nominal : reranking des candidats
        return self._rerank_by_similarity(question, candidates, top_k)
    
    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> RAGResult:
        """Pipeline complet : retrieve + generate."""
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
    
    # ---------- Diagnostics ----------
    
    def graph_stats(self) -> dict:
        """Stats sur le graphe construit (utile pour debug/analyse)."""
        if not self._indexed:
            return {"status": "not_indexed"}
        
        degrees = dict(self.graph.degree())
        top_entities = sorted(degrees.items(), key=lambda x: -x[1])[:10]
        
        return {
            "n_nodes": self.graph.number_of_nodes(),
            "n_edges": self.graph.number_of_edges(),
            "avg_degree": sum(degrees.values()) / len(degrees) if degrees else 0,
            "top_10_entities": top_entities,
            "n_entities_per_label": self._count_by_label()
        }
    
    def _count_by_label(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for info in self.entity_info.values():
            for label in info.labels:
                counts[label] += 1
        return dict(counts)