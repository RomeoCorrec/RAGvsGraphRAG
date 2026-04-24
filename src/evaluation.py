"""Métriques d'évaluation du retrieval.

Métriques supportées :
- Hit@k : est-ce qu'un passage gold apparaît dans le top k ?
- Recall@k : proportion de passages gold retrouvés dans le top k
"""
from dataclasses import dataclass
from typing import Callable

from tqdm import tqdm

from src.corpus import Corpus, PubMedQAItem


@dataclass
class RetrievalMetrics:
    """Métriques agrégées pour un ensemble de questions."""
    k: int
    hit_rate: float          # fraction de questions avec au moins 1 gold dans top k
    mean_recall: float       # proportion moyenne de gold retrouvés dans top k
    n_questions: int


def evaluate_retrieval(
    retrieve_fn: Callable[[str, int], list],
    items: list[PubMedQAItem],
    corpus: Corpus,
    top_ks: tuple[int, ...] = (1, 3, 5, 10),
    show_progress: bool = True
) -> dict[int, RetrievalMetrics]:
    """Évalue le retrieval sur une liste de questions.
    
    Args:
        retrieve_fn: fonction qui prend (question, top_k) et renvoie une liste de points
                     Qdrant (chacun avec .id et .payload['pubid'])
        items: questions d'évaluation avec leurs gold_indices
        corpus: le corpus pour récupérer les gold indices
        top_ks: valeurs de k pour lesquelles calculer les métriques
        show_progress: barre tqdm si True
    
    Returns:
        Dict {k: RetrievalMetrics}
    """
    max_k = max(top_ks)
    counters = {k: {"hits": 0, "recall_sum": 0.0} for k in top_ks}
    
    iterator = items
    if show_progress:
        iterator = tqdm(items, desc="Évaluation retrieval")
    
    for item in iterator:
        gold_indices_set = set(item.gold_indices)
        
        # Un seul appel à retrieve_fn avec max_k, puis on tronque pour chaque k
        hits = retrieve_fn(item.question, max_k)
        retrieved_pubids = [h.payload["pubid"] for h in hits]
        retrieved_indices = [h.id for h in hits]
        
        for k in top_ks:
            # Hit@k : le bon pubid apparaît-il dans le top k ?
            if item.pubid in retrieved_pubids[:k]:
                counters[k]["hits"] += 1
            
            # Recall@k : proportion de gold indices retrouvés
            if gold_indices_set:
                found = sum(1 for idx in retrieved_indices[:k] if idx in gold_indices_set)
                counters[k]["recall_sum"] += found / len(gold_indices_set)
    
    n = len(items)
    return {
        k: RetrievalMetrics(
            k=k,
            hit_rate=counters[k]["hits"] / n if n else 0.0,
            mean_recall=counters[k]["recall_sum"] / n if n else 0.0,
            n_questions=n
        )
        for k in top_ks
    }


def format_metrics_table(metrics: dict[int, RetrievalMetrics]) -> str:
    """Formate les métriques en tableau ASCII lisible."""
    lines = [
        f"{'k':>4} | {'Hit@k':>8} | {'Recall@k':>10}",
        "-" * 32
    ]
    for k in sorted(metrics.keys()):
        m = metrics[k]
        lines.append(f"{k:>4} | {m.hit_rate:>7.1%}  | {m.mean_recall:>9.1%}")
    return "\n".join(lines)
