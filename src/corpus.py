"""Construction du corpus PubMedQA pour le RAG.

Gère le découpage du dataset en :
- Questions d'évaluation (pour tester le RAG)
- Gold contexts (passages pertinents pour chaque question)
- Distracteurs (passages d'autres questions servant de bruit)
"""
import random
from dataclasses import dataclass
from typing import Optional

from datasets import load_dataset

from src.config import PUBMEDQA_DATASET, PUBMEDQA_SUBSET, RANDOM_SEED


@dataclass
class Document:
    """Un passage (abstract section) dans le corpus.
    
    Attributes:
        global_idx: identifiant unique dans le corpus
        pubid: ID PubMed de l'article source
        local_idx: index de la section dans l'article (0=première section, etc.)
        text: contenu textuel
        label: section (BACKGROUND, METHODS, RESULTS, CONCLUSIONS, ...)
        is_gold_for: pubid de la question pour laquelle ce doc est gold, ou None si distracteur
    """
    global_idx: int
    pubid: int
    local_idx: int
    text: str
    label: Optional[str]
    is_gold_for: Optional[int]


@dataclass
class PubMedQAItem:
    """Une question PubMedQA avec sa ground truth."""
    pubid: int
    question: str
    final_decision: str  # 'yes', 'no', 'maybe'
    long_answer: str
    gold_indices: list[int]  # indices globaux des docs pertinents dans le corpus


@dataclass
class Corpus:
    """Le corpus complet avec les métadonnées d'évaluation."""
    documents: list[Document]
    eval_items: list[PubMedQAItem]
    
    @property
    def size(self) -> int:
        return len(self.documents)
    
    @property
    def texts(self) -> list[str]:
        return [d.text for d in self.documents]
    
    def get_gold_indices(self, pubid: int) -> list[int]:
        """Indices globaux des docs gold pour une question donnée."""
        for item in self.eval_items:
            if item.pubid == pubid:
                return item.gold_indices
        return []


def build_corpus(
    n_eval_questions: int = 50,
    target_corpus_size: int = 500,
    seed: int = RANDOM_SEED
) -> Corpus:
    """Construit un corpus RAG à partir de PubMedQA.
    
    Le corpus contient :
    - Tous les abstracts des `n_eval_questions` questions d'évaluation (gold)
    - Des abstracts distracteurs d'autres questions pour atteindre `target_corpus_size`
    
    Args:
        n_eval_questions: nombre de questions qu'on évaluera (ex: 50 pour prototype, 200 pour run final)
        target_corpus_size: taille totale du pool d'abstracts
        seed: pour reproductibilité du shuffle
    
    Returns:
        Corpus avec documents et eval_items prêts à l'emploi.
    """
    ds = load_dataset(PUBMEDQA_DATASET, PUBMEDQA_SUBSET)
    
    all_items = list(ds['train'])
    random.Random(seed).shuffle(all_items)
    
    eval_raw = all_items[:n_eval_questions]
    distractor_raw = all_items[n_eval_questions:]
    
    documents: list[Document] = []
    eval_items: list[PubMedQAItem] = []
    
    # 1) Gold contexts
    for item in eval_raw:
        pubid = item['pubid']
        gold_indices = []
        
        for local_idx, abs_text in enumerate(item['context']['contexts']):
            label = (
                item['context']['labels'][local_idx]
                if local_idx < len(item['context']['labels'])
                else None
            )
            doc = Document(
                global_idx=len(documents),
                pubid=pubid,
                local_idx=local_idx,
                text=abs_text,
                label=label,
                is_gold_for=pubid
            )
            documents.append(doc)
            gold_indices.append(doc.global_idx)
        
        eval_items.append(PubMedQAItem(
            pubid=pubid,
            question=item['question'],
            final_decision=item['final_decision'],
            long_answer=item['long_answer'],
            gold_indices=gold_indices
        ))
    
    # 2) Distracteurs
    for item in distractor_raw:
        if len(documents) >= target_corpus_size:
            break
        pubid = item['pubid']
        for local_idx, abs_text in enumerate(item['context']['contexts']):
            if len(documents) >= target_corpus_size:
                break
            label = (
                item['context']['labels'][local_idx]
                if local_idx < len(item['context']['labels'])
                else None
            )
            documents.append(Document(
                global_idx=len(documents),
                pubid=pubid,
                local_idx=local_idx,
                text=abs_text,
                label=label,
                is_gold_for=None
            ))
    
    return Corpus(documents=documents, eval_items=eval_items)
