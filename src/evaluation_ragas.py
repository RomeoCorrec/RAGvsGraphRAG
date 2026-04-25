"""Évaluation hybride des architectures RAG : computationnelles + RAGAS LLM-based.

Deux niveaux d'évaluation pour optimiser le ratio coût/signal :

1. **Métriques computationnelles** (sur toutes les questions, peu/pas d'appels LLM) :
   - Accuracy yes/no/maybe : extraction par règles + fallback LLM 1 fois par réponse
   - Cosine similarity : similarité sémantique réponse vs ground truth (0 appel LLM)

2. **Métriques RAGAS LLM-based** (sur sous-échantillon, ~6 appels LLM par question) :
   - Faithfulness : la réponse est-elle supportée par les contextes ?
   - Answer Relevancy : la réponse répond-elle à la question ?
   - Context Precision : les contextes récupérés sont-ils utiles ?
   - Context Recall : couvre-t-on toute la ground truth ?
"""
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from tqdm import tqdm

from src.gemini_client import GeminiClient


# ============================================================================
# 1. Métriques computationnelles
# ============================================================================

DECISION_LABELS = {"yes", "no", "maybe"}

# Patterns simples pour extraire yes/no/maybe sans appel LLM dans la majorité des cas
_DECISION_PATTERNS = [
    (r"^\s*(yes|no|maybe)[\.\,\s]", lambda m: m.group(1)),
    (r"^\s*\*\*(yes|no|maybe)\*\*", lambda m: m.group(1)),
    (r"answer\s*(?:is|:)\s*(yes|no|maybe)", lambda m: m.group(1)),
]


def extract_decision_rule_based(answer: str) -> Optional[str]:
    """Tente d'extraire yes/no/maybe par pattern matching, sans appel LLM.
    
    Returns:
        'yes' / 'no' / 'maybe' si extraction réussie, None sinon (fallback LLM nécessaire).
    """
    answer_lower = answer.lower().strip()
    for pattern, extractor in _DECISION_PATTERNS:
        match = re.search(pattern, answer_lower)
        if match:
            decision = extractor(match).lower()
            if decision in DECISION_LABELS:
                return decision
    return None


def extract_decision_llm(answer: str, gemini: GeminiClient) -> str:
    """Fallback LLM pour les cas où le rule-based échoue."""
    prompt = (
        "Classify the following text as 'yes', 'no', or 'maybe' based on whether "
        "it gives an affirmative, negative, or uncertain answer.\n"
        "Respond with only one word: yes, no, or maybe.\n\n"
        f"Text: {answer}\n\n"
        "Answer:"
    )
    response = gemini.generate(prompt).strip().lower()
    # Cleanup : prendre le premier mot reconnu
    for label in DECISION_LABELS:
        if label in response:
            return label
    return "maybe"  # défaut conservateur


def compute_decision_accuracy(
    rag_results: list[dict],
    gemini: Optional[GeminiClient] = None
) -> dict:
    """Calcule l'accuracy yes/no/maybe.
    
    Args:
        rag_results: liste de dicts avec keys 'rag_answer' et 'ground_truth_decision'
        gemini: client Gemini pour fallback LLM (optionnel mais recommandé)
    
    Returns:
        Dict avec 'accuracy', 'n_total', 'n_correct', 'confusion_matrix', 'n_llm_fallbacks'
    """
    confusion: dict[str, dict[str, int]] = {
        true: {pred: 0 for pred in DECISION_LABELS}
        for true in DECISION_LABELS
    }
    correct = 0
    total = 0
    n_llm_fallbacks = 0
    
    for r in rag_results:
        true_label = r["ground_truth_decision"].lower()
        if true_label not in DECISION_LABELS:
            continue
        
        # Tentative rule-based d'abord
        predicted = extract_decision_rule_based(r["rag_answer"])
        
        # Fallback LLM si nécessaire
        if predicted is None:
            if gemini is None:
                predicted = "maybe"  # défaut conservateur si pas de fallback dispo
            else:
                predicted = extract_decision_llm(r["rag_answer"], gemini)
                n_llm_fallbacks += 1
        
        confusion[true_label][predicted] += 1
        if predicted == true_label:
            correct += 1
        total += 1
    
    return {
        "accuracy": correct / total if total else 0.0,
        "n_total": total,
        "n_correct": correct,
        "n_llm_fallbacks": n_llm_fallbacks,
        "confusion_matrix": confusion,
    }


def compute_answer_similarity(
    rag_results: list[dict],
    embedder
) -> dict:
    """Calcule la similarité cosinus entre les réponses RAG et la ground truth.
    
    Args:
        rag_results: liste de dicts avec 'rag_answer' et 'ground_truth_long'
        embedder: instance Embedder (Gemini ou Local) pour calculer les embeddings
    
    Returns:
        Dict avec 'mean_similarity', 'std_similarity', 'similarities' (par question)
    """
    rag_answers = [r["rag_answer"] for r in rag_results]
    ground_truths = [r["ground_truth_long"] for r in rag_results]
    
    rag_embs = embedder.embed_batch(
        rag_answers,
        task_type="SEMANTIC_SIMILARITY",
        show_progress=False
    )
    gt_embs = embedder.embed_batch(
        ground_truths,
        task_type="SEMANTIC_SIMILARITY",
        show_progress=False
    )
    
    similarities = []
    for r_emb, g_emb in zip(rag_embs, gt_embs):
        # Normalisation puis dot product = cosine similarity
        r_norm = r_emb / (np.linalg.norm(r_emb) + 1e-8)
        g_norm = g_emb / (np.linalg.norm(g_emb) + 1e-8)
        sim = float(np.dot(r_norm, g_norm))
        similarities.append(sim)
    
    return {
        "mean_similarity": float(np.mean(similarities)),
        "std_similarity": float(np.std(similarities)),
        "min_similarity": float(np.min(similarities)),
        "max_similarity": float(np.max(similarities)),
        "similarities": similarities,
    }


# ============================================================================
# 2. Métriques RAGAS LLM-based
# ============================================================================

@dataclass
class RagasMetrics:
    """Résultats RAGAS pour un sous-échantillon."""
    n_samples: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    per_sample: list[dict] = field(default_factory=list)


def compute_ragas_metrics(
    rag_results: list[dict],
    gemini_api_key: str,
    n_samples: int = 5
) -> RagasMetrics:
    """Lance l'évaluation RAGAS sur un sous-échantillon de réponses.
    
    Note: cette fonction nécessite ragas et langchain-google-genai installés.
    
    Args:
        rag_results: liste complète des réponses RAG
        gemini_api_key: clé pour configurer RAGAS avec Gemini comme juge
        n_samples: nombre de questions à évaluer (économie d'appels LLM)
    
    Returns:
        RagasMetrics avec scores moyens et détails par sample.
    """
    # Imports paresseux : ragas a beaucoup de dépendances
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_genai import (
        ChatGoogleGenerativeAI,
        GoogleGenerativeAIEmbeddings,
    )
    from datasets import Dataset
    
    # Sous-échantillon (deterministic via seed implicite : on prend les n premiers)
    subset = rag_results[:n_samples]
    
    # Préparer le dataset au format RAGAS
    eval_data = Dataset.from_dict({
        "question": [r["question"] for r in subset],
        "answer": [r["rag_answer"] for r in subset],
        "contexts": [r.get("contexts", r.get("retrieved_texts", [])) for r in subset],
        "ground_truth": [r["ground_truth_long"] for r in subset],
    })
    
    # Configurer RAGAS pour utiliser Gemini comme évaluateur
    judge_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=gemini_api_key,
            temperature=0,
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=gemini_api_key,
        )
    )
    
    # Lancer l'évaluation
    result = evaluate(
        eval_data,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )
    
    # Convertir en dict utilisable
    df = result.to_pandas()
    
    return RagasMetrics(
        n_samples=len(subset),
        faithfulness=float(df["faithfulness"].mean()),
        answer_relevancy=float(df["answer_relevancy"].mean()),
        context_precision=float(df["context_precision"].mean()),
        context_recall=float(df["context_recall"].mean()),
        per_sample=df.to_dict(orient="records"),
    )


# ============================================================================
# 3. Pipeline complet d'évaluation hybride
# ============================================================================

def evaluate_architecture(
    arch_name: str,
    rag_results: list[dict],
    gemini: GeminiClient,
    embedder,
    n_ragas_samples: int = 5,
    skip_ragas: bool = False,
) -> dict:
    """Évaluation hybride complète d'une architecture RAG.
    
    Args:
        arch_name: identifiant de l'architecture (ex: "simple_rag_bge")
        rag_results: liste des réponses RAG à évaluer
        gemini: client pour appels LLM (fallback decision + RAGAS judge)
        embedder: pour la similarité cosinus
        n_ragas_samples: nombre de questions à évaluer avec RAGAS
        skip_ragas: si True, ne calcule que les métriques computationnelles
    
    Returns:
        Dict structuré avec toutes les métriques.
    """
    print(f"\n{'='*60}")
    print(f"Évaluation : {arch_name}")
    print(f"{'='*60}")
    
    # 1. Métriques computationnelles
    print(f"\n[1/3] Accuracy yes/no/maybe (sur {len(rag_results)} questions)...")
    accuracy_metrics = compute_decision_accuracy(rag_results, gemini=gemini)
    print(f"  Accuracy : {accuracy_metrics['accuracy']:.1%} "
          f"({accuracy_metrics['n_correct']}/{accuracy_metrics['n_total']})")
    print(f"  LLM fallbacks utilisés : {accuracy_metrics['n_llm_fallbacks']}")
    
    print(f"\n[2/3] Similarité cosinus avec ground truth...")
    similarity_metrics = compute_answer_similarity(rag_results, embedder)
    print(f"  Mean similarity : {similarity_metrics['mean_similarity']:.3f} "
          f"(±{similarity_metrics['std_similarity']:.3f})")
    print(f"  Min/Max : {similarity_metrics['min_similarity']:.3f} / "
          f"{similarity_metrics['max_similarity']:.3f}")
    
    # 2. Métriques RAGAS (sous-échantillon)
    ragas_dict = None
    if not skip_ragas:
        print(f"\n[3/3] RAGAS LLM-based (sur {n_ragas_samples} questions, "
              f"~{6 * n_ragas_samples} appels LLM)...")
        try:
            ragas_metrics = compute_ragas_metrics(
                rag_results,
                gemini_api_key=gemini.api_key,
                n_samples=n_ragas_samples,
            )
            ragas_dict = {
                "n_samples": ragas_metrics.n_samples,
                "faithfulness": ragas_metrics.faithfulness,
                "answer_relevancy": ragas_metrics.answer_relevancy,
                "context_precision": ragas_metrics.context_precision,
                "context_recall": ragas_metrics.context_recall,
            }
            print(f"  Faithfulness        : {ragas_metrics.faithfulness:.3f}")
            print(f"  Answer Relevancy    : {ragas_metrics.answer_relevancy:.3f}")
            print(f"  Context Precision   : {ragas_metrics.context_precision:.3f}")
            print(f"  Context Recall      : {ragas_metrics.context_recall:.3f}")
        except Exception as e:
            print(f"  ⚠ RAGAS a échoué : {type(e).__name__}: {e}")
            print(f"  (continuera sans RAGAS, métriques computationnelles conservées)")
            ragas_dict = {"error": str(e)}
    else:
        print(f"\n[3/3] RAGAS skippé (--skip-ragas)")
    
    return {
        "architecture": arch_name,
        "n_questions_evaluated": len(rag_results),
        "decision_accuracy": accuracy_metrics,
        "answer_similarity": similarity_metrics,
        "ragas": ragas_dict,
    }
