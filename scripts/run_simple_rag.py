"""Script d'entrée : Simple RAG baseline sur PubMedQA.

Usage :
    # Avec Gemini (défaut, cloud, nécessite quota)
    python -m scripts.run_simple_rag --pct 5

    # Avec embedder local BGE (gratuit, illimité)
    python -m scripts.run_simple_rag --pct 20 --embedder bge

    # Run complet en local sur 100% du dataset
    python -m scripts.run_simple_rag --pct 100 --n-eval 200 --embedder bge
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_dataset

from src.config import (
    DATA_DIR, DEFAULT_TOP_K,
    PUBMEDQA_DATASET, PUBMEDQA_SUBSET,
)
from src.corpus import build_corpus
from src.gemini_client import GeminiClient
from src.simpleRAG import SimpleRAG
from src.evaluation import evaluate_retrieval, format_metrics_table


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simple RAG baseline sur PubMedQA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--pct", type=float, default=5.0,
        help="Pourcentage du dataset à utiliser (0-100, default: 5)"
    )
    parser.add_argument(
        "--n-questions", type=int, default=None,
        help="Override : nombre absolu de questions dans le corpus"
    )
    parser.add_argument(
        "--n-eval", type=int, default=None,
        help="Override : nombre de questions à évaluer (default: min(20, n-questions))"
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"Nombre de passages à récupérer (default: {DEFAULT_TOP_K})"
    )
    parser.add_argument(
        "--embedder", type=str, default="gemini",
        choices=["gemini", "bge"],
        help="Modèle d'embedding : 'gemini' (cloud, meilleur) ou 'bge' (local, gratuit). Default: gemini"
    )
    parser.add_argument(
        "--llm-sleep", type=float, default=7.0,
        help="Secondes d'attente entre appels LLM pour respecter le rate limit free tier. "
             "Gemini Flash free tier : ~10 req/min → 7s. Flash Lite : ~10 req/min → 7s. "
             "Default: 7"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Fichier JSON de sortie (default: data/simple_rag_results.json)"
    )
    return parser.parse_args()


def resolve_sizes(pct, n_questions_override, n_eval_override):
    """Résout les tailles effectives en combinant pourcentage et overrides."""
    ds = load_dataset(PUBMEDQA_DATASET, PUBMEDQA_SUBSET)
    total = len(ds["train"])
    
    if n_questions_override is not None:
        n_questions = min(n_questions_override, total)
    else:
        n_questions = max(1, int(total * pct / 100))
    
    if n_eval_override is not None:
        n_eval = min(n_eval_override, n_questions)
    else:
        n_eval = min(20, n_questions)
    
    return n_questions, n_eval, total


def create_embedder(embedder_name: str, generator: GeminiClient):
    """Crée l'instance d'embedder selon le choix utilisateur."""
    if embedder_name == "gemini":
        # On réutilise le client de génération comme embedder
        return generator
    elif embedder_name == "bge":
        # Import paresseux : on ne charge sentence-transformers que si nécessaire
        from src.local_embedder import LocalEmbedder
        return LocalEmbedder()
    else:
        raise ValueError(f"Embedder inconnu : {embedder_name}")


def main():
    args = parse_args()
    output_suffix = f"_{args.embedder}"
    output_path = (
        Path(args.output) if args.output
        else DATA_DIR / f"simple_rag_results{output_suffix}.json"
    )
    
    n_questions, n_eval, total = resolve_sizes(
        args.pct, args.n_questions, args.n_eval
    )
    effective_pct = 100 * n_questions / total
    
    print("=" * 60)
    print("Simple RAG baseline — PubMedQA")
    print("=" * 60)
    print(f"Dataset total      : {total} questions")
    print(f"Questions pool     : {n_questions} ({effective_pct:.1f}% du dataset)")
    print(f"Questions évaluées : {n_eval}")
    print(f"Top K              : {args.top_k}")
    print(f"Embedder           : {args.embedder}")
    print()
    
    # 1. Corpus
    print("[1/4] Construction du corpus...")
    corpus = build_corpus(
        n_eval_questions=n_questions,
        target_corpus_size=n_questions * 20
    )
    print(f"  {corpus.size} abstracts, {len(corpus.eval_items)} questions d'éval")
    
    # 2. Indexation
    print(f"\n[2/4] Indexation avec embedder '{args.embedder}'...")
    generator = GeminiClient()  # toujours Gemini pour la génération
    embedder = create_embedder(args.embedder, generator)
    
    rag = SimpleRAG(embedder=embedder, generator=generator, corpus=corpus)
    rag.index()
    
    stats = embedder.cache_stats()
    print(f"  Cache embedder : {stats['n_entries']} entrées ({stats['volume_mb']:.1f} MB)")
    print(f"  Dimension vecteurs : {rag.embedding_dim}")
    
    # 3. Évaluation retrieval
    print(f"\n[3/4] Évaluation retrieval sur {n_eval} questions...")
    eval_subset = corpus.eval_items[:n_eval]
    metrics = evaluate_retrieval(rag.retrieve, eval_subset, corpus)
    print()
    print(format_metrics_table(metrics))
    
    # 4. Génération complète
    print(f"\n[4/4] Génération RAG complète sur {n_eval} questions (sleep {args.llm_sleep}s entre appels)...")
    from tqdm import tqdm
    
    rag_results = []
    for i, item in enumerate(tqdm(eval_subset, desc="Génération")):
        result = rag.query(item.question, top_k=args.top_k)
        rag_results.append({
            "pubid": item.pubid,
            "question": item.question,
            "ground_truth_decision": item.final_decision,
            "ground_truth_long": item.long_answer,
            "rag_answer": result.answer,
            "retrieved_pubids": result.retrieved_pubids,
            "retrieved_indices": result.retrieved_indices,
            "retrieved_texts": result.retrieved_texts,  # ← ajout
            "scores": result.scores,
            "hit_at_top_k": item.pubid in result.retrieved_pubids
        })
        
        # Respecter le rate limit LLM (pas de sleep après le dernier)
        if i < len(eval_subset) - 1 and args.llm_sleep > 0:
            time.sleep(args.llm_sleep)
    
    output_data = {
        "config": {
            "embedder": args.embedder,
            "embedding_dim": rag.embedding_dim,
            "dataset_total": total,
            "pct_used": effective_pct,
            "corpus_size": corpus.size,
            "n_questions_pool": n_questions,
            "n_questions_evaluated": len(rag_results),
            "top_k": args.top_k,
        },
        "retrieval_metrics": {
            k: {"hit_rate": m.hit_rate, "mean_recall": m.mean_recall, "n": m.n_questions}
            for k, m in metrics.items()
        },
        "results": rag_results
    }
    
    output_path.parent.mkdir(exist_ok=True, parents=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nRésultats sauvegardés dans {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()