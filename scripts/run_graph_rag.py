"""Script d'entrée : Graph RAG sur PubMedQA.

Utilise une extraction d'entités SciSpaCy + graphe de co-occurrence + fallback Qdrant.

Usage :
    # Prototype rapide avec BGE local (gratuit, pas de quota)
    python -m scripts.run_graph_rag --pct 5 --embedder bge

    # Run plus large
    python -m scripts.run_graph_rag --pct 20 --embedder bge --n-eval 15

    # Désactiver l'expansion 1-hop (pour comparaison ablation)
    python -m scripts.run_graph_rag --pct 5 --embedder bge --no-hop

    # Désactiver le modèle général SciSpaCy (uniquement BC5CDR)
    python -m scripts.run_graph_rag --pct 5 --embedder bge --no-general-ner
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import load_dataset
from tqdm import tqdm

from src.config import (
    DATA_DIR, DEFAULT_TOP_K,
    PUBMEDQA_DATASET, PUBMEDQA_SUBSET,
)
from src.corpus import build_corpus
from src.gemini_client import GeminiClient
from src.graph_rag import GraphRAG
from src.evaluation import evaluate_retrieval, format_metrics_table


def parse_args():
    parser = argparse.ArgumentParser(
        description="Graph RAG sur PubMedQA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--pct", type=float, default=5.0,
                        help="Pourcentage du dataset à utiliser (default: 5)")
    parser.add_argument("--n-questions", type=int, default=None,
                        help="Override : nombre absolu de questions dans le corpus")
    parser.add_argument("--n-eval", type=int, default=None,
                        help="Override : nombre de questions à évaluer (default: min(20, n-questions))")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Nombre de passages à récupérer (default: {DEFAULT_TOP_K})")
    parser.add_argument("--embedder", type=str, default="gemini",
                        choices=["gemini", "bge"],
                        help="Embedder pour reranking et fallback (default: gemini)")
    parser.add_argument("--no-hop", action="store_true",
                        help="Désactiver l'expansion aux voisins 1-hop du graphe")
    parser.add_argument("--no-bc5cdr", action="store_true",
                        help="Désactiver en_ner_bc5cdr_md (DISEASE, CHEMICAL)")
    parser.add_argument("--use-bionlp13cg", action="store_true",
                        help="Activer en_ner_bionlp13cg_md (16 types biomédicaux étendus)")
    parser.add_argument("--no-general-ner", action="store_true",
                        help="Désactiver en_core_sci_md (modèle général, large mais bruité)")
    parser.add_argument("--llm-sleep", type=float, default=7.0,
                        help="Secondes d'attente entre appels LLM (default: 7)")
    parser.add_argument("--skip-generation", action="store_true",
                        help="Ne faire que retrieval+metrics, pas la génération (économise quota LLM)")
    parser.add_argument("--output", type=str, default=None,
                        help="Fichier JSON de sortie")
    return parser.parse_args()


def resolve_sizes(pct, n_questions_override, n_eval_override):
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
    if embedder_name == "gemini":
        return generator
    elif embedder_name == "bge":
        from src.local_embedder import LocalEmbedder
        return LocalEmbedder()
    else:
        raise ValueError(f"Embedder inconnu : {embedder_name}")


def main():
    args = parse_args()
    ner_suffix_parts = []
    if not args.no_bc5cdr:
        ner_suffix_parts.append("bc5cdr")
    if args.use_bionlp13cg:
        ner_suffix_parts.append("bionlp")
    if not args.no_general_ner:
        ner_suffix_parts.append("general")
    output_suffix = f"_{args.embedder}_{'_'.join(ner_suffix_parts) or 'none'}"
    if args.no_hop:
        output_suffix += "_nohop"
    output_path = (
        Path(args.output) if args.output
        else DATA_DIR / f"graph_rag_results{output_suffix}.json"
    )
    
    n_questions, n_eval, total = resolve_sizes(
        args.pct, args.n_questions, args.n_eval
    )
    effective_pct = 100 * n_questions / total
    
    print("=" * 60)
    print("Graph RAG — PubMedQA")
    print("=" * 60)
    print(f"Dataset total        : {total} questions")
    print(f"Questions pool       : {n_questions} ({effective_pct:.1f}% du dataset)")
    print(f"Questions évaluées   : {n_eval}")
    print(f"Top K                : {args.top_k}")
    print(f"Embedder             : {args.embedder}")
    print(f"Expansion 1-hop      : {not args.no_hop}")
    print(f"NER général          : {not args.no_general_ner}")
    print(f"Génération LLM       : {'Non (skip)' if args.skip_generation else 'Oui'}")
    print()
    
    # 1. Corpus
    print("[1/4] Construction du corpus...")
    corpus = build_corpus(
        n_eval_questions=n_questions,
        target_corpus_size=n_questions * 20
    )
    print(f"  {corpus.size} abstracts, {len(corpus.eval_items)} questions d'éval")
    
    # 2. Construction du Graph RAG
    print(f"\n[2/4] Construction du Graph RAG...")
    generator = GeminiClient()
    embedder = create_embedder(args.embedder, generator)
    
    rag = GraphRAG(
        embedder=embedder,
        generator=generator,
        corpus=corpus,
        use_bc5cdr=not args.no_bc5cdr,
        use_bionlp13cg=args.use_bionlp13cg,
        use_general_entity_model=not args.no_general_ner,
        hop_neighbors=not args.no_hop,
    )
    rag.index()
    
    stats = rag.graph_stats()
    print(f"\n  Top 10 entités (par degré) :")
    for ent, deg in stats["top_10_entities"]:
        print(f"    {ent} (deg={deg})")
    print(f"  Entités par label : {stats['n_entities_per_label']}")
    
    # 3. Évaluation retrieval
    print(f"\n[3/4] Évaluation retrieval sur {n_eval} questions...")
    eval_subset = corpus.eval_items[:n_eval]
    metrics = evaluate_retrieval(rag.retrieve, eval_subset, corpus)
    print()
    print(format_metrics_table(metrics))
    
    # 4. Génération complète (optionnel)
    rag_results = []
    if not args.skip_generation:
        print(f"\n[4/4] Génération RAG complète sur {n_eval} questions "
              f"(sleep {args.llm_sleep}s entre appels)...")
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
            if i < len(eval_subset) - 1 and args.llm_sleep > 0:
                time.sleep(args.llm_sleep)
    else:
        print("\n[4/4] Génération LLM skippée (--skip-generation)")
    
    # Sauvegarde
    output_data = {
        "config": {
            "embedder": args.embedder,
            "embedding_dim": rag.embedding_dim,
            "hop_neighbors": not args.no_hop,
            "use_bc5cdr": not args.no_bc5cdr,
            "use_bionlp13cg": args.use_bionlp13cg,
            "use_general_ner": not args.no_general_ner,
            "dataset_total": total,
            "pct_used": effective_pct,
            "corpus_size": corpus.size,
            "n_questions_pool": n_questions,
            "n_questions_evaluated": len(eval_subset),
            "top_k": args.top_k,
        },
        "graph_stats": {
            "n_nodes": stats["n_nodes"],
            "n_edges": stats["n_edges"],
            "avg_degree": stats["avg_degree"],
            "n_entities_per_label": stats["n_entities_per_label"],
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