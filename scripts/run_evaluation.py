"""Script d'évaluation comparative Simple RAG vs Graph RAG.

Lit les résultats JSON existants (générés par run_simple_rag et run_graph_rag),
ou les régénère si nécessaire, puis applique l'évaluation hybride et produit
un fichier comparatif final.

Usage :
    # Évaluation à partir des fichiers JSON existants
    python -m scripts.run_evaluation --simple-results data/simple_rag_results_bge.json \\
                                     --graph-results data/graph_rag_results_bge_bc5cdr_general.json

    # Skip RAGAS si quota LLM serré
    python -m scripts.run_evaluation --simple-results ... --graph-results ... --skip-ragas

    # Plus de samples RAGAS (par défaut: 5)
    python -m scripts.run_evaluation --simple-results ... --graph-results ... --n-ragas 10
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_DIR
from src.gemini_client import GeminiClient
from src.evaluation_ragas import evaluate_architecture


def parse_args():
    parser = argparse.ArgumentParser(
        description="Évaluation comparative des architectures RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--simple-results", type=str,
        default=str(DATA_DIR / "simple_rag_results_bge.json"),
        help="Fichier JSON des résultats Simple RAG"
    )
    parser.add_argument(
        "--graph-results", type=str,
        default=str(DATA_DIR / "graph_rag_results_bge_bc5cdr_general.json"),
        help="Fichier JSON des résultats Graph RAG"
    )
    parser.add_argument(
        "--embedder", type=str, default="bge",
        choices=["gemini", "bge"],
        help="Embedder pour la similarité (default: bge, gratuit)"
    )
    parser.add_argument(
        "--n-ragas", type=int, default=5,
        help="Nombre de questions évaluées avec RAGAS (default: 5)"
    )
    parser.add_argument(
        "--skip-ragas", action="store_true",
        help="Skip RAGAS (uniquement métriques computationnelles)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Fichier JSON de sortie (default: data/evaluation_comparative.json)"
    )
    return parser.parse_args()


def load_results(path: str) -> dict:
    """Charge un fichier de résultats RAG."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if not data.get("results"):
        raise ValueError(
            f"{path} ne contient pas de réponses générées (results: []).\n"
            f"Relance run_simple_rag/run_graph_rag SANS --skip-generation pour générer "
            f"les réponses RAG d'abord."
        )
    return data


def create_embedder(embedder_name: str, generator: GeminiClient):
    if embedder_name == "gemini":
        return generator
    elif embedder_name == "bge":
        from src.local_embedder import LocalEmbedder
        return LocalEmbedder()
    raise ValueError(f"Embedder inconnu : {embedder_name}")


def main():
    args = parse_args()
    output_path = (
        Path(args.output) if args.output
        else DATA_DIR / "evaluation_comparative.json"
    )
    
    print("=" * 60)
    print("Évaluation comparative — Simple RAG vs Graph RAG")
    print("=" * 60)
    print(f"Simple RAG file  : {args.simple_results}")
    print(f"Graph RAG file   : {args.graph_results}")
    print(f"Embedder         : {args.embedder}")
    print(f"RAGAS samples    : {0 if args.skip_ragas else args.n_ragas}")
    
    # Chargement
    simple_data = load_results(args.simple_results)
    graph_data = load_results(args.graph_results)
    
    print(f"\nSimple RAG : {len(simple_data['results'])} réponses")
    print(f"Graph RAG  : {len(graph_data['results'])} réponses")
    
    # Setup
    gemini = GeminiClient()
    embedder = create_embedder(args.embedder, gemini)
    
    # IMPORTANT : pour RAGAS, on a besoin d'avoir les contextes (retrieved_texts)
    # dans chaque résultat. Si absent, on extrait depuis retrieved_indices.
    # On vérifie pour Simple RAG :
    if simple_data["results"] and "contexts" not in simple_data["results"][0] and \
       "retrieved_texts" not in simple_data["results"][0]:
        print("\n⚠ Les fichiers de résultats ne contiennent pas les textes des contextes.")
        print("  RAGAS ne pourra pas calculer faithfulness/context_precision correctement.")
        print("  Régénère les résultats avec une version récente du script.")
    
    # Évaluation Simple RAG
    eval_simple = evaluate_architecture(
        arch_name="simple_rag",
        rag_results=simple_data["results"],
        gemini=gemini,
        embedder=embedder,
        n_ragas_samples=args.n_ragas,
        skip_ragas=args.skip_ragas,
    )
    
    # Évaluation Graph RAG
    eval_graph = evaluate_architecture(
        arch_name="graph_rag",
        rag_results=graph_data["results"],
        gemini=gemini,
        embedder=embedder,
        n_ragas_samples=args.n_ragas,
        skip_ragas=args.skip_ragas,
    )
    
    # Comparaison directe
    print("\n" + "=" * 60)
    print("RÉSUMÉ COMPARATIF")
    print("=" * 60)
    print(f"\n{'Métrique':<30} {'Simple RAG':>12} {'Graph RAG':>12} {'Δ':>8}")
    print("-" * 65)
    
    simple_acc = eval_simple["decision_accuracy"]["accuracy"]
    graph_acc = eval_graph["decision_accuracy"]["accuracy"]
    print(f"{'Decision accuracy':<30} {simple_acc:>11.1%}  {graph_acc:>11.1%}  "
          f"{(graph_acc-simple_acc)*100:+6.1f}pp")
    
    simple_sim = eval_simple["answer_similarity"]["mean_similarity"]
    graph_sim = eval_graph["answer_similarity"]["mean_similarity"]
    print(f"{'Answer similarity (mean)':<30} {simple_sim:>11.3f}  {graph_sim:>11.3f}  "
          f"{graph_sim-simple_sim:+7.3f}")
    
    if not args.skip_ragas and eval_simple["ragas"] and "error" not in eval_simple["ragas"]:
        for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
            s_val = eval_simple["ragas"].get(metric, 0)
            g_val = eval_graph["ragas"].get(metric, 0)
            print(f"{f'RAGAS {metric}':<30} {s_val:>11.3f}  {g_val:>11.3f}  "
                  f"{g_val-s_val:+7.3f}")
    
    # Sauvegarde
    output_data = {
        "config": {
            "simple_results_file": args.simple_results,
            "graph_results_file": args.graph_results,
            "embedder": args.embedder,
            "n_ragas_samples": 0 if args.skip_ragas else args.n_ragas,
        },
        "simple_rag": eval_simple,
        "graph_rag": eval_graph,
    }
    
    output_path.parent.mkdir(exist_ok=True, parents=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nRésultats sauvegardés dans {output_path}")
    print("Done.")


if __name__ == "__main__":
    main()
