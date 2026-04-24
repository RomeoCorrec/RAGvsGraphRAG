# RAG vs Graph RAG on Biomedical Q&A

Benchmark rigoureux de plusieurs architectures RAG sur PubMedQA.

## Structure

```
.
├── src/                    # Code réutilisable
│   ├── config.py           # Constantes
│   ├── gemini_client.py    # Client Gemini avec retry + cache
│   ├── corpus.py           # Construction du corpus PubMedQA
│   ├── simple_rag.py       # Simple RAG baseline
│   └── evaluation.py       # Métriques de retrieval
├── scripts/                # Points d'entrée
│   └── run_simple_rag.py   # Lance le baseline
├── notebooks/              # Exploration
├── cache/                  # Cache d'embeddings (gitignored)
├── data/                   # Résultats JSON
└── requirements.txt
```

## Setup

```bash
uv venv --python 3.11
source .venv/Scripts/activate  # Windows Git Bash
uv pip install -r requirements.txt
```

Créer un fichier `.env` à la racine :
```
GEMINI_API_KEY=ta_cle
```

## Usage

### En script

```bash
# Prototype rapide (corpus 500, 10 questions évaluées)
python -m scripts.run_simple_rag

# Run complet (corpus 10K, 200 questions)
python -m scripts.run_simple_rag --corpus-size 10000 --n-questions 200 --n-eval 200
```

### En code

```python
from src.corpus import build_corpus
from src.gemini_client import GeminiClient
from src.simple_rag import SimpleRAG

gemini = GeminiClient()
corpus = build_corpus(n_eval_questions=50, target_corpus_size=500)

rag = SimpleRAG(gemini, corpus)
rag.index()

result = rag.query("Does vitamin D reduce cancer risk?", top_k=3)
print(result.answer)
print(result.retrieved_pubids)
```

## Métriques

- `Hit@k` : le bon article apparaît-il dans le top k ?
- `Recall@k` : proportion de passages gold retrouvés

## Stack

- Embeddings : `gemini-embedding-001` (768 dim, task_type RETRIEVAL_QUERY/DOCUMENT)
- Vector store : Qdrant (in-memory)
- LLM : `gemini-2.5-flash`
- Dataset : PubMedQA labeled (1000 questions biomédicales)
