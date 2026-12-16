# RAG + LLM Evaluation Lab: Retrieval, Evidence, and Governance

## What this project teaches

This is an **offline, immediately runnable RAG evaluation baseline** designed to continue the `genai-llm-lab` learning series. It uses a tiny synthetic document collection on model validation, monitoring, and RAG governance. It separates **retrieval quality** from **answer grounding** and reports explicit evaluation cases.

**Important distinction:** The default answerer is **extractive, not a generative LLM**. It returns the top-ranked source text with a citation, or abstains when retrieval evidence is below a threshold. Therefore, this project does **not** implement neural generation, LLM-as-judge, RAGAS, hallucination scoring, or semantic answer correctness. Those are the next milestones. It runs without a GPU, Ollama, cloud credentials, or model downloads.

## Setup (Windows PowerShell)

Extract `rag-llm-evaluation` inside the existing `genai-llm-lab` repository. With your existing `.venv` active:

```powershell
cd .\rag-llm-evaluation
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.cli ask --question "What does model validation assess?"
python -m src.cli evaluate
```

Review `results/evaluation.json` for each test case, the retrieved documents, citations, scores, and aggregate metrics. The `results/` directory is ignored by Git.

## Architecture and code walkthrough

| Stage | Code | Purpose |
|---|---|---|
| Document corpus | `data/docs/*.txt` | Three small educational documents |
| Evaluation cases | `data/eval.jsonl` | Questions, relevant document IDs, reference answers |
| Tokenization | `src/rag.py` `tokenize()` | Lowercase word tokens (not an LLM tokenizer) |
| Retrieval | `Retriever.search()` | Sparse TF-IDF cosine similarity; top-k ranking |
| Evidence gate | `answer()` | Abstain if top similarity is below threshold |
| Answer baseline | `answer()` | Return the highest-ranked source verbatim, with a source ID |
| Retrieval evaluation | `retrieval_metrics()` | Precision@K, Recall@K, F1@K, Hit@K |
| Evidence checks | `evaluate()` | Citation existence and exact extractive support |
| Reports | `results/evaluation.json` | Per-case results and aggregate metrics |

## LLMOps / Model Risk Key Takeaways

### 1. Retrieval quality and answer quality are different

**Retrieval:** Did the system find the documents labeled relevant in the evaluation set? **Answer:** Is the response correct, complete, and supported? This project measures retrieval and exact extractive support, but not semantic answer correctness. A relevant retrieved document alone does not guarantee a correct answer.

### 2. Precision@K, Recall@K, and F1@K have distinct meanings

For a query with relevant document set `R` and retrieved eligible documents `P`:

- `Precision@K = |P ∩ R| / |P|`
- `Recall@K = |P ∩ R| / |R|`
- `F1@K = 2PR/(P+R)` when `P+R>0`
- `Hit@K = 1` when at least one relevant document is retrieved

**Implementation note:** This educational implementation applies the similarity threshold to the top-k list before calculating metrics. Therefore, the metrics are *thresholded top-k* metrics, not necessarily standard unfiltered Precision@K. For cases with no relevant documents, recall is defined as 1 only if no documents pass the threshold; this is a stated project convention, not a universal standard.

### 3. Grounding is not the same as factual correctness

The answerer returns a complete source passage, so `extractive_support` checks whether the answer exactly matches a cited document. This does **not** establish that the source is true, relevant to every aspect of the question, or that a generated response would be faithful. `citation_valid` checks source existence, not citation relevance.

### 4. Abstention is an operational control

When the top retrieval score is below `--threshold`, the answerer returns `Insufficient evidence in the provided documents.` This avoids unsupported generation in this baseline. The similarity threshold `0.12` is **illustrative, not a validated risk-based cutoff**. Tune it on representative labeled questions and evaluate false abstentions and unsupported answers separately.

### 5. Evaluation data quality matters

The included four cases are synthetic and too small to justify production thresholds. A real evaluation set should include answerable, unanswerable, ambiguous, adversarial, multi-hop, and stale-document cases, with adjudicated relevance labels and independent test splits. Avoid evaluation leakage and document duplication.

### 6. Traceability enables governance

Each output records question, expected relevant document IDs, retrieved IDs, source citations, abstention decision, and metrics. Production systems additionally need corpus version/hash, embedding model and reranker versions, prompt templates, LLM model version, human review, and change approvals.

## Example commands

```powershell
python -m src.cli ask --question "What should monitoring track?" --top-k 2
python -m src.cli ask --question "quantum banana xyz"
python -m src.cli evaluate --top-k 2 --threshold 0.12
python -m src.cli evaluate --top-k 1 --threshold 0.2 --output results/experiment_top1.json
```

Compare threshold and top-k settings to understand the tradeoff between missed evidence and irrelevant context. **Do not select thresholds solely on the same evaluation cases used to report final results.**

## Next steps toward a real GenAI RAG application

1. Replace TF-IDF with embeddings, hybrid retrieval (BM25 + vectors), and reranking, while keeping the same labeled test set.
2. Add a **separately configured pretrained LLM** via a local Ollama endpoint or a managed service. Require answers to cite retrieved passages; keep an explicit abstention policy.
3. Evaluate generated answers with **faithfulness**, **answer correctness**, **citation precision**, and human-reviewed examples. RAGAS can help when its dependencies and judge-model configuration are available; do not treat automated scores as ground truth.
4. Track retrieval and generation experiments with MLflow: corpus version, chunk size, top-k, model ID, latency, token cost, and evaluation scores.
5. Add prompt-injection, PII leakage, stale-source, access-control, drift, and production monitoring tests.
6. Define risk-tiered release criteria and independent review before deploying on organizational documents.

## GitHub integration

From the `genai-llm-lab` repository root:

```powershell
git status
git add rag-llm-evaluation/
git commit -m "Add offline RAG retrieval and evaluation lab"
git push origin main
```

The included corpus is synthetic. Never upload restricted company documents or credentials to a public repository.
