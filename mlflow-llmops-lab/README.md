# MLflow Experiment Tracking + PyTorch LLMOps Lab

## Purpose

Continue the `rnn-transformer-llmops` learning project with **MLflow tracking**, validation curves, **early stopping**, best-checkpoint selection, and a held-out test set. Compare RNN, GRU, and causal Transformer architectures without Ollama, an API key, or a GPU.

This is an **educational character-level next-token predictor**, not a pretrained LLM, RAG application, or production-ready GenAI service. Do not interpret next-character perplexity as answer correctness or factual reliability.

## Windows PowerShell quickstart

From `genai-llm-lab` (with your existing `.venv` activated):

```powershell
cd .\mlflow-llmops-lab
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.cli --model all --steps 120 --eval-every 10 --patience 5
```

In a **second** PowerShell terminal, from the same project directory:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [MLflow UI](http://127.0.0.1:5000) and select `pytorch-llmops-comparison`. Each architecture creates a run with hyperparameters, per-checkpoint training and validation loss, final test metrics, and a saved checkpoint artifact. MLflow's official documentation describes runs, metrics, parameters, and artifacts: https://mlflow.org/docs/latest/ml/tracking/

**Quick smoke run** (fewer steps):

```powershell
python -m src.cli --model all --steps 10 --eval-every 5
```

**Without MLflow** (for troubleshooting):

```powershell
python -m src.cli --model gru --steps 20 --no-mlflow
```

## Learning roadmap and key takeaways

| Stage | Code | LLMOps lesson |
|---|---|---|
| 1. Data preparation | `prepare()` | 70/15/15 contiguous train/validation/test split; windows never cross split boundaries; train-only vocabulary with unknown token |
| 2. Architecture | `src/models.py` | Same next-character task across RNN, GRU, and causal Transformer |
| 3. Training | `fit()` | AdamW, cross-entropy, gradient clipping, fixed seed |
| 4. Tracking | `src/cli.py` | MLflow experiment/run, parameters, metrics at each evaluation step, data SHA-256, artifacts |
| 5. Selection | `fit()` | Select checkpoint by validation loss, **not** test loss |
| 6. Early stopping | `fit()` | Stop after `patience` consecutive validation evaluations without improvement |
| 7. Final test | `fit()` | Evaluate test only once after restoring the best validation checkpoint |
| 8. Governance | `metrics.json` | Traceability, limitations, and reproducible comparison |

### How to interpret MLflow charts

- **Train loss decreases, validation loss decreases:** learning improves on both splits.
- **Train loss decreases, validation loss rises:** possible overfitting or data mismatch.
- **Early stopping triggers:** no validation improvement over the configured patience window; not proof of optimality.
- **Test loss differs from validation loss:** expected due to different data; a large gap calls for data/split investigation.
- **Perplexity = exp(cross-entropy):** measures next-character likelihood, not factual accuracy or hallucination.
- **Best step < completed steps:** checkpoint was selected from an earlier evaluation, not the final weights.

### Example interpretation (illustrative only)

```text
Architecture: GRU
Best step: 70
Completed steps: 120
Best validation loss: 0.9
Test loss: 1.2
```

These values are **synthetic examples**, not measured results. The saved `model.pt` corresponds to the **best validation checkpoint**. A test loss above validation loss may indicate distribution differences or selection optimism; investigate before making claims.

## Experiment controls and limitations

1. The included corpus is tiny and repeats sentences; train/validation/test partitions may contain near-duplicates. Results do not establish genuine generalization.
2. A contiguous character split prevents window overlap across boundaries, but **does not** prevent duplicated sentence content across splits. Use document-level, deduplicated splitting for real evaluation.
3. Each model has a different parameter count. Equal steps do not imply equal compute or equal tuning.
4. The test set is evaluated once per run, but repeatedly experimenting and selecting on test results would still leak test information into development decisions.
5. One seed and a single toy dataset do not establish robust model rankings. Repeat across seeds and report variability.
6. Local MLflow SQLite and artifacts are suitable for learning, not a hardened shared service. Protect credentials, use approved infrastructure, and restrict access for organizational data.
7. No real GenAI quality measures are implemented: faithfulness, answer correctness, prompt injection, PII leakage, drift, latency SLOs, and business outcomes require separate evaluation.
8. `requirements.txt` uses compatible version ranges, not a strict lockfile. Capture a resolved dependency lock for stronger reproducibility.

## MLflow artifact vs. GitHub source

`runs/`, `mlflow.db`, and local `mlruns/`/`mlartifacts/` are ignored by Git. GitHub stores code, tests, synthetic sample data, and documentation; MLflow stores run-specific parameters, metrics, and checkpoint artifacts. Real projects need an approved remote artifact store, versioned datasets, lineage, access control, and release gates.

## Next milestones

1. Multi-seed comparisons with confidence intervals and parameter/compute-matched budgets.
2. MLflow Model Registry and approval/promotion workflow (requires an appropriately configured backend).
3. FastAPI + Docker inference service, CI, model monitoring, rollback.
4. Pretrained Transformer + RAG with retrieval, grounding, and human-reviewed evaluation sets.
5. Model risk documentation: intended use, limitations, controls, change management, and periodic monitoring.

## GitHub integration into existing repository

Extract this folder under `genai-llm-lab` alongside `rnn-transformer-llmops`. Do **not** run `git init` inside the subfolder. From the repository root:

```powershell
git status
git add mlflow-llmops-lab/
git commit -m "Add MLflow tracking and early stopping lab"
git push origin main
```

**CI note:** The included `.github/workflows/ci.yml` must be moved to the **repository root** `.github/workflows/mlflow-llmops-ci.yml` to run on GitHub Actions. The workflow assumes this subproject is named `mlflow-llmops-lab`.

## Sources

- [MLflow Tracking documentation](https://mlflow.org/docs/latest/ml/tracking/)
- [MLflow Tracking Quickstart](https://mlflow.org/docs/latest/ml/tracking/quickstart)


---
---
---


## Experiment Tracking and Model Selection

The Transformer model completed 120 training steps and achieved its lowest validation loss of 0.6038 at the final step.

Early stopping was not triggered because validation performance continued to improve through the final evaluation.

The model achieved a test loss of 0.4967 and test perplexity of 1.6433.

Although the test metrics were better than the validation metrics, these results should be interpreted cautiously due to the small dataset and repeated text patterns.

This experiment demonstrates the importance of tracking training and validation performance, selecting checkpoints based on validation metrics, and evaluating the selected model on a separate test dataset.


