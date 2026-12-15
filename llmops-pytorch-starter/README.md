# PyTorch GenAI + LLMOps Starter

A runnable, CPU-friendly, educational character-level text generation project. **No Hugging Face download, API key, GPU, or Ollama required.**

## What it demonstrates
- PyTorch model definition, training, gradient clipping, checkpointing, and local inference
- Reproducibility via random seeds and stored configuration
- Training loss tracking in JSON, automated unit tests, and GitHub Actions CI
- Model-risk perspective: a training-loss metric is **not** proof of factual accuracy, faithfulness, or business effectiveness

> This tiny GRU character language model is **not** an LLM, a production RAG pipeline, or a reliable factual question-answering system. Generated text may be incoherent. The sample data is synthetic educational content. Do not use outputs for business decisions.

## Windows PowerShell quickstart
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.cli train --epochs 40
python -m src.cli generate --prompt "Model validation" --tokens 80
python -m pytest -q
```

## macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.cli train --epochs 40
python -m src.cli generate --prompt "Model validation" --tokens 80
python -m pytest -q
```

## Artifacts
- `artifacts/model.pt`: learned weights (load only checkpoints from trusted sources)
- `artifacts/config.json`: vocabulary and model settings
- `artifacts/metrics.json`: training loss per epoch

The `artifacts/` directory is ignored by Git. For a real deployment add validation datasets, model registry, provenance, monitoring, security scanning, and release gates.

## Suggested next milestones
1. Add held-out validation loss and perplexity with a train/validation split.
2. Add MLflow tracking and model registry.
3. Add a FastAPI inference service and Docker image.
4. Add document retrieval and grounding checks with a separately evaluated pretrained model.
5. Add prompt-injection, PII leakage, drift, latency, and human-review tests.

## GitHub upload
```powershell
git init
git add .
git commit -m "Add PyTorch GenAI LLMOps starter"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/llmops-pytorch-starter.git
git push -u origin main
```
Create the empty GitHub repository first; replace `YOUR_USERNAME`. Do not commit secrets or proprietary documents.
