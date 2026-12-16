# FastAPI + Docker: PyTorch LLMOps Serving Lab

## Project goal

This is the **next stage after `mlflow-llmops-lab`**. It serves a trained, validation-selected RNN/GRU/Transformer checkpoint through a local HTTP API, then packages the same service in Docker. It does **not** retrain a model or automatically pull one from MLflow. You explicitly copy the chosen model artifact, which makes the deployment input auditable.

This is a small educational **character-level** model, not an LLM, RAG application, or reliable Q&A service. Never use its generated text for business decisions.

## 1. Folder placement

Extract alongside your existing projects:

```text
genai-llm-lab/
  mlflow-llmops-lab/
    runs/transformer/seed_42_steps_120/model.pt
    runs/transformer/seed_42_steps_120/config.json
  fastapi-docker-llmops/
    app/main.py
    app/inference.py
    app/models.py
    model_artifacts/       # create locally, never commit
    Dockerfile
    compose.yaml
    README.md
```

## 2. Copy the best checkpoint (Windows PowerShell)

Open PowerShell in the **`genai-llm-lab` repository root**. The path below matches your earlier Transformer run (`seed=42`, `steps=120`). If the training run used a different architecture, seed, or steps, change the path accordingly. This copies the **best validation checkpoint**, because `mlflow-llmops-lab` saves the best state as `model.pt`.

```powershell
New-Item -ItemType Directory -Force .\fastapi-docker-llmops\model_artifacts
Copy-Item .\mlflow-llmops-lab\runs\transformer\seed_42_steps_120\model.pt .\fastapi-docker-llmops\model_artifacts\
Copy-Item .\mlflow-llmops-lab\runs\transformer\seed_42_steps_120\config.json .\fastapi-docker-llmops\model_artifacts\
```

**Alternative:** In MLflow UI, open the chosen Run > **Artifacts** > `checkpoint`, download `model.pt` and `config.json`, then place them in `model_artifacts/`. The files must come from the **same run**. Do not copy `metrics.json` unless you want it for documentation. The API validates architecture and vocabulary from `config.json`.

## 3. Run FastAPI locally

With your existing `.venv` active:

```powershell
cd .\fastapi-docker-llmops
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/docs** to try the API interactively. Use these endpoints:

- `GET /health`: process is alive, even if no model is loaded.
- `GET /ready`: model is loaded; returns architecture and SHA-256 checkpoint fingerprint, otherwise HTTP 503.
- `POST /generate`: generates a bounded number of characters; invalid characters return HTTP 422.

In a **second** PowerShell terminal:

```powershell
$body = @{ prompt = 'Model validation'; max_new_tokens = 40; temperature = 0.8; seed = 42 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/generate -Method Post -ContentType 'application/json' -Body $body
```

The prompt may contain **only characters seen in the training vocabulary**. For this toy corpus, ordinary English letters, spaces, and punctuation generally work, but arbitrary characters may be rejected. Same checkpoint + same prompt + same seed produces the same sampled output in the same runtime environment.

## 4. Docker deployment (local only)

Install Docker Desktop, start its engine, and verify `docker version`. From `fastapi-docker-llmops`:

```powershell
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f
```

The service is available at **http://127.0.0.1:8000/docs**. The Compose file mounts `./model_artifacts` read-only into `/models` inside the container. The image contains **code and dependencies but not checkpoint weights**. This avoids publishing private model artifacts inside the Docker image. The bind mount requires that the checkpoint files exist on the host.

Stop and remove the container:

```powershell
docker compose down
```

**Port collision:** Stop the local Uvicorn server (`Ctrl+C`) before starting Docker Compose, since both use port 8000. MLflow can continue running on port 5000.

## 5. What each file does

| File | Responsibility |
|---|---|
| `app/models.py` | Exact PyTorch model architecture matching the previous training lab |
| `app/inference.py` | Load checkpoint and config; seed-controlled sampling with a bounded context window |
| `app/main.py` | FastAPI request validation, health/readiness, `/generate` endpoint |
| `Dockerfile` | Python runtime, CPU PyTorch, FastAPI, Uvicorn, non-root user |
| `compose.yaml` | Local port mapping and read-only model artifact mount |
| `tests/test_api.py` | Model loading, deterministic output, request validation, missing-checkpoint readiness |

## 6. LLMOps key takeaways

### Training and serving are separate stages

`mlflow-llmops-lab` trains, evaluates, and selects the best checkpoint by validation loss. This project **loads that frozen checkpoint for inference**. Serving must not update model weights. The deployment artifact must match its architecture, vocabulary, and configuration.

### Model lineage and reproducibility

`GET /ready` exposes a SHA-256 fingerprint of `model.pt`. Record that fingerprint, MLflow run ID, data hash, Git commit, dependency versions, and validation decision in a deployment manifest for production. A checkpoint hash alone does **not** establish the complete training lineage. This sample does not automatically resolve MLflow run IDs.

### Health is not readiness

`/health` checks that the API process responds. `/ready` checks whether the model checkpoint was successfully loaded. An application can be alive but unable to serve inference; the API returns HTTP 503 in that case.

### Input controls and inference reproducibility

Pydantic bounds the prompt to 1-500 characters, new tokens to 0-200, and temperature to (0, 2]. Unknown vocabulary characters are rejected. A fixed sampling seed supports repeatable results; it is **not** a security control or proof of correctness.

### Containerization supports portability, not automatic production readiness

Docker packages a consistent application runtime, while the model is mounted as a separate artifact. This lab uses localhost-only port binding, a non-root container user, and a read-only model mount. It does **not** implement authentication, TLS, rate limiting, production observability, vulnerability scanning, autoscaling, or deployment approvals.

### Model risk and GenAI evaluation remain essential

This tiny model predicts characters, not verified answers. Evaluate latency, error rate, throughput, output quality, security, privacy, drift, and rollback behavior before real deployment. Perplexity and successful HTTP responses do not establish factuality, faithfulness, or business effectiveness.

## 7. GitHub integration

From the parent `genai-llm-lab` root:

```powershell
git status
git add fastapi-docker-llmops/
git commit -m "Add FastAPI Docker inference serving lab"
git push origin main
```

The checkpoint directory is ignored by Git. Move `.github/workflows/ci.yml` from this subfolder to the **repository root** `.github/workflows/fastapi-docker-ci.yml` to enable CI for this lab.

## 8. Next milestones

1. Connect deployment to an approved **MLflow Model Registry** version instead of manually copying files.
2. Add deployment manifest, model signature, request/response schema version, and release approval gate.
3. Measure latency p50/p95, throughput, errors, and resource utilization.
4. Add API authentication, TLS termination, rate limiting, vulnerability scanning, and secret management.
5. Introduce controlled canary deployment and rollback, then RAG and answer-level evaluation.

## Sources

- [FastAPI in Containers](https://fastapi.tiangolo.com/deployment/docker/)
- [Docker Compose Quickstart](https://docs.docker.com/compose/gettingstarted/)
