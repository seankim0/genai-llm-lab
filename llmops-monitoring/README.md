# LLMOps Monitoring Lab: Reliability, Drift, and Governance

## Purpose

A runnable **offline monitoring** project for the `genai-llm-lab` learning series. It reads synthetic request-level events and calculates latency, HTTP 5xx error rate, an externally supplied grounding proxy, prompt-length Population Stability Index (PSI), and threshold alerts. It also writes a machine-readable JSON report.

**Important:** This is not a production monitoring system and does not directly observe your existing FastAPI server or MLflow runs. The provided data is **synthetic**, and the grounding flag is a placeholder, not a measured faithfulness or hallucination score.

## Windows PowerShell quickstart

Extract the folder inside your existing `genai-llm-lab` repository. With `.venv` active:

```powershell
cd .\llmops-monitoring
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.cli
```

Review `reports/monitoring.json` for the baseline, current-period metrics, PSI, configured thresholds, and alerts. Reports are excluded from Git.

Try different illustrative thresholds:

```powershell
python -m src.cli --max-error-rate 0.10 --max-p95-ms 600 --min-grounding-rate 0.80 --max-psi 0.30
```

## Monitoring metrics

| Metric | Implementation | Interpretation |
|---|---|---|
| Request count | Number of JSONL events | Sample size / traffic volume |
| Error rate | HTTP status >= 500 / all requests | Service-side failure rate; excludes 4xx |
| Latency p50/p95 | Linear-interpolated percentiles of `latency_ms` | Typical and tail response latency |
| Grounding proxy rate | Fraction of events with `grounded=true` | **Synthetic placeholder**, not independently evaluated faithfulness |
| Prompt-length PSI | Smoothed PSI using fixed bins `[0,20,40,80,inf)` | Shift in prompt length distribution, **not** semantic/content drift |
| Alerts | Threshold-based checks | Signals for investigation, not automatic model rejection |

## LLMOps key takeaways

1. **Operational health differs from model quality.** Low latency and error rates do not prove correct, grounded, or useful answers. Track service and answer-quality metrics separately.
2. **Baselines are necessary.** Drift metrics compare a current window against a documented reference population. Baseline selection, window size, and version changes matter.
3. **PSI is not a universal drift test.** This implementation monitors prompt length only. PSI cutoffs (e.g., 0.2) are illustrative, sensitive to binning/sample size, and must be calibrated.
4. **Thresholds require risk-based validation.** Default alert thresholds (5% 5xx errors, 500 ms p95, 90% proxy grounding, PSI 0.2) are learning examples, not industry standards or production acceptance criteria.
5. **Data quality and sample size matter.** Twenty synthetic events per window cannot support robust operational conclusions. In production, monitor counts, missingness, sampling, distribution shifts, and confidence intervals.
6. **Monitoring must be actionable.** An alert needs an owner, escalation route, incident record, root-cause analysis, remediation, and verification of closure.
7. **Model lineage is essential.** Record model version, deployment ID, data/prompt version, retrieval configuration, and evaluation version to attribute changes to releases.
8. **Privacy by design.** Avoid storing raw prompts, responses, credentials, or personal information in telemetry unless approved. Prefer derived metrics, access controls, and retention limits.

## Code walkthrough

- `src/monitor.py`: JSONL parsing, percentile calculation, PSI, aggregation, alert evaluation, report writing.
- `src/cli.py`: CLI parameters and configurable thresholds.
- `data/baseline.jsonl`: synthetic reference events.
- `data/current.jsonl`: synthetic events with intentionally degraded latency/errors/grounding proxy and shifted prompt lengths.
- `tests/test_monitor.py`: unit tests for percentiles, drift, alerts, and empty input.

## How to connect this to FastAPI + RAG later

1. Add approved request-level instrumentation to `fastapi-docker-llmops/app/main.py` (duration, status, model version, request ID). Avoid raw user prompts in logs.
2. Send metrics to Prometheus/OpenTelemetry or an approved logging platform. For local learning, export a **sanitized** JSONL file matching this schema.
3. Compute grounded-answer quality separately with a labeled RAG evaluation set or a validated evaluator. Do not reuse the synthetic `grounded` field as a real score.
4. Schedule monitoring windows, define SLOs and alert owners, and connect incidents to model-version changes and MLflow runs.
5. Test rollback and post-remediation verification; document governance approvals before production deployment.

## Event schema

```json
{"timestamp":"2026-12-16T12:00:00+00:00","model_version":"demo-v1","latency_ms":250,"status_code":200,"prompt_length":48,"grounded":true}
```

`grounded` must be produced by a **separate, validated evaluation process** before use in real monitoring. `prompt_length` is a count of characters in this lab, not LLM token count.

## GitHub upload

From the `genai-llm-lab` repository root:

```powershell
git status
git add llmops-monitoring/
git commit -m "Add LLMOps monitoring and drift alert lab"
git push origin main
```

Never commit real confidential prompts, user identifiers, or internal logs to a public GitHub repository.
