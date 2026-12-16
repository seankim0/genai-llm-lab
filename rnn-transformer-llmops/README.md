# RNN vs GRU vs Transformer: PyTorch LLMOps Lab

## Why this project exists

A lower training loss does **not** automatically mean a better language model. This CPU-friendly lab trains three small character-level next-token predictors on the same text, with the same split, context length, optimizer, number of updates, and seed. It makes architectural differences and evaluation limitations concrete.

**Educational only:** These are randomly initialized toy models, not pretrained LLMs or production GenAI systems. Generated text may be nonsensical.

## Quick start (Windows PowerShell)

From inside `rnn-transformer-llmops` with your existing virtual environment activated:

```powershell
python -m pip install -r requirements.txt
python -m src.cli train --model all --steps 40
python -m src.cli generate --model rnn --prompt "Model validation" --tokens 80
python -m src.cli generate --model gru --prompt "Model validation" --tokens 80
python -m src.cli generate --model transformer --prompt "Model validation" --tokens 80
python -m pytest -q
```

For a quicker first run, use `--steps 2`. The Transformer is more compute-intensive on CPU. To train just one model, use `--model transformer` (or `rnn` / `gru`).

## Architecture comparison

| Architecture | PyTorch module | How it handles sequence context | Key trade-off |
|---|---|---|---|
| Vanilla RNN | `nn.RNN` | Recurrent hidden state | Simple and lightweight; struggles with long-range dependencies |
| GRU | `nn.GRU` | Gated recurrent hidden state | More parameters, improved information retention in many settings |
| Causal Transformer | `nn.TransformerEncoder` with a **causal mask** | Self-attention over previous positions | Parallelizable training and direct context interactions; higher memory/compute cost |

The Transformer uses learned position embeddings and an upper-triangular attention mask so a position cannot inspect future tokens. This is essential for a fair next-token prediction task. All three models return logits of shape `[batch, sequence, vocabulary_size]`.

## Code walkthrough

1. `src/cli.py`: parses `train` / `generate` commands.
2. `src/experiment.py` `encode_corpus()`: builds a character-to-ID vocabulary.
3. `make_windows()`: constructs `X` and next-character `Y` by shifting the sequence one position.
4. `src/models.py` `build_model()`: instantiates RNN, GRU, or Transformer.
5. `model(x)`: runs embedding, sequence modeling, and linear prediction head.
6. `F.cross_entropy()`: measures next-character prediction error.
7. `loss.backward()` + `AdamW.step()`: computes gradients and updates weights.
8. `evaluate()`: measures cross-entropy on train and validation windows.
9. `torch.save()` and JSON writes: save weights, configuration, metrics.
10. `generate()`: loads a checkpoint, encodes a prompt, samples next-character IDs, and decodes text.

## LLMOps key takeaways

### 1. Reproducibility is a prerequisite, not proof of performance

We fix a seed and record architecture, steps, context, vocabulary size, parameter count, and wall-clock training time. Exact reproducibility may still vary by hardware or PyTorch version. Dependency ranges in `requirements.txt` are not a strict lockfile.

### 2. Training loss and validation loss answer different questions

- **Train loss**: how well the model fits the training corpus.
- **Validation loss**: how well it predicts held-out text.
- **Perplexity**: `exp(validation_cross_entropy)`; lower means better next-character likelihood on this validation sample.

A lower train loss alongside higher validation loss may indicate overfitting. Perplexity is not answer correctness, factuality, or business impact.

### 3. Compare under a controlled protocol

All models share the same raw 80/20 chronological text split, context window, batch size, optimizer, learning rate, seed, and update count. We also report parameter counts and elapsed time because the models do **not** have equal parameter budgets. Equal update counts do not guarantee equal compute or equally tuned hyperparameters.

**Important limitation:** The sample corpus repeats sentences. Train and validation segments may contain near-identical text, so validation results can look optimistic. Replace it with a larger, deduplicated, document-separated dataset before drawing generalization conclusions. The vocabulary is built from the full sample for this teaching demo; in a stricter experiment, fit the tokenizer on training data only and define an unknown-token policy.

### 4. Causal masking prevents label leakage

In next-token prediction, a Transformer must not attend to later positions in the same input. The model uses a boolean upper-triangular mask. The tests verify that changing future tokens does not alter earlier-position logits.

### 5. Model artifacts need governance

`runs/<architecture>/model.pt` stores weights; `config.json` stores configuration and vocabulary; `metrics.json` stores evaluation results and training history. The `runs/` directory is ignored by Git because checkpoints are generated binaries. A real LLMOps workflow would register immutable model versions in MLflow or another approved registry, track dataset versions and hashes, and control promotion to production.

### 6. This is not a complete LLM evaluation

Missing controls include independent test data, prompt-level answer correctness, grounding/faithfulness, hallucination checks, sensitive-data leakage tests, adversarial prompts, drift monitoring, deployment rollback, and human approval gates. Do not interpret character-level perplexity as proof that generated answers are reliable.

## Example output (illustrative, not measured)

```text
{'architecture': 'gru', 'steps': 40, 'train_loss': ..., 'validation_loss': ..., 'validation_perplexity': ..., 'parameters': ..., 'elapsed_seconds': ...}
```

Actual values are printed by the training command and saved in `runs/<architecture>/metrics.json`. No performance numbers are claimed in advance.

## Suggested next milestones

1. Add document-level, deduplicated train/validation/test splits and an untouched final test set.
2. Log experiment parameters, data hashes, metrics, and model versions in MLflow.
3. Tune models using a fixed compute budget; repeat runs across multiple seeds.
4. Add inference API (FastAPI), containerization (Docker), and CI security tests.
5. Evaluate a pretrained Transformer with retrieval-augmented generation and grounded-answer metrics.
6. Define model release criteria, monitoring thresholds, drift alerts, and rollback plans.

## Add to an existing `genai-llm-lab` repository

Extract this folder **inside** the existing repository, beside `llmops-pytorch-starter`. Do not run `git init` again. From the parent repository root:

```powershell
git status
git add rnn-transformer-llmops/
git commit -m "Add RNN GRU Transformer comparison lab"
git push origin main
```

Do not publish proprietary company documents, secrets, or restricted model artifacts.


--- 
---
---

---

## Experimental Results: RNN vs. GRU vs. Transformer

### 1. Experiment Overview

This experiment compares three character-level language models
using the same dataset and training configuration.

The objective is to evaluate how different neural network architectures
affect predictive performance, generalization, and computational efficiency.

### Experiment Configuration

| Parameter | Value |
|---|---|
| Dataset | `data/sample.txt` |
| Train / Validation Split | 80% / 20% |
| Random Seed | 42 |
| Training Steps | 40 |
| Context Length | 16 |
| Vocabulary Size | 33 |
| Optimizer | AdamW |
| Learning Rate | 0.003 |

### 2. Model Performance Comparison

| Metric | RNN | GRU | Transformer |
|---|---:|---:|---:|
| Parameters | 12,577 | 29,217 | 105,249 |
| Training Loss | **1.6692** | 1.7433 | 1.6928 |
| Validation Loss | 2.0318 | **1.9515** | 2.1108 |
| Validation Perplexity | 7.6277 | **7.0391** | 8.2552 |
| Execution Time (sec) | **0.239** | 0.475 | 0.755 |

**Key Observation:**

The GRU achieved the lowest validation loss and perplexity,
while the vanilla RNN achieved the lowest training loss
and fastest execution time.

The Transformer had the largest number of parameters
but did not achieve the best validation performance.

---

## 3. Key Findings

### 3.1 Model Complexity Does Not Guarantee Better Performance

The Transformer contained approximately 8.4 times more parameters
than the vanilla RNN.

However, it produced the highest validation loss
among the three architectures.

This demonstrates that increasing model complexity
does not necessarily improve predictive performance,
particularly with limited training data and optimization steps.

**LLMOps Takeaway:**

Model selection should be supported by empirical validation
rather than architectural complexity alone.

### 3.2 Training Loss Does Not Necessarily Reflect Generalization

The vanilla RNN achieved the lowest training loss:

- RNN Training Loss: 1.6692
- GRU Training Loss: 1.7433
- Transformer Training Loss: 1.6928

However, the GRU achieved the lowest validation loss:

- RNN Validation Loss: 2.0318
- GRU Validation Loss: 1.9515
- Transformer Validation Loss: 2.1108

This illustrates that stronger performance on training data
does not necessarily translate into better performance
on unseen data.

**LLMOps Takeaway:**

Training metrics should be complemented by independent
validation and testing before selecting a production model.

### 3.3 GRU Demonstrated the Best Validation Performance

The GRU achieved:

- Validation Loss: 1.9515
- Validation Perplexity: 7.0391
- Parameters: 29,217

Compared with the Transformer, the GRU achieved
a lower validation loss using substantially fewer parameters.

However, this result is specific to the current
experimental configuration.

It does not establish that GRU architectures
are generally superior to Transformers.

**LLMOps Takeaway:**

Model performance should be evaluated within the context
of the dataset, training configuration, computational budget,
and intended use case.

### 3.4 Computational Efficiency Matters

Execution times were:

- RNN: 0.239 seconds
- GRU: 0.475 seconds
- Transformer: 0.755 seconds

The Transformer required approximately 3.2 times
the execution time of the vanilla RNN.

These measurements reflect this small local experiment
and should not be interpreted as production inference benchmarks.

**LLMOps Takeaway:**

Model evaluation should consider:

- Predictive performance
- Training and inference latency
- Computational resource requirements
- Model complexity
- Deployment and maintenance costs

### 3.5 Perplexity Is Not Equivalent to Answer Quality

Perplexity is calculated as:

```text
Perplexity = exp(Cross-Entropy Loss)
```

Lower perplexity indicates better next-character prediction
on the evaluated dataset.

However, perplexity does not directly measure:

- Answer Correctness
- Faithfulness to Source Documents
- Hallucination Risk
- Response Relevance
- Business Effectiveness

**LLMOps Takeaway:**

Language modeling metrics should be supplemented
with task-specific GenAI evaluation metrics.

For retrieval-augmented generation (RAG), these may include
answer correctness, faithfulness, context relevance,
and retrieval performance.

---

## 4. Experimental Limitations

This experiment has several important limitations:

1. The training dataset is small and contains repeated sentences.
2. Training and validation segments may share similar text patterns.
3. Each model was trained for only 40 optimization steps.
4. The models have different parameter counts.
5. No hyperparameter optimization was performed.
6. Only one random seed was evaluated.
7. No independent test dataset was used.
8. The experiment does not evaluate factual correctness
   or real-world business outcomes.

Therefore, the results should be interpreted as
an educational model comparison rather than conclusive
evidence of architectural superiority.

---

## 5. LLMOps Key Takeaways

This project demonstrates several foundational
principles of LLMOps and Model Risk Management.

### Reproducibility

Consistent experimental settings, random seeds,
and recorded configurations support reproducible
model development.

### Independent Validation

Training loss alone is insufficient for assessing
model performance.

Validation and test datasets are necessary
to evaluate generalization.

### Model Selection

The most complex model is not necessarily
the most appropriate model.

Model selection should consider predictive performance,
computational efficiency, and operational requirements.

### Model Governance

Model artifacts, training configurations,
evaluation results, and model versions
should be systematically documented and tracked.

### Continuous Monitoring

Production models require ongoing monitoring
for performance degradation, data drift,
operational issues, and emerging risks.

### GenAI Evaluation

Traditional language modeling metrics,
such as cross-entropy and perplexity,
do not fully capture the reliability of GenAI systems.

Additional evaluation frameworks are required
to assess factual accuracy, grounding,
hallucination risk, and business effectiveness.

---

## 6. Overall Conclusion

> **The best model is not necessarily the most complex model
> or the model with the lowest training loss.**
>
> Effective LLMOps requires reproducible experimentation,
> independent validation, appropriate evaluation metrics,
> computational efficiency assessment, and ongoing monitoring.
>
> Model selection should be based on demonstrated generalization
> and operational requirements rather than architectural
> complexity alone.

### Next Steps

Future enhancements to this project will focus on:

1. MLflow Experiment Tracking
2. Train / Validation / Test Evaluation
3. Hyperparameter Optimization
4. Model Versioning and Registry
5. FastAPI Model Deployment
6. Docker Containerization
7. RAG Evaluation and Monitoring
8. AI Model Governance and Release Controls



---
---
---



---

## Experimental Results: RNN vs. GRU vs. Transformer

### 1. Experiment Overview

This experiment evaluates three character-level language models
using identical datasets and training configurations.

The primary objective is to understand how model architecture
and training duration affect predictive performance,
generalization, and computational efficiency.

### Experiment Configuration

| Parameter | Value |
|---|---|
| Dataset | `data/sample.txt` |
| Train / Validation Split | 80% / 20% |
| Random Seed | 42 |
| Context Length | 16 |
| Vocabulary Size | 33 |
| Optimizer | AdamW |
| Learning Rate | 0.003 |
| Training Steps | 40 and 120 |

---

### 2. Model Performance Comparison

#### Experiment 1: 40 Training Steps

| Metric | RNN | GRU | Transformer |
|---|---:|---:|---:|
| Parameters | 12,577 | 29,217 | 105,249 |
| Training Loss | **1.6692** | 1.7433 | 1.6928 |
| Validation Loss | 2.0318 | **1.9515** | 2.1108 |
| Validation Perplexity | 7.6277 | **7.0391** | 8.2552 |
| Execution Time (sec) | **0.239** | 0.475 | 0.755 |

**Key Observation:**

At 40 training steps, the GRU achieved the lowest validation
loss and perplexity.

The Transformer had the largest number of parameters but
the highest validation loss.

This suggests that architectural complexity alone does not
guarantee better performance under limited training conditions.

#### Experiment 2: 120 Training Steps

| Metric | RNN | GRU | Transformer |
|---|---:|---:|---:|
| Parameters | 12,577 | 29,217 | 105,249 |
| Training Loss | 0.5792 | 0.5051 | **0.4835** |
| Validation Loss | 0.8002 | 0.7382 | **0.7192** |
| Validation Perplexity | 2.2260 | 2.0922 | **2.0528** |
| Execution Time (sec) | **0.604** | 0.992 | 1.175 |

**Key Observation:**

At 120 training steps, the Transformer achieved the lowest
training loss, validation loss, and validation perplexity.

The GRU remained competitive despite using substantially
fewer parameters.

---

### 3. Impact of Additional Training

The following table compares validation loss between
40 and 120 training steps.

| Model | 40 Steps | 120 Steps | Reduction |
|---|---:|---:|---:|
| RNN | 2.0318 | 0.8002 | 60.6% |
| GRU | 1.9515 | 0.7382 | 62.2% |
| Transformer | 2.1108 | 0.7192 | **65.9%** |

All three architectures demonstrated substantial improvements
in validation loss as the number of training steps increased.

The Transformer achieved the largest relative reduction
in validation loss.

Importantly, the model ranking changed between experiments:

- At 40 steps, GRU achieved the lowest validation loss.
- At 120 steps, Transformer achieved the lowest validation loss.

This demonstrates that model comparisons can be sensitive
to the training budget and optimization configuration.

---

## 4. LLMOps Key Findings

### 4.1 Model Selection Depends on the Training Budget

At 40 training steps, the GRU demonstrated the strongest
validation performance.

However, after increasing the training duration to
120 steps, the Transformer achieved the lowest validation loss.

**LLMOps Takeaway:**

Model selection should not rely on a single training
configuration or an arbitrarily selected number of steps.

A robust evaluation process should consider:

- Training duration
- Learning rate
- Model architecture
- Hyperparameter optimization
- Computational budget
- Validation performance

Model rankings may change as these conditions change.

### 4.2 Model Complexity Does Not Guarantee Better Performance

The Transformer contained 105,249 parameters, compared with
29,217 for the GRU and 12,577 for the vanilla RNN.

Although the Transformer achieved the lowest validation loss
at 120 steps, it did not outperform the GRU at 40 steps.

**LLMOps Takeaway:**

Larger models may require different optimization budgets
to demonstrate their potential advantages.

Model complexity should be justified by measurable
performance improvements and operational requirements.

### 4.3 Training Loss and Validation Loss Must Be Evaluated Separately

At 40 steps, the vanilla RNN achieved the lowest training loss,
while the GRU achieved the lowest validation loss.

At 120 steps, the Transformer achieved the lowest values
for both metrics.

These results illustrate why training loss alone
is insufficient for model selection.

**LLMOps Takeaway:**

Independent validation is necessary to evaluate
out-of-sample predictive performance.

However, validation results should also be interpreted
in the context of data quality, representativeness,
and potential information leakage.

### 4.4 Computational Efficiency Is an Important Trade-off

At 120 steps, execution times were:

- RNN: 0.604 seconds
- GRU: 0.992 seconds
- Transformer: 1.175 seconds

The Transformer required approximately 1.9 times
the execution time of the vanilla RNN.

However, it achieved a lower validation loss.

The GRU offered a relatively favorable balance between
validation performance and model size in this experiment.

**LLMOps Takeaway:**

Production model selection should balance:

- Predictive performance
- Training cost
- Inference latency
- Memory requirements
- Deployment complexity
- Model maintenance

These local execution times are illustrative and
should not be treated as production benchmarks.

### 4.5 Perplexity Measures Prediction Uncertainty, Not Answer Quality

Perplexity is calculated as:

```text
Perplexity = exp(Cross-Entropy Loss)
```

At 120 training steps:

| Model | Validation Perplexity |
|---|---:|
| RNN | 2.2260 |
| GRU | 2.0922 |
| Transformer | **2.0528** |

The Transformer achieved the lowest validation perplexity,
indicating the strongest next-character predictive likelihood
on this validation sample.

However, perplexity does not directly evaluate:

- Answer Correctness
- Faithfulness
- Hallucination Risk
- Context Relevance
- Business Effectiveness

**LLMOps Takeaway:**

Language modeling metrics should be supplemented
with task-specific evaluation methods before deploying
a generative AI application.

---

## 5. Experimental Limitations

The results should be interpreted with several limitations
in mind.

1. The training dataset is small and contains repeated sentences.
2. Training and validation segments may contain similar patterns.
3. The experiment uses a single random seed.
4. No independent test dataset was evaluated.
5. The models have substantially different parameter counts.
6. No model-specific hyperparameter tuning was performed.
7. Equal training steps do not imply equal computational budgets.
8. The experiment does not evaluate factual correctness,
   hallucination risk, or real-world business outcomes.

Therefore, the results demonstrate the behavior of these
architectures under a specific educational configuration,
rather than establishing general architectural superiority.

---

## 6. Overall LLMOps Key Takeaways

### Reproducibility

Consistent experimental configurations and random seeds
support reproducible model development and comparison.

### Model Evaluation

Training loss, validation loss, and perplexity provide
different perspectives on model performance.

No single metric is sufficient for comprehensive
model evaluation.

### Training Budget

Model rankings can change as training progresses.

Model comparisons should consider training duration,
computational resources, and optimization settings.

### Model Selection

The most complex model is not necessarily the best choice.

Model selection should balance predictive performance,
generalization, computational efficiency, and operational risk.

### Model Governance

Training configurations, evaluation results, model versions,
and experimental limitations should be systematically documented.

### Continuous Monitoring

Production models require ongoing monitoring for
performance degradation, data drift, operational failures,
and emerging model risks.

### GenAI Evaluation

Cross-entropy and perplexity are useful language modeling
metrics but do not establish factual reliability or
business effectiveness.

Additional evaluations are necessary for production
GenAI applications.

---

## 7. Final Conclusion

> **Model performance depends not only on architecture
> but also on training duration, optimization settings,
> data quality, and evaluation methodology.**
>
> In this experiment, the GRU achieved the lowest validation
> loss at 40 training steps, while the Transformer achieved
> the lowest validation loss at 120 steps.
>
> This highlights the importance of controlled experimentation,
> independent validation, and computational efficiency
> in LLMOps and Model Risk Management.

### Recommended Next Steps

1. Evaluate additional training steps (200, 400, and 800).
2. Track training and validation loss across multiple checkpoints.
3. Implement early stopping based on validation loss.
4. Conduct multiple-seed experiments.
5. Introduce an independent test dataset.
6. Implement MLflow experiment tracking.
7. Compare models under equivalent computational budgets.
8. Expand evaluation to GenAI-specific quality metrics.



