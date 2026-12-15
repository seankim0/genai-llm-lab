## Retrieval Evaluation

The retrieval pipeline was evaluated using a small synthetic test set.

### Metrics

- Top-1 retrieval accuracy
- Relevance of retrieved context
- Unsupported-query fallback behavior

### Observation

The experiment demonstrated that retrieval performance depends on query wording, document vocabulary, and chunk construction.


## Disclaimer: Educational Heuristic Only

This example demonstrates a simple, rule-based heuristic for identifying
potentially unsupported terms in LLM-generated responses.

**This implementation is intended for educational purposes only and
should not be considered a production-ready hallucination detector.**

### Limitations

- **Word-Level Matching:** Compares individual words rather than
  evaluating the semantic meaning of generated claims.

- **False Positives:** Common words, synonyms, and valid paraphrases
  may be incorrectly flagged as unsupported.

- **False Negatives:** A generated response may contain factually
  incorrect statements even when all words appear in the source.

- **No Semantic Understanding:** The heuristic cannot determine
  whether a generated claim is logically supported by the source.

- **No Contextual Evaluation:** The approach does not account for
  relationships between words, context, or factual consistency.

### Production Considerations

Production-grade RAG evaluation requires more sophisticated methods,
including:

1. Claim-level verification against retrieved source documents.
2. Semantic similarity and Natural Language Inference (NLI).
3. Faithfulness and factual correctness evaluation.
4. LLM-as-a-Judge evaluation with clearly defined scoring criteria.
5. Human review and validation for high-risk applications.

### Key Takeaway

**Unsupported word detection is not equivalent to hallucination detection.**

This exercise introduces the basic concept of source-grounded evaluation.
It should not be used to make production decisions about the reliability,
accuracy, or trustworthiness of LLM-generated responses.