# Create sample retrieval results
# Each result contains a semantic similarity score
# and a keyword matching score
retrieval_results = [
    {
        "text": "Model governance defines ownership.",
        "similarity": 0.55,
        "keyword_match": 0.20,
    },
    {
        "text": "Validation evaluates model performance.",
        "similarity": 0.52,
        "keyword_match": 0.90,
    },
]


# Define a function to calculate a combined reranking score
def calculate_reranking_score(result):
    """Combine semantic and keyword scores."""

    # Give 70% weight to semantic similarity
    # and 30% weight to keyword matching
    return (
        0.70 * result["similarity"]
        + 0.30 * result["keyword_match"]
    )


# Calculate the reranking score for each retrieved document
for result in retrieval_results:
    result["reranking_score"] = calculate_reranking_score(result)


# Sort documents by reranking score from highest to lowest
ranked_results = sorted(
    retrieval_results,
    key=lambda item: item["reranking_score"],
    reverse=True,
)


# Print the reranked retrieval results
for result in ranked_results:
    print(result)