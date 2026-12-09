# Define a function to check whether the retrieval score
# meets the minimum threshold required to generate an answer.
def check_grounding(retrieval_score, minimum_score=0.15):
    """Allow an answer only when retrieval support is sufficient."""

    # Check whether the retrieval score is below the minimum threshold.
    if retrieval_score < minimum_score:

        # Block answer generation when retrieval support is insufficient.
        return {
            "allow_answer": False,
            "message": (
                "Insufficient supporting information was found."
            ),
        }

    # Allow answer generation when the retrieval score
    # meets or exceeds the minimum threshold.
    return {
        "allow_answer": True,
        "message": "Supporting context is available.",
    }


# Define sample retrieval scores to test the grounding threshold.
test_scores = [0.02, 0.12, 0.25, 0.73]

# Evaluate each retrieval score using the grounding check.
for score in test_scores:

    # Determine whether answer generation should be allowed.
    result = check_grounding(score)

    # Display the retrieval score with two decimal places.
    print(f"Score: {score:.2f}")

    # Display the grounding decision and corresponding message.
    print(result)

    # Print an empty line to separate test results.
    print()