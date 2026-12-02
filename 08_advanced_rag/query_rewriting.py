# Create a dictionary that maps informal user questions
# to search-friendly queries containing more relevant keywords
query_rewrites = {
    "How do we check a model?": (
        "independent model validation performance risk evaluation"
    ),
    "Why does an LLM make things up?": (
        "LLM hallucination unsupported generated information"
    ),
}


# Define a function that rewrites a query for better retrieval
def rewrite_query(query):
    """Rewrite known informal queries for retrieval."""

    # Return the rewritten query if it exists in the dictionary
    # Otherwise, return the original query unchanged
    return query_rewrites.get(query, query)


# Create sample user questions to test the query rewriting function
questions = [
    "How do we check a model?",
    "Why does an LLM make things up?",
    "What is model governance?",
]


# Process each question one at a time
for question in questions:

    # Print the original user question
    print(f"Original: {question}")

    # Rewrite the question and print the retrieval-friendly version
    print(f"Rewritten: {rewrite_query(question)}\n")