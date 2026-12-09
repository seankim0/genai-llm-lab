import pandas as pd

# Create a DataFrame containing Champion and Challenger configurations.
# Each configuration includes retrieval settings and performance metrics.
results = pd.DataFrame(
    [
        {
            "configuration": "Champion",
            "chunk_size": 100,
            "top_k": 3,
            "retrieval_accuracy": 0.80,
            "fallback_accuracy": 0.90,
            "average_latency_ms": 45,
        },
        {
            "configuration": "Challenger",
            "chunk_size": 50,
            "top_k": 5,
            "retrieval_accuracy": 0.87,
            "fallback_accuracy": 0.85,
            "average_latency_ms": 62,
        },
    ]
)

# Display the performance comparison between Champion and Challenger.
# index=False hides the DataFrame row index.
print("=== Champion / Challenger Results ===")
print(results.to_string(index=False))

# Identify the configuration with the highest retrieval accuracy.
# idxmax() returns the index of the row with the maximum value.
best_accuracy_index = results["retrieval_accuracy"].idxmax()

# Retrieve the complete performance metrics for the best configuration.
best_model = results.loc[best_accuracy_index]

# Display the configuration with the highest retrieval accuracy.
print("\n=== Highest Retrieval Accuracy ===")
print(best_model)