# Define multiple prompts that ask about the same concept
# using different wording to test retrieval consistency.
prompts = [
    "What is model validation?",
    "Explain model validation.",
    "How is a model independently reviewed?",
    "Describe the purpose of model validation.",
]

# Define the retrieved category for each prompt.
# Each category represents the classification returned by the retrieval system.
retrieved_categories = [
    "validation",
    "validation",
    "validation",
    "validation",
]

# Check whether all prompts retrieve the same category.
# set() removes duplicates, so a length of 1 means all categories are identical.
consistent = len(set(retrieved_categories)) == 1

# Display all prompts used in the consistency test.
print("Prompts tested:")

for prompt in prompts:
    print(f"- {prompt}")

# Display the final retrieval consistency result.
# True means all prompts returned the same category.
# False means at least one prompt returned a different category.
print(f"\nConsistent retrieval category: {consistent}")