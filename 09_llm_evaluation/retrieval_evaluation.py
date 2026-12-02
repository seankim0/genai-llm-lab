# Create test cases to evaluate retrieval performance
# Each case contains a question, the expected category,
# and the category actually returned by the retrieval system
test_cases = [
    {
        "question": "What is model validation?",
        "expected_category": "validation",
        "retrieved_category": "validation",
    },
    {
        "question": "What is hallucination?",
        "expected_category": "genai",
        "retrieved_category": "genai",
    },
    {
        "question": "Who owns the model?",
        "expected_category": "governance",
        "retrieved_category": "validation",
    },
]


# Initialize a counter for correctly retrieved categories
correct = 0


# Evaluate each test case
for test_case in test_cases:

    # Compare the expected category with the retrieved category
    is_correct = (
        test_case["expected_category"]
        == test_case["retrieved_category"]
    )

    # Convert True/False to 1/0 and add it to the correct count
    correct += int(is_correct)

    # Print the question and whether retrieval was correct
    print(f"Question: {test_case['question']}")
    print(f"Correct retrieval: {is_correct}\n")


# Calculate retrieval accuracy:
# number of correct results divided by total number of test cases
accuracy = correct / len(test_cases)


# Display the final accuracy as a percentage
print(f"Retrieval Accuracy: {accuracy:.2%}")