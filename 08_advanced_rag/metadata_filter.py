# Create a list of documents
# Each document contains text and a category
documents = [
    {
        "text": "Validation evaluates model performance.",
        "category": "validation",
    },
    {
        "text": "Governance defines model ownership.",
        "category": "governance",
    },
    {
        "text": "RAG retrieves supporting documents.",
        "category": "genai",
    },
]


# Specify the category we want to retrieve
selected_category = "validation"


# Filter documents using a list comprehension
# Keep only documents whose category matches the selected category
filtered_documents = [
    document
    for document in documents
    if document["category"] == selected_category
]


# Print the documents that matched the filter
print(filtered_documents)