# Define a function that splits text into chunks based on a specified number of words
def chunk_by_words(text, chunk_size):

    # Split the input text into individual words
    words = text.split()

    # Create chunks by taking 'chunk_size' words at a time
    # Then join the words in each chunk back into a string
    return [
        " ".join(words[index:index + chunk_size])
        for index in range(0, len(words), chunk_size)
    ]


# Sample text used to test different chunk sizes
sample_text = """
Independent model validation evaluates conceptual soundness,
data quality, model performance, implementation accuracy,
limitations, ongoing monitoring, and governance controls.
"""


# Test the chunking function using different chunk sizes
for size in [5, 10, 20]:

    # Split the sample text using the current chunk size
    chunks = chunk_by_words(sample_text, size)

    # Print the chunk size being tested
    print(f"\n=== Chunk Size: {size} ===")

    # Print each generated chunk
    for chunk in chunks:
        print(chunk)