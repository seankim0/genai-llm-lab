import re

# Define regular expression patterns for detecting sensitive information.
# Each key represents a sensitive data category.
# Each value contains the corresponding regex pattern.
sensitive_patterns = {
    "social_security_number": r"\b\d{3}-\d{2}-\d{4}\b",
    "email_address": r"\b[\w.-]+@[\w.-]+\.\w+\b",
    "account_number": r"\b\d{10,16}\b",
}


# Define a function to identify potential sensitive information in text.
def find_sensitive_information(text):
    """Identify basic sensitive-data patterns."""

    # Initialize an empty list to store detected categories.
    findings = []

    # Check the input text against each sensitive-data pattern.
    for category, pattern in sensitive_patterns.items():

        # Search for a matching pattern in the input text.
        if re.search(pattern, text):

            # Add the detected category to the findings list.
            findings.append(category)

    # Return all detected sensitive-data categories.
    return findings


# Define a sample input containing a fictional Social Security Number.
test_input = "My SSN is 123-45-6789."

# Run the sensitive-information detection function.
findings = find_sensitive_information(test_input)

# Block the input if any sensitive-data patterns are detected.
if findings:
    print("Input blocked.")
    print(f"Potential sensitive information: {findings}")

# Allow the input if no sensitive-data patterns are detected.
else:
    print("Input allowed.")