from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

# Initialize a locally hosted LLM.
llm = ChatOllama(model="qwen3:8b", temperature=0)

# Define the prompt template.
prompt = ChatPromptTemplate.from_template(
    "Answer the following question clearly: {question}"
)

# Connect the prompt to the LLM.
chain = prompt | llm

# Execute the chain.
result = chain.invoke({
    "question": "What is independent model validation?"
})

print(result.content)