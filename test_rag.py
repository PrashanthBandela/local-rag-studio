import os

from llama_index.core import VectorStoreIndex, Settings, Document
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding


# Ollama connection
# Local Windows: http://localhost:11434
# Docker:         http://ollama:11434
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")


# LLM
Settings.llm = Ollama(
    model="qwen2.5:latest",
    base_url=OLLAMA_URL,
    request_timeout=120,
)


# Embedding model
Settings.embed_model = OllamaEmbedding(
    model_name="nomic-embed-text:latest",
    base_url=OLLAMA_URL,
)


# Sample documents
documents = [
    Document(text="Ollama runs local large language models."),
    Document(text="LlamaIndex helps build RAG applications."),
]


# Create vector index
print("Creating RAG index...")
index = VectorStoreIndex.from_documents(documents)

print("RAG index created.")


# Create query engine
query_engine = index.as_query_engine()


# Ask question
print("Sending question to Qwen 2.5...")

response = query_engine.query(
    "What is LlamaIndex used for?"
)


# Display response
print("\nAnswer:")
print(response)