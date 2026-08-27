"""
embedding_utils.py
------------------
Concept: Embedding Model Utility

What it is:
A helper module that initializes text embedding models (OpenAI or HuggingFace SentenceTransformers).

Why we use it:
Embedding models transform plain text into numerical vectors that capture semantic meaning. Having a central utility keeps model setup clean and consistent across retriever scripts.

When to use it:
Import this utility whenever you need to convert text chunks into vector embeddings before retrieving documents.

Best Practices:
1. Use lightweight CPU-friendly models (`all-MiniLM-L6-v2`) for local testing.
2. Use production embedding models (`text-embedding-3-small`) for production RAG pipelines.
"""

import os
import warnings
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import SentenceTransformerEmbeddings

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv()

def get_embedding_model(provider: str = "local"):
    """
    Returns an embedding model instance.
    - provider="openai": Uses OpenAI text-embedding-3-small model.
    - provider="local": Uses HuggingFace SentenceTransformers (all-MiniLM-L6-v2) for offline/CPU search.
    """
    if provider == "openai":
        print("Loading OpenAI embedding model...")
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    else:
        print("Loading local lightweight embedding model (all-MiniLM-L6-v2)...")
        return SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")