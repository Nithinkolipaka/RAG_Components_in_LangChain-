"""
03_faiss_vs_chroma_comparison.py
--------------------------------
Concept: Vector Store Comparison (FAISS vs. Chroma)

What it is:
A comparison script evaluating FAISS and Chroma vector stores side by side.

Why we use it:
Different vector stores serve different use cases: FAISS is designed for ultra-fast, in-memory vector search, while Chroma emphasizes persistent storage and easy metadata management.

When to use it:
Use this reference to decide whether your application requires light in-memory vector indexing (FAISS) or local disk persistence (Chroma).

Best Practices:
1. Use FAISS for rapid testing, prototyping, or massive vector operations where speed is critical.
2. Use Chroma when you need persistent document storage across application restarts without managing external database clusters.
"""

import os
from utils.embedding_utils import get_embedding_model
from langchain_community.vectorstores import FAISS, Chroma
from langchain_core.documents import Document

print("\nFAISS VS CHROMA COMPARISON\n" + "-" * 40)

docs = [
    Document(page_content="LangChain supports multiple vector stores."),
    Document(page_content="FAISS is optimized for fast in-memory search."),
    Document(page_content="Chroma supports persistent local databases."),
]

embedding_model = get_embedding_model("local")

# Set dynamic persistent directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
chroma_dir = os.path.join(SCRIPT_DIR, "chroma_compare")

# Create both vector stores
faiss_store = FAISS.from_documents(docs, embedding_model)
chroma_store = Chroma.from_documents(
    docs,
    embedding_model,
    persist_directory=chroma_dir
)

query = "Which vector store is best?"
print("\nQuery:", query)

faiss_results = faiss_store.similarity_search(query, k=1)
chroma_results = chroma_store.similarity_search(query, k=1)

print("\nFAISS Result:", faiss_results[0].page_content)
print("Chroma Result:", chroma_results[0].page_content)

print("""
----------------------------------------
Key Takeaways:
- FAISS -> Fast, in-memory similarity search, ideal for quick experiments.
- Chroma -> Persistent local database, ideal for long-term document storage.
- Both integrate seamlessly into LangChain retrievers.
""")

