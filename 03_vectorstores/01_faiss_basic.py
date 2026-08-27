"""
01_faiss_basic.py
-----------------
Concept: FAISS Vector Store (Facebook AI Similarity Search)

What it is:
FAISS is an extremely fast vector database developed by Meta for high-performance similarity search on text embeddings.

Why we use it:
FAISS provides rapid vector indexing in-memory and supports saving the index to disk. It enables fast nearest-neighbor search to quickly locate relevant text chunks for RAG queries.

When to use it:
Use FAISS when building local prototypes, high-performance CPU/GPU vector search benchmarks, or standalone applications where an external database service isn't required.

Best Practices:
1. Save indexes to local disk using `save_local()` for persistent reuse without regenerating embeddings every run.
2. Enable `allow_dangerous_deserialization=True` only when loading FAISS index files from trusted local sources.
"""

import os
import warnings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from utils.embedding_utils import get_embedding_model

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("\nFAISS VECTOR STORE DEMO\n" + "-" * 40)


# 1. Create sample documents
docs = [
    Document(page_content="LangChain is a framework for building LLM-powered apps."),
    Document(page_content="FAISS is a vector database developed by Meta for fast similarity search."),
    Document(page_content="Chroma is a lightweight vector database used in LangChain demos."),
]

# 2. Create embedding model
embedding_model = get_embedding_model("local")

# 3. Create FAISS vector store in memory
vectorstore = FAISS.from_documents(docs, embedding_model)
print("FAISS store created successfully.")

# 4. Run a similarity search query
query = "What is LangChain used for?"
results = vectorstore.similarity_search(query, k=2)

print("\nQuery:", query)
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")

# 5. Save & Reload index to/from disk
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
index_path = os.path.join(SCRIPT_DIR, "faiss_index")

vectorstore.save_local(index_path)
print("\nSaved FAISS index to disk at:", index_path)

reloaded_store = FAISS.load_local(
    index_path, embedding_model, allow_dangerous_deserialization=True
)
print("Reloaded FAISS index successfully.")

# 6. Validate reloaded store query
res2 = reloaded_store.similarity_search("vector database")
print("\nRequery after reload:")
for doc in res2:
    print("->", doc.page_content)

print("""
----------------------------------------
Key Takeaways:
1. FAISS provides high-performance vector similarity search.
2. Supports local disk save and load for fast restart.
3. Great for local RAG prototypes and fast in-memory indexing.
""")