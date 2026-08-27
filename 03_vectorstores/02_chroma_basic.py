"""
02_chroma_basic.py
------------------
Concept: Chroma Vector Store (Persistent Vector Database)

What it is:
Chroma is an open-source, developer-friendly vector database designed for AI applications and embedding management.

Why we use it:
Chroma provides out-of-the-box persistent storage for text embeddings and document metadata, enabling long-term search without rebuilds.

When to use it:
Use Chroma for local desktop tools, serverless deployments, or production RAG applications requiring lightweight, embedded database persistence.

Best Practices:
1. Specify an explicit `persist_directory` to store embedded vectors on disk.
2. Reuse the same embedding function when reloading the persisted database.
"""

import os
import warnings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from utils.embedding_utils import get_embedding_model

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("\nCHROMA VECTOR STORE DEMO\n" + "-" * 40)

# 1. Create sample documents
docs = [
    Document(page_content="Python is a great language for AI and data science."),
    Document(page_content="Chroma is an open-source vector database."),
    Document(page_content="Embeddings capture the meaning of text in vector form."),
]

# 2. Create embedding model
print("Loading embedding model...")
embedding_model = get_embedding_model("local")
print("Embedding model ready.")

# 3. Initialize Chroma Store with local persistence
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
persist_dir = os.path.join(SCRIPT_DIR, "chroma_db")
os.makedirs(persist_dir, exist_ok=True)

print(f"Creating Chroma store at: {persist_dir}")
vectorstore = Chroma.from_documents(
    docs,
    embedding_model,
    persist_directory=persist_dir
)
print("Chroma store created and persisted.")

# 4. Query the store
query = "What is Chroma?"
print(f"\nQuery: {query}")
results = vectorstore.similarity_search(query, k=2)
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")

# 5. Validate persistence by reloading from disk
print("\nReloading Chroma store to test persistence...")
reloaded_store = Chroma(
    persist_directory=persist_dir,
    embedding_function=embedding_model
)
res2 = reloaded_store.similarity_search("AI language")
for doc in res2:
    print("->", doc.page_content)

print("""
----------------------------------------
Key Takeaways:
1. Chroma provides persistent local database storage for vectors.
2. Perfect for local and small-to-medium RAG systems.
3. Integrates natively with LangChain retrievers.
""")