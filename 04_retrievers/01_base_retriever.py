"""
01_base_retriever.py
--------------------
Concept: VectorStoreRetriever (Base Retriever)

What it is:
A VectorStoreRetriever wraps a vector database (like FAISS or Chroma) into a standard retrieval interface (`as_retriever()`) that accepts query strings and returns relevant documents.

Why we use it:
It provides a uniform interface to search any underlying vector store, allowing seamless integration with LangChain chains and agents.

When to use it:
Use VectorStoreRetriever as the foundational retrieval component in standard RAG pipelines.

Best Practices:
1. Tune retrieval parameters like `k` (number of top results) based on application context windows.
2. Use similarity thresholds (`search_type="similarity_score_threshold"`) if filtering out low-relevance results is needed.
"""

import os
import warnings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from utils.embedding_utils import get_embedding_model

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("\nBASE RETRIEVER DEMO (FAISS)\n" + "-" * 40)

# 1. Create sample documents
docs = [
    Document(page_content="LangChain is a framework for building applications using LLMs."),
    Document(page_content="FAISS is a library for efficient similarity search developed by Meta."),
    Document(page_content="Vector databases like FAISS and Chroma are used to store text embeddings."),
    Document(page_content="Retrievers help find the most relevant information from a knowledge base."),
    Document(page_content="OpenAI provides APIs for embeddings, chat models, and completions."),
]

# 2. Create embedding model
embedding_model = get_embedding_model("local")

# 3. Build FAISS vector store
vectorstore = FAISS.from_documents(docs, embedding_model)
print("FAISS index built successfully.")

# 4. Initialize Base Retriever from vector store
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# 5. Execute query search
query = "How does FAISS help in retrieval?"
results = retriever.invoke(query)

print(f"\nQuery: {query}")
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")

print("""
----------------------------------------
Key Takeaways:
1. BaseRetriever standardizes searching vector databases across LangChain.
2. Serves as the basic building block for advanced query expansion or compression.
3. `search_kwargs` controls how many top results (k) are returned.
""")

