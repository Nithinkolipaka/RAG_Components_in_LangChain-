"""
01_recursive_splitter.py
------------------------
Concept: RecursiveCharacterTextSplitter (Text Splitting)

What it is:
RecursiveCharacterTextSplitter splits documents into smaller chunks by trying separators (like paragraph breaks "\n\n", line breaks "\n", spaces " ", or empty string "") in order.

Why we use it:
It preserves natural text boundaries (paragraphs, sentences) as much as possible, keeping related text together so semantic meaning is maintained.

When to use it:
This is the recommended default splitter for almost all general-purpose text documents, articles, essays, and PDF content in RAG pipelines.

Best Practices:
1. Choose a chunk_size (e.g. 500-1000 characters) that fits your embedding model and retrieval needs.
2. Include chunk_overlap (10-20% of chunk_size) so context across boundaries isn't lost.
"""

import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# ==========================================
# 1. Load document
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(SCRIPT_DIR, "sample_texts", "long_article.txt")

if not os.path.exists(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(
            "LangChain is a framework for developing applications powered by large language models. "
            "It provides modules to handle prompt templates, chains, agents, and memory. "
            "When building RAG pipelines, it’s important to chunk long documents so they fit "
            "within model context limits while preserving meaning and coherence."
        )

loader = TextLoader(path, encoding="utf-8")
docs = loader.load()
print(f"\nLoaded {len(docs)} document(s).")

# ==========================================
# 2. Split using RecursiveCharacterTextSplitter
# ==========================================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,    # Maximum characters per chunk
    chunk_overlap=20,  # Overlapping characters between consecutive chunks
)

chunks = splitter.split_documents(docs)

# ==========================================
# 3. Display Results
# ==========================================
print("\n--- RecursiveCharacterTextSplitter Demo ---\n" + "-" * 40)
for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}: {repr(chunk.page_content)}\n")

print(f"Created {len(chunks)} chunks.\n")

print("""
----------------------------------------
Key Takeaways:
1. Keeps paragraphs and sentences intact wherever possible.
2. Overlap preserves context between boundary sentences.
3. Default recommended splitter for general RAG applications.
""")

