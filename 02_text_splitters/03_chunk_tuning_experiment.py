"""
03_chunk_tuning_experiment.py
-----------------------------
Concept: Chunk Size & Overlap Tuning

What it is:
An experimental script comparing how different combinations of chunk_size and chunk_overlap affect chunk counts and context boundaries.

Why we use it:
Finding the right balance between chunk size and overlap is key to RAG accuracy. Too small chunks lose context; too large chunks dilute search relevance and waste tokens.

When to use it:
Run tuning experiments whenever ingesting new types of documents to determine optimal splitting parameters.

Best Practices:
1. Benchmark retrieval accuracy using sample queries across different chunk configurations.
2. Ensure overlap is large enough to keep full sentences or thoughts intact across split boundaries.
"""

import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

print("\n📊 CHUNK TUNING EXPERIMENT\n" + "-" * 40)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(SCRIPT_DIR, "sample_texts", "long_article.txt")

# Load document safely with UTF-8 encoding
loader = TextLoader(path, encoding="utf-8")
docs = loader.load()

# Test configuration combinations
experiments = [
    {"chunk_size": 50, "overlap": 0},
    {"chunk_size": 100, "overlap": 20},
    {"chunk_size": 150, "overlap": 50},
]

for cfg in experiments:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["overlap"],
    )
    chunks = splitter.split_documents(docs)
    print(f"\n🧪 Chunk Size: {cfg['chunk_size']} | Overlap: {cfg['overlap']}")
    print(f"➡️ Produced {len(chunks)} chunks")
    print(f"Example Chunk:\n{chunks[0].page_content}\n")

print("""
----------------------------------------
📘 Key Takeaways:
1. Larger chunk_size -> fewer, longer text segments.
2. Overlap prevents missing context across document splits.
3. Choose parameters based on content complexity and model context windows.
""")

