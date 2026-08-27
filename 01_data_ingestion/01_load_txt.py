"""
01_load_txt.py
----------------
Concept: TextLoader (Data Ingestion)

What it is:
TextLoader is a simple document loader in LangChain that reads plain text (.txt) files.

Why we use it:
It converts plain text files into standardized LangChain Document objects containing page content and metadata.

When to use it:
Use TextLoader when your data source consists of unstructured plain text files like notes, logs, or raw text exports.

Best Practices:
1. Always specify `encoding="utf-8"` to handle special characters cleanly across different platforms.
2. Use dynamic path resolving (`os.path.dirname`) instead of hardcoding absolute local paths.
"""

import os
from langchain_community.document_loaders import TextLoader

# Build dynamic file path relative to this script location
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "sample_docs", "sample1.txt")

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Sample text file not found at: {file_path}")

# Initialize TextLoader with UTF-8 encoding
loader = TextLoader(file_path, encoding="utf-8")
documents = loader.load()

# Display results
print("Number of documents loaded:", len(documents))
print("\nFirst document content:\n", documents[0].page_content)
print("\nFirst document metadata:\n", documents[0].metadata)
