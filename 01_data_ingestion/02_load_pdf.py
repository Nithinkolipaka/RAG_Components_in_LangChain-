"""
02_load_pdf.py
----------------
Concept: PyPDFLoader (Data Ingestion)

What it is:
PyPDFLoader is a document loader in LangChain that reads PDF files and extracts text page by page.

Why we use it:
PDFs are a very common document format. PyPDFLoader extracts text while preserving page number metadata for easy citations.

When to use it:
Use PyPDFLoader when ingesting reports, papers, manuals, or any text-based PDF documents.

Best Practices:
1. Ensure the PDF contains extractable text (not scanned images without OCR).
2. Use page metadata to pinpoint source page numbers during query answering.
"""

import os
from langchain_community.document_loaders import PyPDFLoader

# Build dynamic file path relative to this script location
current_dir = os.path.dirname(os.path.abspath(__file__))
pdf_path = os.path.join(current_dir, "sample_docs", "sample2.pdf")

if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

# Load PDF content
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# Display results
print("Number of documents loaded:", len(documents))
print("\nFirst document content:\n", documents[0].page_content)
print("\nFirst document metadata:\n", documents[0].metadata)