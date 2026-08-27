"""
04_load_web_unstructured.py
----------------------------
Concept: UnstructuredURLLoader (Data Ingestion)

What it is:
UnstructuredURLLoader fetches and parses web pages directly from target URLs using the Unstructured library.

Why we use it:
It automatically extracts readable text from web pages, handling complex HTML layouts without requiring custom scraping scripts.

When to use it:
Use UnstructuredURLLoader when you need to ingest live website pages or online document URL lists into your RAG pipeline.

Best Practices:
1. Provide a clean list of URLs to process efficiently.
2. Monitor network calls and handle potential HTTP timeouts or request errors gracefully.
"""

from langchain_community.document_loaders import UnstructuredURLLoader

print("\n🌐 UNSTRUCTURED WEB LOADER DEMO\n" + "-" * 40)

# Target URLs to load
urls = [
    "https://scikit-learn.org/stable/",
    "https://www.langchain.com/"
]

# Fetch and load URL content
loader = UnstructuredURLLoader(urls=urls)
docs = loader.load()

# Display summary
print(f"Loaded {len(docs)} document(s) across {len(urls)} URLs.")
print(f"\nSample Extract:\n{docs[0].page_content[:500]}...\n")