"""
02_token_splitter.py
--------------------
Concept: TokenTextSplitter (Text Splitting)

What it is:
TokenTextSplitter splits documents based on token counts rather than raw character counts.

Why we use it:
LLMs (like OpenAI GPT or Gemini) process text and enforce strict limits measured in tokens, not characters. Splitting by tokens guarantees that chunks will strictly fit into exact LLM context window budgets.

When to use it:
Use TokenTextSplitter when preparing text for API models with strict token constraints or when precise token count control is required for cost optimization.

Best Practices:
1. Set token limits below the model's maximum limit to leave room for user prompts and model responses.
2. Maintain a small token overlap (e.g. 10-20% of chunk token size) to prevent losing context across chunk splits.
"""

import os
from langchain_text_splitters import TokenTextSplitter
from langchain_community.document_loaders import TextLoader

# ==========================================
# 1. Load Document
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

# ==========================================
# 2. Token Splitter
# ==========================================
splitter = TokenTextSplitter(
    chunk_size=20,  # Max tokens per chunk
    chunk_overlap=5,  # Overlapping tokens between chunks
)

chunks = splitter.split_documents(docs)

# ==========================================
# 3. Display Results
# ==========================================
print("\n--- TOKEN TEXT SPLITTER DEMO ---\n" + "-" * 40)
for i, chunk in enumerate(chunks, 1):
    print(f"Chunk {i}:\n{repr(chunk.page_content)}\n")

print(f"Created {len(chunks)} token-based chunks.\n")

print("""
----------------------------------------
Key Takeaways:
1. TokenTextSplitter measures text in tokens instead of characters.
2. Perfect for staying strictly within LLM token limits and budgeting API costs.
3. Overlap ensures essential context isn't lost at chunk boundaries.
""")

