"""
03_contextual_retriever.py
--------------------------
Concept: ContextualCompressionRetriever (Context Filtering & Compression)

What it is:
ContextualCompressionRetriever uses a compressor (e.g. LLM filter or ranker) to evaluate fetched documents and compress or strip out irrelevant text before passing context to the main LLM.

Why we use it:
Vector search often returns entire document chunks that contain a mix of relevant and irrelevant sentences. Filtering text dynamically reduces prompt size and eliminates noisy context.

When to use it:
Use ContextualCompressionRetriever when document chunks are large, multi-topic, or contain distracting extra information.

Best Practices:
1. Combine with a lightweight compressor or cross-encoder to balance speed and filtering accuracy.
2. Monitor prompt token savings versus compression LLM execution time.
"""

import os
import warnings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainFilter
from langchain_core.documents import Document
from utils.embedding_utils import get_embedding_model
from llm_factory import get_llm

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("\nCONTEXTUAL COMPRESSION RETRIEVER DEMO\n" + "-" * 40)

load_dotenv()

# 1. Sample documents
docs = [
    Document(page_content="LangChain is a framework for building applications powered by LLMs like GPT-4."),
    Document(page_content="LangChain includes retrievers, memory, and chains for modular AI app development."),
    Document(page_content="FAISS and Chroma are popular vector databases used for semantic search."),
    Document(page_content="Retrievers fetch relevant chunks of information to answer a query."),
    Document(page_content="In RAG, the retriever brings in context which the LLM uses to generate grounded answers."),
    Document(page_content="OpenAI’s GPT models can summarize, filter, and rank text based on relevance."),
]

# 2. Embeddings & FAISS Vector Store
embedding_model = get_embedding_model("local")
vectorstore = FAISS.from_documents(docs, embedding_model)
print("FAISS store built successfully.")

# 3. Base Retriever
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. Contextual Compression Retriever with LLM Factory
llm = get_llm()
if not llm:
    print("Skipping ContextualCompression execution: LLM not configured in config.json")
else:
    compressor = LLMChainFilter.from_llm(llm)
    contextual_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )

    # 5. Run Query
    query = "What are retrievers used for in LangChain?"
    print(f"\nQuery: {query}\n")

    compressed_docs = contextual_retriever.invoke(query)

    print("Filtered & Compressed Contexts:")
    for i, doc in enumerate(compressed_docs, 1):
        print(f"{i}. {doc.page_content}")

print("""
----------------------------------------
Key Takeaways:
1. Filters and condenses retrieved documents so only directly relevant sentences remain.
2. Keeps LLM prompts concise and focused on high-quality context.
3. Pros: Prevents context dilution and improves answer quality.
4. Cons: Adds extra processing overhead for compression filtering.
""")