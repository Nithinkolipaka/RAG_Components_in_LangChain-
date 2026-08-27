"""
02_multiquery_retriever.py
--------------------------
Concept: MultiQueryRetriever (Query Transformation)

What it is:
MultiQueryRetriever uses an LLM to generate multiple variations of a user's single query, executes searches for all variations, and combines the unique results.

Why we use it:
Users often phrase questions in ways that differ from how information is written in knowledge documents. Generating alternative queries overcomes wording differences and retrieves fuller context.

When to use it:
Use MultiQueryRetriever when search accuracy and recall are critical and user input questions are varied or ambiguous.

Best Practices:
1. Use an efficient, fast LLM for query generation to minimize latency.
2. Combine with vector store deduplication to ensure unique documents are returned.
"""

import os
import warnings
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import Document
from utils.embedding_utils import get_embedding_model
from llm_factory import get_llm

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("\nMULTI-QUERY RETRIEVER DEMO\n" + "-" * 40)

load_dotenv()

# 1. Sample documents
docs = [
    Document(page_content="LangChain helps developers build powerful LLM apps."),
    Document(page_content="Retrievers in LangChain fetch relevant data chunks."),
    Document(page_content="FAISS is a local vector store for semantic search."),
    Document(page_content="OpenAI provides APIs for text embeddings and chat models."),
    Document(page_content="Chroma and FAISS are both vector databases used in RAG pipelines."),
]

# 2. Embedding model & FAISS Vector Store
embedding_model = get_embedding_model("local")
vectorstore = FAISS.from_documents(docs, embedding_model)
print("FAISS index built successfully.")

# 3. Base Retriever
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 4. MultiQueryRetriever with LLM Factory
llm = get_llm()
if not llm:
    print("Skipping MultiQuery execution: LLM not configured in config.json")
else:
    multiquery_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )

    # 5. Run Query
    query = "How does LangChain retrieve relevant data?"
    print(f"\nMain Query: {query}")

    unique_docs = multiquery_retriever.invoke(query)

    print("\nRetrieved Documents:")
    for i, doc in enumerate(unique_docs, 1):
        print(f"{i}. {doc.page_content}")

print("""
----------------------------------------
Key Takeaways:
1. Automatically rephrases user queries into multiple perspectives.
2. Improves retrieval recall by bridging user vocabulary and document wording.
3. Pros: Reduces missed data due to phrasing differences.
4. Cons: Slightly higher latency due to LLM query generation step.
""")

