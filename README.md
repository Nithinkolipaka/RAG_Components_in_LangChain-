# RAG Components in LangChain

Welcome to the **RAG Components in LangChain** repository! This project serves as a clear, hands-on guide for understanding and building **Retrieval-Augmented Generation (RAG)** systems using LangChain.

---

## 🛠️ Overview of RAG Pipeline Modules

This repository is organized into 4 main modular steps representing the end-to-end RAG workflow:

```
┌─────────────────┐      ┌────────────────────┐      ┌─────────────────┐      ┌──────────────────┐
│  Data Ingestion │ ───► │   Text Splitting   │ ───► │  Vector Stores  │ ───► │    Retrievers    │
│  (TXT, PDF, Web)│      │(Recursive, Token)  │      │ (FAISS, Chroma) │      │(Base, MultiQuery)│
└─────────────────┘      └────────────────────┘      └─────────────────┘      └──────────────────┘
```

---

### 1️⃣ Data Ingestion (`01_data_ingestion/`)
Document loaders load raw unstructured content into standardized LangChain `Document` objects.
* **`TextLoader` (`01_load_txt.py`)**: Loads plain text (`.txt`) files.
* **`PyPDFLoader` (`02_load_pdf.py`)**: Reads page-by-page content from PDF documents.
* **`BSHTMLLoader` (`03_load_web_bs4.py`)**: Parses downloaded HTML using BeautifulSoup to strip formatting noise.
* **`UnstructuredURLLoader` (`04_load_web_unstructured.py`)**: Ingests content directly from target website URLs.

---

### 2️⃣ Text Splitters (`02_text_splitters/`)
Splitting long texts into chunks is crucial so that documents fit into LLM context windows while preserving semantic continuity.
* **`RecursiveCharacterTextSplitter` (`01_recursive_splitter.py`)**: Recommended default splitter that breaks text cleanly on paragraph and sentence boundaries.
* **`TokenTextSplitter` (`02_token_splitter.py`)**: Splits documents based on exact LLM token counts (ideal for budgeting OpenAI / Gemini context limits).
* **Chunk Tuning Experiment (`03_chunk_tuning_experiment.py`)**: Demonstrates how chunk size and overlap affect document splitting performance.

---

### 3️⃣ Vector Stores (`03_vectorstores/`)
Vector stores store document embeddings and enable high-speed similarity search for incoming user questions.
* **`FAISS` (`01_faiss_basic.py`)**: Ultra-fast, in-memory vector database built by Meta. Ideal for local prototypes and CPU/GPU performance.
* **`Chroma` (`02_chroma_basic.py`)**: Developer-friendly open-source vector database supporting disk persistence out-of-the-box.
* **Comparison Script (`03_faiss_vs_chroma_comparison.py`)**: Side-by-side comparison of FAISS vs. Chroma.

---

### 4️⃣ Retrievers (`04_retrievers/`)
Retrievers fetch relevant context chunks from vector stores when given a user query.
* **`VectorStoreRetriever` (`01_base_retriever.py`)**: Standard vector retriever that fetches top-$k$ similar text chunks.
* **`MultiQueryRetriever` (`02_multiquery_retriever.py`)**: Uses an LLM to rephrase a question from multiple angles to increase retrieval recall.
* **`ContextualCompressionRetriever` (`03_contextual_retriever.py`)**: Dynamically filters and compresses context chunks so only query-relevant text is passed to the LLM.

---

## ⚡ Quick Start

### 1. Environment Setup
Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys
Create a `.env` file in the root directory (do not commit this file):
```env
OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. Model Configuration
Configure your active provider in `config.json`:
```json
{
  "provider": "openai",
  "openai": {
    "model": "gpt-3.5-turbo",
    "temperature": 0.7
  }
}
```

---

## 💡 Best Practices Summary

| RAG Component | Key Best Practice |
|---|---|
| **Data Loaders** | Use UTF-8 encoding and dynamic file path resolution relative to script location. |
| **Text Splitters** | Maintain a 10-20% chunk overlap to prevent losing context across split boundaries. |
| **Vector Stores** | Save index files locally (`save_local()` or `persist_directory`) to avoid re-embedding. |
| **Retrievers** | Combine basic vector retrieval with Query Rewriting or Context Compression for higher accuracy. |

---

## 📄 Documentation

A generated Word Document guide (`RAG_Components_Guide.docx`) is available in the root directory containing beginner-friendly explanations, use cases, and best practices for every component.