import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def create_docx():
    doc = docx.Document()
    
    # Page Setup - Margins
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        
    # Styles Setup
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x2D, 0x37, 0x48) # Slate dark

    # Document Header Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_title = p_title.add_run("RAG Components & Architecture Guide")
    run_title.font.name = 'Calibri'
    run_title.font.size = Pt(26)
    run_title.font.bold = True
    run_title.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D) # Navy Blue
    
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_sub = p_sub.add_run("A Beginner-Friendly Reference for Retrieval-Augmented Generation in LangChain")
    run_sub.font.size = Pt(14)
    run_sub.font.italic = True
    run_sub.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)
    
    doc.add_paragraph() # Spacer

    # Introduction Section
    h1 = doc.add_heading("1. Introduction to RAG", level=1)
    h1.runs[0].font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
    
    p_intro = doc.add_paragraph(
        "Retrieval-Augmented Generation (RAG) is a technique that empowers Large Language Models (LLMs) "
        "by combining them with external knowledge sources. Instead of relying solely on fixed training data, "
        "a RAG pipeline retrieves relevant information from dynamic databases or documents and passes it to the LLM "
        "to generate precise, grounded answers."
    )
    p_intro.paragraph_format.line_spacing = 1.15
    p_intro.paragraph_format.space_after = Pt(12)

    # Core Components Breakdown
    components = [
        {
            "name": "TokenTextSplitter",
            "category": "Text Splitting Component",
            "description": "TokenTextSplitter breaks raw text documents into smaller chunks based on token count rather than character count.",
            "why": "LLMs evaluate context limits and API costs in tokens (words/sub-words). TokenTextSplitter ensures each text chunk fits precisely within LLM token window allowances without truncation.",
            "when": "Use TokenTextSplitter when preparing documents for API-based LLMs (like OpenAI GPT-4 or Google Gemini) with strict token boundaries.",
            "best_practices": [
                "Set chunk_size lower than maximum context window to leave room for user prompts.",
                "Use a chunk_overlap of 10-20% to prevent losing context across chunk split points.",
                "Combine with character splitters if natural sentence boundaries must be preserved."
            ]
        },
        {
            "name": "RecursiveCharacterTextSplitter",
            "category": "Text Splitting Component",
            "description": "RecursiveCharacterTextSplitter splits documents recursively using a list of natural separators (paragraph breaks \\n\\n, line breaks \\n, spaces, empty string).",
            "why": "It keeps paragraphs, sentences, and related thoughts together as much as possible, preventing broken context.",
            "when": "This is the default recommended text splitter for general unstructured documents, articles, PDFs, and essays.",
            "best_practices": [
                "Default chunk size of 500-1000 characters works well for most RAG applications.",
                "Always include overlap (100-200 characters) for context continuity across chunks."
            ]
        },
        {
            "name": "Chroma",
            "category": "Vector Store Component",
            "description": "Chroma is an open-source, developer-friendly vector database designed for managing embeddings and document metadata.",
            "why": "It provides built-in disk persistence out-of-the-box, allowing vectors to be saved locally and reloaded instantly across application runs without re-embedding.",
            "when": "Use Chroma for local desktop tools, serverless applications, or small-to-medium enterprise RAG projects requiring local persistence.",
            "best_practices": [
                "Always specify a persistent storage directory (persist_directory) when instantiating Chroma.",
                "Ensure the exact same embedding model function is supplied when reloading saved databases.",
                "Use metadata filters to speed up semantic query searches."
            ]
        },
        {
            "name": "FAISS (Facebook AI Similarity Search)",
            "category": "Vector Store Component",
            "description": "FAISS is an extremely fast, high-performance vector library built by Meta for efficient similarity search on dense text embeddings.",
            "why": "It processes vector queries in-memory with ultra-low latency and low compute overhead.",
            "when": "Use FAISS for high-speed in-memory vector search, CPU/GPU indexing benchmarks, or rapid prototyping.",
            "best_practices": [
                "Use save_local() to store FAISS index files on disk for reuse.",
                "Pass allow_dangerous_deserialization=True only when loading local, trusted index files."
            ]
        },
        {
            "name": "VectorStoreRetriever (Base Retriever)",
            "category": "Retrieval Component",
            "description": "A standard retriever wrapper that converts any vector database into a uniform interface for fetching top-k relevant documents.",
            "why": "It standardizes document search across different vector store backends and integrates seamlessly into LangChain execution chains.",
            "when": "Use VectorStoreRetriever as the foundational retrieval layer in basic RAG setups.",
            "best_practices": [
                "Tune 'k' (number of returned results) to match the desired prompt context length.",
                "Use similarity score thresholds when filtering low-confidence matches."
            ]
        },
        {
            "name": "MultiQueryRetriever",
            "category": "Query Transformation Component",
            "description": "MultiQueryRetriever uses an LLM to automatically rephrase a user's single question into multiple variations from different perspectives.",
            "why": "Users often ask questions using words different from the text stored in documents. Generating multiple rephrased queries bridges the vocabulary gap and retrieves complete context.",
            "when": "Use MultiQueryRetriever when query accuracy is critical and incoming user questions are varied or ambiguous.",
            "best_practices": [
                "Use a fast, low-cost LLM for query expansion to keep latency minimal.",
                "Deduplicate returned document chunks to avoid passing duplicate context to the LLM."
            ]
        },
        {
            "name": "ContextualCompressionRetriever",
            "category": "Context Compression Component",
            "description": "ContextualCompressionRetriever wraps a base retriever with a document compressor (e.g. LLM filter) to extract and condense only query-relevant sentences.",
            "why": "Raw document chunks often contain irrelevant filler text. Compressing documents removes noise and keeps LLM prompt context clean and focused.",
            "when": "Use ContextualCompressionRetriever when dealing with long, multi-topic document chunks or noisy document sources.",
            "best_practices": [
                "Combine with lightweight compressor models to balance speed and accuracy.",
                "Monitor prompt token savings against the additional execution time spent compressing."
            ]
        }
    ]

    h2 = doc.add_heading("2. Deep Dive: Key RAG Components", level=1)
    h2.runs[0].font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)

    for comp in components:
        h_comp = doc.add_heading(f"• {comp['name']} ({comp['category']})", level=2)
        h_comp.runs[0].font.color.rgb = RGBColor(0x2B, 0x6C, 0xB0)
        
        # Summary Box Table
        table = doc.add_table(rows=4, cols=2)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        
        # Set widths
        col_widths = [Inches(1.5), Inches(5.0)]
        
        rows_data = [
            ("What it is", comp["description"]),
            ("Why we use it", comp["why"]),
            ("When to use it", comp["when"]),
            ("Best Practices", "\n".join([f"• {bp}" for bp in comp["best_practices"]]))
        ]
        
        for idx, (label, val) in enumerate(rows_data):
            row = table.rows[idx]
            cell_lbl, cell_val = row.cells[0], row.cells[1]
            
            cell_lbl.width = col_widths[0]
            cell_val.width = col_widths[1]
            
            # Formatting label
            p_lbl = cell_lbl.paragraphs[0]
            r_lbl = p_lbl.add_run(label)
            r_lbl.font.bold = True
            r_lbl.font.size = Pt(10)
            r_lbl.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
            set_cell_background(cell_lbl, "EDF2F7")
            set_cell_margins(cell_lbl, top=80, bottom=80, left=100, right=100)
            
            # Formatting value
            p_val = cell_val.paragraphs[0]
            r_val = p_val.add_run(val)
            r_val.font.size = Pt(10)
            r_val.font.color.rgb = RGBColor(0x2D, 0x37, 0x48)
            set_cell_background(cell_val, "F7FAFC")
            set_cell_margins(cell_val, top=80, bottom=80, left=100, right=100)
            
        doc.add_paragraph() # Spacer between components

    # Best Practices Summary Table
    h_bp = doc.add_heading("3. Best Practices & Selection Matrix", level=1)
    h_bp.runs[0].font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
    
    table_matrix = doc.add_table(rows=5, cols=3)
    table_matrix.alignment = WD_TABLE_ALIGNMENT.CENTER
    
    headers = ["RAG Layer", "Recommended Choice", "Key Selection Criteria"]
    hdr_cells = table_matrix.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].paragraphs[0].add_run(h).font.bold = True
        hdr_cells[i].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_background(hdr_cells[i], "2B6CB0")
        set_cell_margins(hdr_cells[i], top=100, bottom=100, left=120, right=120)
        
    matrix_data = [
        ("Data Ingestion", "TextLoader / PyPDFLoader / BSHTMLLoader", "Match loader type directly to source file format."),
        ("Text Splitting", "RecursiveCharacterTextSplitter (General) / TokenTextSplitter (LLM Limits)", "Use Recursive for general prose; use TokenTextSplitter when strict token budgets apply."),
        ("Vector Store", "FAISS (In-Memory / Fast) vs. Chroma (Disk Persistence)", "Use FAISS for speed & benchmarking; use Chroma for local persistent storage."),
        ("Retrievers", "MultiQueryRetriever + ContextualCompression", "Use MultiQuery for question variations; use Compression to clean context.")
    ]
    
    for r_idx, (layer, rec, crit) in enumerate(matrix_data, 1):
        row_cells = table_matrix.rows[r_idx].cells
        for c_idx, val in enumerate([layer, rec, crit]):
            p = row_cells[c_idx].paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(9.5)
            bg = "FFFFFF" if r_idx % 2 != 0 else "F7FAFC"
            set_cell_background(row_cells[c_idx], bg)
            set_cell_margins(row_cells[c_idx], top=80, bottom=80, left=100, right=100)

    # Save output docx
    output_path = os.path.abspath("RAG_Components_Guide.docx")
    doc.save(output_path)
    print(f"Generated Word document successfully at: {output_path}")

if __name__ == "__main__":
    create_docx()

