# Rag-implemented-Smart-financial-Copilot

# 📈 The Smart Investor's Earnings Copilot

An enterprise-grade **Retrieval-Augmented Generation (RAG)** pipeline designed to process quarterly earnings call transcripts, SEC filings (10-K, 10-Q), and financial reports to deliver accurate, source-cited investment insights.

---

## 🌟 Features

* **Financial Document Parsing:** Efficiently processes unstructured PDFs and text-based SEC filings while preserving numerical context.
* **Smart Chunking:** Utilizes section-aware recursive text splitting to maintain table and paragraph structure.
* **Persistent Vector Indexing:** Employs ChromaDB to cache embeddings locally, eliminating unnecessary re-indexing.
* **Fact-Grounded Financial QA:** Configured with zero-temperature prompting to minimize hallucinations and strictly enforce source context constraints.
* **Source Attribution:** Logs file source names and page references alongside generated answers for complete auditability.

---

## 🏗️ Tech Stack

* **Framework:** LangChain
* **Vector Store:** ChromaDB
* **Embeddings:** OpenAI `text-embedding-3-small`
* **LLM:** OpenAI `gpt-4o-mini`
* **Frontend:** Streamlit
* **Language:** Python 3.10+

---
Sample Queries
"What were the key drivers of revenue growth this quarter?"

"What management guidance was given for the upcoming fiscal year?"

"Summarize the primary risk factors mentioned regarding supply chain disruption."

"What was the year-over-year change in operating margin?"
## 📁 Repository Structure

```text
.
├── data/                  # Directory for financial PDFs, transcripts, and local vector store
│   └── chroma_db/         # Generated ChromaDB persistence files
├── main.py                # Core RAG pipeline & CLI entry point
├── app.py                 # Streamlit web interface
├── make_test_pdf.py       # Mock financial PDF generator for testing
├── .env.example           # Environment variable template
├── .gitignore             # Git ignore file
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation

