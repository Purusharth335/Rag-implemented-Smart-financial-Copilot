import fitz  # PyMuPDF
import json
import os
from typing import List, Dict, Any
from flashrank import Ranker, RerankRequest
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import numpy as np

print("Initializing local AI models on CPU... (This takes a few seconds)")

# 1. Load Local Free Embedding Model (Approx 100MB)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Load Local Free Reranker (Nano footprint)
ranker = Ranker()

# 3. Load Local Free Text Generator (Microsoft Phi-3, Approx 3.8B parameters)
# This will safely download on your first execution and save to your disk cache.
local_llm = pipeline(
    "text-generation", 
    model="microsoft/Phi-3-mini-4k-instruct", 
    model_kwargs={"torch_dtype": "auto"},
    max_new_tokens=300
)

# =====================================================================
# PHASE 1 & 2: INGESTION, STRUCTURAL PARSING, & SCHEMA DESIGN
# =====================================================================

def get_embedding(text: str) -> List[float]:
    """Generates text vector embeddings locally on your CPU for free."""
    embedding = embedding_model.encode(text)
    return embedding.tolist()


def extract_and_segment_pdf(pdf_path: str, ticker: str, period: str) -> List[Dict[Any, Any]]:
    """Parses document spatial layout, separating text from table frames."""
    doc = fitz.open(pdf_path)
    processed_chunks = []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        tabs = page.find_tables()
        table_bboxes = []
        
        # Parse spreadsheet patterns to markdown
        for idx, tab in enumerate(tabs):
            table_bboxes.append(tab.bbox)
            raw_matrix = tab.extract()
            if raw_matrix and len(raw_matrix) > 1:
                headers = [str(h) if h else "" for h in raw_matrix[0]]
                markdown_rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                for row in raw_matrix[1:]:
                    cells = [str(c) if c else "" for c in row]
                    markdown_rows.append("| " + " | ".join(cells) + " |")
                
                processed_chunks.append({
                    "id": f"{ticker}_{period}_p{page_num}_tab_{idx}",
                    "content": "\n".join(markdown_rows),
                    "metadata": {"ticker": ticker, "period": period, "chunk_type": "table", "page_number": page_num + 1, "bbox": list(tab.bbox)}
                })
        
        # Extract surrounding prose strings
        text_blocks = page.get_text("blocks")
        for b_idx, block in enumerate(text_blocks):
            x0, y0, x1, y1, text, block_no, block_type = block
            is_inside_table = any(x0 >= t[0] and y0 >= t[1] and x1 <= t[2] and y1 <= t[3] for t in table_bboxes)
            cleaned_text = text.strip()
            if cleaned_text and not is_inside_table:
                processed_chunks.append({
                    "id": f"{ticker}_{period}_p{page_num}_txt_{b_idx}",
                    "content": cleaned_text,
                    "metadata": {"ticker": ticker, "period": period, "chunk_type": "text", "page_number": page_num + 1, "bbox": [x0, y0, x1, y1]}
                })
    return processed_chunks


# =====================================================================
# PHASE 3: VECTOR COMPUTATION & STORAGE LAYER
# =====================================================================

class MockFinancialVectorDB:
    """In-memory indexing store utilizing local embedding calculations."""
    def __init__(self):
        self.storage = []
        
    def insert(self, chunks: List[Dict[str, Any]]):
        for chunk in chunks:
            chunk["vector"] = get_embedding(chunk["content"])
            self.storage.append(chunk)
            
    def query_with_metadata_filter(self, query: str, ticker: str, period: str, top_k: int = 10) -> List[Dict[str, Any]]:
        query_vector = get_embedding(query)
        filtered_pool = [item for item in self.storage if item["metadata"]["ticker"] == ticker and item["metadata"]["period"] == period]
        
        scored_chunks = []
        for item in filtered_pool:
            v1, v2 = np.array(query_vector), np.array(item["vector"])
            similarity = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            scored_chunks.append({"id": item["id"], "content": item["content"], "metadata": item["metadata"], "score": float(similarity)})
            
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        return scored_chunks[:top_k]


# =====================================================================
# PHASE 4: HYBRID RERANKING & LOCAL FINANCIAL GENERATION
# =====================================================================

def execute_reranked_financial_rag(db: MockFinancialVectorDB, query: str, ticker: str, period: str) -> str:
    """Performs vector retrieval, local cross-encoder reranking, and local text inference processing."""
    
    # 1. Retrieve the candidate pool using vector similarity matching
    raw_hits = db.query_with_metadata_filter(query, ticker=ticker, period=period, top_k=12)
    if not raw_hits:
        return "No relevant context found in database indices."
        
    # 2. Package passages and run through the FlashRank cross-encoder reranking layers
    passages = [
        {
            "id": item["id"], 
            "text": f"Type: {item['metadata']['chunk_type']} | Page: {item['metadata']['page_number']} \n Content: {item['content']}"
        } 
        for item in raw_hits
    ]
    
    reranked_results = ranker.rerank(RerankRequest(query=query, passages=passages))
    
    # Compress hits down to the top 4 absolute highest-signal structural context strings
    compiled_context_string = "\n\n---\n\n".join([c["text"] for c in reranked_results[:4]])
    
    # 3. Format structural prompt matching Phi-3 instruction tokens
    full_prompt = f"<|system|>\nYou are a Senior Financial Analyst. Answer the user inquiry strictly using the context blocks. Explicitly outline any mathematical calculation steps before outputting numbers. Include source page numbers cleanly.\nContext:\n{compiled_context_string}<|end|>\n<|user|>\n{query}<|end|>\n<|assistant|>"
    
    # Process inference safely locally on CPU
    outputs = local_llm(full_prompt, temperature=0.0)
    generated_text = outputs[0]["generated_text"]
    
    # Extract only the response block cleanly
    return generated_text.split("<|assistant|>")[-1].strip()

# =====================================================================
# 🚀 EXECUTION PIPELINE RUNNER
# =====================================================================

if __name__ == "__main__":
    vector_db = MockFinancialVectorDB()
    sample_pdf = "real_test_report.pdf"
    
    if os.path.exists(sample_pdf):
        print("Parsing document layouts & extracting financial matrices...")
        structured_chunks = extract_and_segment_pdf(sample_pdf, ticker="NVDA", period="2026_Q1")
        
        print(f"Generating embeddings and parsing into database indexing layers ({len(structured_chunks)} chunks)...")
        vector_db.insert(structured_chunks)
        
        user_query = "What was the total revenue recorded, and what calculation demonstrates the growth margin?"
        print(f"\nExecuting Production RAG Loop for Query: '{user_query}'")
        analysis_output = execute_reranked_financial_rag(vector_db, query=user_query, ticker="NVDA", period="2026_Q1")
        
        print("\n================== ANALYTICAL OUTPUT REPORT ==================")
        print(analysis_output)
    else:
        print(f"To run the execution pipeline, place a financial report at '{os.path.abspath(sample_pdf)}' to simulate the engine.")