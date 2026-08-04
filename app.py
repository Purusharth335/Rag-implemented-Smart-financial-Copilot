import streamlit as st
import fitz  # PyMuPDF
import os
from PIL import Image
import io


from main import MockFinancialVectorDB, extract_and_segment_pdf, execute_reranked_financial_rag

# Initialize page settings to widescreen mode
st.set_page_config(layout="wide", page_title="Earnings Copilot")

# 1. Persistent State Initialization
if "db" not in st.session_state:
    st.session_state.db = MockFinancialVectorDB()
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()
if "current_page" not in st.session_state:
    st.session_state.current_page = 1
if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None

st.title(" The Smart Investor's Earnings Copilot")
st.caption("Advanced Multi-Modal Financial RAG Dashboard")

# 2. Control Bar (Top Layout Settings)
with st.expander("Setup Data Controls & File Ingestion", expanded=True):
    col_t1, col_t2, col_t3 = st.columns([1, 1, 2])
    with col_t1:
        ticker = st.text_input("Stock Ticker", value="NVDA").upper().strip()
    with col_t2:
        period = st.text_input("Fiscal Period", value="2026_Q1").strip()
    with col_t3:
        uploaded_file = st.file_uploader("Upload Financial PDF (10-K/10-Q)", type=["pdf"])

    if uploaded_file and uploaded_file.name not in st.session_state.processed_files:
        # Save temp file locally for PyMuPDF layout analysis
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        with st.spinner("Executing layout segmentation & table extraction..."):
            structured_chunks = extract_and_segment_pdf(temp_path, ticker=ticker, period=period)
            st.session_state.db.insert(structured_chunks)
            st.session_state.processed_files.add(uploaded_file.name)
            st.session_state.pdf_path = temp_path
            st.success(f"Successfully processed {len(structured_chunks)} data layers!")

# 3. Main Split-Screen Workspace Layout
left_pane, right_pane = st.columns([1, 1])

# ==========================================
# LEFT PANE: Conversational RAG Analytics
# ==========================================
with left_pane:
    st.subheader("Interactive Research Workspace")
    
    user_query = st.text_area(
        "Enter your financial analytical query:",
        placeholder="e.g., What was the total revenue recorded, and what calculation demonstrates the cloud sector growth margin?"
    )
    
    if st.button("Run Financial Analysis", type="primary"):
        if not st.session_state.pdf_path:
            st.error("Please upload a financial report first to populate the vector indices.")
        elif not user_query:
            st.warning("Please input an analytical question.")
        else:
            with st.spinner("Querying structural vector spaces & executing local cross-encoder rerank..."):
                # Run the complete custom RAG execution pipeline
                response = execute_reranked_financial_rag(
                    st.session_state.db, 
                    query=user_query, 
                    ticker=ticker, 
                    period=period
                )
                
                st.markdown("### 📋 System Analysis Report")
                st.info(response)
                
                # Check for citations to update the PDF window automatically
                # Searches for indicators like "Page X" or "Page: X" in the response text
                import re
                page_matches = re.findall(r'(?:[Pp]age\s*:?\s*)(\d+)', response)
                if page_matches:
                    target_page = int(page_matches[0])
                    st.session_state.current_page = target_page
                    st.toast(f"Synchronized viewer window to cited Source Page {target_page}!", icon="🎯")

# ==========================================
# RIGHT PANE: Dynamic Document Citation Window
# ==========================================
with right_pane:
    st.subheader("Visual Source Verification Window")
    
    if st.session_state.pdf_path:
        doc = fitz.open(st.session_state.pdf_path)
        total_pages = len(doc)
        
        # Pagination tools
        col_p1, col_p2, col_p3 = st.columns([1, 2, 1])
        with col_p1:
            if st.button("◀ Previous Page") and st.session_state.current_page > 1:
                st.session_state.current_page -= 1
        with col_p2:
            st.session_state.current_page = st.number_input(
                f"Page (1 of {total_pages})",
                min_value=1,
                max_value=total_pages,
                value=st.session_state.current_page
            )
        with col_p3:
            if st.button("Next Page ▶") and st.session_state.current_page < total_pages:
                st.session_state.current_page += 1
                
        # Render the selected page visually using PyMuPDF pixmap data
        page = doc[st.session_state.current_page - 1]
        pix = page.get_pixmap(dpi=150) # Render page images sharply
        img_data = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        
        st.image(image, use_container_width=True, caption=f"Source Document Page {st.session_state.current_page}")
    else:
        st.warning("No file active. Upload a financial filing report to initialize the visual verification window.")