import streamlit as st
import fitz  # PyMuPDF
import io
from pathlib import Path

# Page config
st.set_page_config(
    page_title="INvoice ai - PDF Extractor",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for clean look
st.markdown("""
<style>
    .main > div { padding-top: 1rem; }
    .stButton > button { width: 100%; }
    .extracted-text {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        max-height: 600px;
        overflow-y: auto;
        font-family: 'Monospace', monospace;
        font-size: 14px;
        line-height: 1.6;
        white-space: pre-wrap;
    }
    .metric-card {
        background: white;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def extract_pdf_fast(pdf_bytes: bytes) -> dict:
    """Fast PDF extraction using PyMuPDF - returns text, tables, and metadata."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    result = {
        "pages": [],
        "full_text": "",
        "page_count": len(doc),
        "metadata": doc.metadata or {},
    }

    full_text_parts = []

    for page_num, page in enumerate(doc):
        # Extract text with layout preservation
        text = page.get_text("text", sort=True)

        # Also try to get structured text (blocks)
        blocks = page.get_text("blocks", sort=True)
        block_texts = [b[4] for b in blocks if b[4].strip()]

        page_data = {
            "page_num": page_num + 1,
            "text": text,
            "blocks": block_texts,
            "char_count": len(text),
        }

        result["pages"].append(page_data)
        full_text_parts.append(f"=== PAGE {page_num + 1} ===\n{text}")

    result["full_text"] = "\n\n".join(full_text_parts)
    doc.close()
    return result

def extract_tables(pdf_bytes: bytes) -> list:
    """Extract tables from PDF using PyMuPDF's table finder."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    tables = []

    for page_num, page in enumerate(doc):
        tabs = page.find_tables()
        for table in tabs:
            try:
                table_data = table.extract()
                if table_data:
                    tables.append({
                        "page": page_num + 1,
                        "data": table_data,
                        "bbox": table.bbox
                    })
            except:
                pass

    doc.close()
    return tables

# Header
st.title("📄 INvoice ai - Fast PDF Extractor")
st.caption("Drop a PDF, get extracted content instantly")

# File uploader
uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    accept_multiple_files=False,
    label_visibility="collapsed"
)

if uploaded_file:
    pdf_bytes = uploaded_file.read()
    file_size = len(pdf_bytes) / 1024  # KB

    # Show file info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("File Size", f"{file_size:.1f} KB")

    # Extract with spinner
    with st.spinner("Extracting..."):
        result = extract_pdf_fast(pdf_bytes)
        tables = extract_tables(pdf_bytes)

    # Update metrics
    with col2:
        st.metric("Pages", result["page_count"])
    with col3:
        st.metric("Characters", f"{len(result['full_text']):,}")

    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Full Text", "📄 By Page", "📊 Tables", "ℹ️ Metadata"])

    with tab1:
        st.markdown(f'<div class="extracted-text">{result["full_text"]}</div>', unsafe_allow_html=True)

        # Download button
        st.download_button(
            "💾 Download as .txt",
            result["full_text"],
            file_name=f"{Path(uploaded_file.name).stem}_extracted.txt",
            mime="text/plain"
        )

    with tab2:
        for page in result["pages"]:
            with st.expander(f"Page {page['page_num']} ({page['char_count']:,} chars)", expanded=False):
                st.text_area(
                    f"Page {page['page_num']} content",
                    page["text"],
                    height=300,
                    label_visibility="collapsed",
                    key=f"page_{page['page_num']}"
                )

    with tab3:
        if tables:
            for i, table in enumerate(tables):
                st.subheader(f"Table {i+1} (Page {table['page']})")
                st.dataframe(table["data"], use_container_width=True)

                # Download table as CSV
                import pandas as pd
                df = pd.DataFrame(table["data"][1:], columns=table["data"][0] if table["data"] else [])
                csv = df.to_csv(index=False)
                st.download_button(
                    f"💾 Download Table {i+1} as CSV",
                    csv,
                    file_name=f"{Path(uploaded_file.name).stem}_table_{i+1}.csv",
                    mime="text/csv",
                    key=f"table_{i}"
                )
        else:
            st.info("No tables detected in this PDF")

    with tab4:
        st.json(result["metadata"])

else:
    # Empty state
    st.markdown("""
    <div style="text-align: center; padding: 3rem; color: #6c757d;">
        <h3>📄 Drag & drop a PDF file above</h3>
        <p>Fast extraction powered by PyMuPDF</p>
        <ul style="list-style: none; padding: 0;">
            <li>⚡ Lightning fast</li>
            <li>📝 Text with layout preservation</li>
            <li>📊 Table detection</li>
            <li>📄 Page-by-page view</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("INvoice ai - Built with Streamlit & PyMuPDF")