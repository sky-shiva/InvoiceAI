"""Enterprise banking visual styling and shared helpers for Streamlit."""

from __future__ import annotations

import fitz
import streamlit as st


BANKING_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .bank-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1B365D 100%);
        color: #FFFFFF;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
        border-left: 6px solid #C8A951;
    }
    .bank-banner h2 {
        margin: 0;
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: 0.2px;
    }
    .bank-banner p {
        margin: 0.25rem 0 0 0;
        color: #DCE6F2;
        font-size: 0.9rem;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .state-AUTO_APPROVE { background: #DCFCE7; color: #166534; }
    .state-NEEDS_REVIEW { background: #FEF9C3; color: #854D0E; }
    .state-HOLD { background: #FFEDD5; color: #9A3412; }
    .state-REJECT { background: #FEE2E2; color: #991B1B; }
</style>
"""


def inject_styles() -> None:
    st.markdown(BANKING_CSS, unsafe_allow_html=True)


def render_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="bank-banner">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def state_badge(state: str) -> str:
    safe = state or "NEEDS_REVIEW"
    return f'<span class="status-pill state-{safe}">{safe}</span>'


def show_pdf_preview(pdf_bytes: bytes) -> None:
    """Convert PDF pages into images using PyMuPDF (preserved from original app.py)."""
    doc = None
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        if doc.is_encrypted:
            st.error("This PDF is password-protected.")
            return
        if len(doc) == 0:
            st.error("The PDF contains no pages.")
            return
        st.caption(f"Total pages: {len(doc)}")
        for page_number, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            st.image(
                pix.tobytes("png"),
                caption=f"Page {page_number + 1}",
                use_container_width=True,
            )
    except Exception as exc:  # noqa: BLE001
        st.error(f"PDF preview failed: {exc}")
    finally:
        if doc is not None:
            doc.close()
