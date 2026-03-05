"""Streamlit frontend for RAG Ask Your Documents."""

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from config import UPLOAD_DIR
from rag_pipeline import (
    load_and_index_documents,
    query,
    get_source_citations,
    is_indexed,
)

load_dotenv()

st.set_page_config(
    page_title="Ask Your Documents | RAG",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS - academic / M.Tech project style
st.markdown("""
<style>
    /* Import font */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Source+Sans+3:wght@400;500;600;700&display=swap');
    
    /* Main container */
    .main .block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 2rem; }
    
    /* Header block */
    .header-block {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 4px 14px rgba(30, 58, 95, 0.2);
    }
    .header-block h1 {
        font-family: 'Source Sans 3', sans-serif;
        font-size: 1.75rem;
        font-weight: 700;
        color: #fff;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-block p {
        font-family: 'Source Sans 3', sans-serif;
        color: rgba(255,255,255,0.9);
        font-size: 0.95rem;
        margin: 0.5rem 0 0 0;
        font-weight: 400;
    }
    
    /* Section cards */
    .section-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
        font-family: 'Source Sans 3', sans-serif;
    }
    .section-title {
        font-family: 'Source Sans 3', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.75rem;
    }
    
    /* Footer */
    .footer {
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
        font-family: 'Source Sans 3', sans-serif;
        font-size: 0.8rem;
        color: #64748b;
        text-align: center;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f1f5f9 0%, #e2e8f0 100%);
    }
    [data-testid="stSidebar"] .stMarkdown { font-family: 'Source Sans 3', sans-serif; }
    
    /* Chat message styling */
    .stChatMessage {
        font-family: 'Source Sans 3', sans-serif;
        border-radius: 8px;
    }
    
    /* Upload area */
    [data-testid="stFileUploader"] {
        background: #fff;
        border: 2px dashed #94a3b8;
        border-radius: 10px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    st.markdown("**LLM API Key** (required for Q&A)")
    groq_api_key = os.getenv("GROQ_API_KEY") or st.text_input(
        "Groq (recommended)",
        type="password",
        placeholder="gsk_...",
        key="groq_key",
        help="Free at console.groq.com",
    )
    google_api_key = os.getenv("GOOGLE_API_KEY") or st.text_input(
        "Or Gemini",
        type="password",
        placeholder="AIza...",
        key="google_key",
        help="Free at makersuite.google.com",
    )
    st.markdown("---")
    st.markdown("### 📄 Supported formats")
    st.markdown("- PDF")
    st.markdown("- TXT")
    st.markdown("- DOCX")
    st.markdown("---")
    if is_indexed():
        st.success("✅ Documents indexed")
    else:
        st.info("📤 Upload documents to begin")

    with st.expander("ℹ️ How this differs from ChatGPT"):
        st.markdown("""
        **ChatGPT file upload:** Closed system, data on OpenAI servers, no control.

        **This project (RAG):**
        - **Your pipeline:** You own chunking, embeddings, vector DB
        - **Data control:** Chroma + embeddings run locally; only Q+A goes to LLM
        - **Source citations:** See exactly which document chunks were used
        - **Customizable:** Tune retrieval, prompts, models
        - **Deploy anywhere:** Your infra, open stack (LangChain, Chroma)
        """)

# Main area
st.markdown("""
<div class="header-block">
    <h1>📄 Ask Your Documents</h1>
    <p>Upload PDF, TXT, or DOCX → Index → Ask questions. Answers include source citations.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<p class="section-title">1. Upload documents</p>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Upload documents",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if uploaded_files:
    if st.button("Index Documents"):
        with st.spinner("Processing documents..."):
            try:
                file_paths = []
                for f in uploaded_files:
                    path = Path(tempfile.gettempdir()) / f.name
                    with open(path, "wb") as fp:
                        fp.write(f.getvalue())
                    file_paths.append(path)
                load_and_index_documents(file_paths)
                st.success("Documents indexed! You can now ask questions.")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")

if is_indexed():
    st.markdown('<p class="section-title">2. Ask a question</p>', unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"**[{s['index']}]** {s['source']} (page {s['page']})")
                        st.markdown(f"_{s['content'][:200]}..._" if len(s['content']) > 200 else f"_{s['content']}_")

    if prompt := st.chat_input("Type your question..."):
        if not groq_api_key and not google_api_key:
            st.error("Add Groq API key (recommended) or Google Gemini API key in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        result = query(prompt, google_api_key=google_api_key, groq_api_key=groq_api_key)
                        answer = result["result"]
                        sources = result.get("source_documents", [])
                        citations = get_source_citations(sources)

                        st.markdown(answer)

                        if citations:
                            with st.expander("📎 Source citations"):
                                for c in citations:
                                    st.markdown(f"**[{c['index']}]** `{Path(c['source']).name}` (page {c['page']})")
                                    st.markdown(f"> {c['content']}")

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": citations,
                        })
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        st.session_state.messages.pop()

else:
    st.info("👆 Upload documents above and click **Index Documents** to begin.")

st.markdown("""
<div class="footer">
    RAG Pipeline: LangChain · Chroma · HuggingFace Embeddings · Groq / Gemini
</div>
""", unsafe_allow_html=True)
