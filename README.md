---
title: Ask Your Documents
emoji: 📚
sdk: streamlit
app_file: app.py
pinned: false
---

# 📚 Ask Your Documents

Upload PDFs, TXT, or DOCX files and ask questions. Answers include **source citations**.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| RAG Pipeline | LangChain |
| Embeddings | HuggingFace (sentence-transformers) — **free** |
| Vector DB | Chroma |
| LLM | Google Gemini — **free tier** |

## Local Setup

### 1. Clone & Install

```bash
cd "GenAI project"
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. API Key

Get a free Google Gemini API key: https://makersuite.google.com/app/apikey

Create `.env`:

```bash
cp .env.example .env
# Edit .env and add: GOOGLE_API_KEY=your_key_here
```

### 3. Run

```bash
streamlit run app.py
```

## Hugging Face Spaces (Free Deploy)

1. Push this repo to GitHub  
2. Go to [Hugging Face Spaces](https://huggingface.co/spaces) → Create new Space  
3. Select **Streamlit** SDK  
4. Connect your GitHub repo  
5. Add **Secrets**: `GOOGLE_API_KEY` = your key  
6. Done — HF will build and host for free  

### Space config (optional)

Create `README.md` in repo with:

```yaml
---
title: Ask Your Documents
emoji: 📚
sdk: streamlit
app_file: app.py
pinned: false
---
```

Or configure in the Space UI.

## Project Structure

```
GenAI project/
├── app.py           # Streamlit frontend
├── rag_pipeline.py  # LangChain RAG pipeline
├── config.py        # Configuration
├── requirements.txt
├── .env.example
├── .env             # Your API key (git-ignore this)
├── chroma_db/       # Vector store (auto-created)
└── README.md
```

## Features

- 📤 Upload PDF, TXT, DOCX  
- 🔍 Semantic search via Chroma  
- 📎 Source citations for every answer  
- 🆓 Free stack (Gemini + HuggingFace embeddings)  
- 🚀 Deployable on Hugging Face Spaces  
# GenAI
