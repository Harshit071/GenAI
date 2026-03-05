"""RAG Pipeline: Load docs, embed, store in Chroma, retrieve, generate answers."""

from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from config import (
    CHROMA_PERSIST_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K_RETRIEVAL,
    COLLECTION_NAME,
)


def get_loader(file_path: Path):
    """Return appropriate document loader based on file extension."""
    suffix = file_path.suffix.lower()
    path_str = str(file_path)
    
    if suffix == ".pdf":
        return PyPDFLoader(path_str)
    elif suffix == ".txt":
        return TextLoader(path_str, encoding="utf-8")
    elif suffix in (".docx", ".doc"):
        return Docx2txtLoader(path_str)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def get_embeddings():
    """HuggingFace embeddings - free, no API key needed."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


def get_vectorstore(embeddings) -> Chroma:
    """Create or load Chroma vector store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def load_and_index_documents(file_paths: List[Path]) -> bool:
    """
    Load documents from file paths, chunk, embed, and store in Chroma.
    Replaces existing index with new documents. Returns True on success.
    Uses free HuggingFace embeddings (no API key needed for indexing).
    """
    clear_index()
    all_documents = []
    for path in file_paths:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        loader = get_loader(path)
        docs = loader.load()
        all_documents.extend(docs)

    if not all_documents:
        raise ValueError("No documents could be loaded from the provided files.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(all_documents)

    embeddings = get_embeddings()
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    return True


def _get_llm(google_api_key: Optional[str] = None, groq_api_key: Optional[str] = None):
    """Get LLM: prefer Groq (free, no quota issues) if key set, else Gemini."""
    if groq_api_key:
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=groq_api_key,
            temperature=0,
        )
    if google_api_key:
        return ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            google_api_key=google_api_key,
            temperature=0,
        )
    raise ValueError(
        "Add GROQ_API_KEY or GOOGLE_API_KEY to .env. "
        "Groq is free at https://console.groq.com (no quota limits like Gemini)."
    )


def query(
    question: str,
    google_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
) -> dict:
    """
    Run a query against the indexed documents.
    Returns dict with 'result' and 'source_documents'.
    Uses Groq if GROQ_API_KEY set (recommended when Gemini quota exhausted).
    """
    llm = _get_llm(google_api_key=google_api_key, groq_api_key=groq_api_key)

    embeddings = get_embeddings()
    vectorstore = get_vectorstore(embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_RETRIEVAL})

    # Retrieve relevant documents
    source_documents = retriever.invoke(question)
    context = "\n\n---\n\n".join(doc.page_content for doc in source_documents)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the following context to answer the question. "
         "If the answer is not in the context, say \"I don't have enough information in the documents to answer that.\""),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    return {
        "result": response.content,
        "source_documents": source_documents,
    }


def get_source_citations(source_documents) -> List[dict]:
    """Format source documents for display as citations."""
    citations = []
    for i, doc in enumerate(source_documents):
        citations.append({
            "index": i + 1,
            "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "N/A"),
        })
    return citations


def is_indexed() -> bool:
    """Check if documents have been indexed (Chroma has data)."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        collection = client.get_collection(name=COLLECTION_NAME)
        return collection.count() > 0
    except Exception:
        return False


def clear_index():
    """Clear the vector store (for re-indexing)."""
    import chromadb
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
