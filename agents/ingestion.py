import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any
import os


def load_documents(uploaded_files) -> List[Dict[str, Any]]:
    """
    Accepts a list of Streamlit UploadedFile objects.
    Returns a list of dicts with keys: text, source, page.
    """
    raw_docs = []

    for file in uploaded_files:
        filename = file.name

        if filename.endswith(".pdf"):
            pdf_bytes = file.read()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text")
                if text and text.strip():
                    raw_docs.append({
                        "text": text.strip(),
                        "source": filename,
                        "page": page_num,
                    })
            doc.close()

        elif filename.endswith(".txt"):
            text = file.read().decode("utf-8")
            raw_docs.append({
                "text": text.strip(),
                "source": filename,
                "page": 1,
            })

    return raw_docs


def chunk_documents(raw_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Splits raw pages/text into smaller chunks.
    Preserves source and page metadata per chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = []
    for doc in raw_docs:
        parts = splitter.split_text(doc["text"])
        for i, part in enumerate(parts):
            chunks.append({
                "text": part,
                "source": doc["source"],
                "page": doc["page"],
                "chunk_index": i,
            })

    return chunks


def build_faiss_index(chunks: List[Dict[str, Any]]) -> FAISS:
    """
    Embeds all chunks and stores them in a FAISS vector store.
    Uses a local HuggingFace model — no API key needed for embeddings.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"], "page": c["page"], "chunk_index": c["chunk_index"]} for c in chunks]

    faiss_store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    return faiss_store


def build_bm25_index(chunks: List[Dict[str, Any]]) -> BM25Okapi:
    """
    Builds a BM25 keyword index over the same chunks.
    Tokenises by whitespace — simple and effective.
    """
    tokenised = [c["text"].lower().split() for c in chunks]
    return BM25Okapi(tokenised)


def run_ingestion(state: dict) -> dict:
    """
    LangGraph node function.
    Reads uploaded_files from state, builds FAISS + BM25 indexes,
    and writes them back into state.
    """
    uploaded_files = state["uploaded_files"]

    raw_docs = load_documents(uploaded_files)
    chunks = chunk_documents(raw_docs)

    faiss_store = build_faiss_index(chunks)
    bm25_index = build_bm25_index(chunks)

    return {
        **state,
        "chunks": chunks,
        "faiss_store": faiss_store,
        "bm25_index": bm25_index,
        "ingestion_done": True,
    }