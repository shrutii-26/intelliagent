import streamlit as st
from dotenv import load_dotenv
from agents.ingestion import run_ingestion
from graph.pipeline import build_query_graph

load_dotenv()

st.set_page_config(page_title="IntelliAgent", page_icon="🧠", layout="wide")
st.title("IntelliAgent — Multi-Agent RAG Assistant")

if "faiss_store" not in st.session_state:
    st.session_state.faiss_store = None
if "bm25_index" not in st.session_state:
    st.session_state.bm25_index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {user, assistant, sources}
if "ingestion_done" not in st.session_state:
    st.session_state.ingestion_done = False

with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files (2–5 docs)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Documents", type="primary"):
        with st.spinner("Ingesting documents — chunking, embedding, indexing..."):
            ingestion_state = {
                "uploaded_files": uploaded_files,
                "chunks": [],
                "faiss_store": None,
                "bm25_index": None,
                "ingestion_done": False,
                "query": "",
                "retrieved_chunks": [],
                "answer": "",
                "final_answer": "",
                "should_retry": False,
                "retry_count": 0,
                "evaluator_feedback": "",
                "conversation_history": [],
            }
            result = run_ingestion(ingestion_state)

        st.session_state.faiss_store = result["faiss_store"]
        st.session_state.bm25_index = result["bm25_index"]
        st.session_state.chunks = result["chunks"]
        st.session_state.ingestion_done = True

        doc_names = list({f.name for f in uploaded_files})
        st.success(f"Indexed {len(result['chunks'])} chunks from {len(doc_names)} document(s).")
        for name in doc_names:
            st.caption(f"• {name}")

    if st.session_state.ingestion_done:
        st.divider()
        st.caption(f"{len(st.session_state.chunks)} chunks ready")
        if st.button("🗑️ Clear and reset"):
            for key in ["faiss_store", "bm25_index", "chunks", "chat_history", "ingestion_done"]:
                del st.session_state[key]
            st.rerun()


if not st.session_state.ingestion_done:
    st.info("👈 Upload documents in the sidebar and click **Process Documents** to get started.")
    st.stop()

# Render chat history
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["user"])
    with st.chat_message("assistant"):
        st.write(turn["assistant"])
        if turn.get("sources"):
            with st.expander("📎 Source citations"):
                for src in turn["sources"]:
                    st.caption(f"**{src['source']}** — Page {src['page']}, Chunk {src['chunk_index']}")
                    st.text(src["text"][:300] + ("..." if len(src["text"]) > 300 else ""))

# Chat input
query = st.chat_input("Ask a question about your documents...")

if query:
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            graph = build_query_graph()

            initial_state = {
                "uploaded_files": [],
                "chunks": st.session_state.chunks,
                "faiss_store": st.session_state.faiss_store,
                "bm25_index": st.session_state.bm25_index,
                "ingestion_done": True,
                "query": query,
                "retrieved_chunks": [],
                "answer": "",
                "final_answer": "",
                "should_retry": False,
                "retry_count": 0,
                "evaluator_feedback": "",
                "conversation_history": [
                    {"user": t["user"], "assistant": t["assistant"]}
                    for t in st.session_state.chat_history
                ],
            }

            result = graph.invoke(initial_state)

        final_answer = result.get("final_answer") or result.get("answer", "No answer generated.")
        sources = result.get("retrieved_chunks", [])

        st.write(final_answer)

        if sources:
            with st.expander("📎 Source citations"):
                for src in sources:
                    st.caption(
                        f"**{src['metadata'].get('source', 'unknown')}** "
                        f"— Page {src['metadata'].get('page', '?')}, "
                        f"Chunk {src['metadata'].get('chunk_index', '?')}"
                    )
                    st.text(src["text"][:300] + ("..." if len(src["text"]) > 300 else ""))

    # Save turn to history
    st.session_state.chat_history.append({
        "user": query,
        "assistant": final_answer,
        "sources": [
            {
                "source": s["metadata"].get("source", "unknown"),
                "page": s["metadata"].get("page", "?"),
                "chunk_index": s["metadata"].get("chunk_index", "?"),
                "text": s["text"],
            }
            for s in sources
        ],
    })