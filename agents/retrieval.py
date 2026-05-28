from utils.hybrid_search import hybrid_search


def run_retrieval(state: dict) -> dict:
    """
    LangGraph node function.
    Takes the user query from state, runs hybrid search,
    and writes the top-k retrieved chunks back into state.
    """
    query = state["query"]
    faiss_store = state["faiss_store"]
    bm25_index = state["bm25_index"]
    chunks = state["chunks"]

    retrieved = hybrid_search(
        query=query,
        faiss_store=faiss_store,
        bm25_index=bm25_index,
        chunks=chunks,
        top_k=5,
    )

    return {
        **state,
        "retrieved_chunks": retrieved,
    }