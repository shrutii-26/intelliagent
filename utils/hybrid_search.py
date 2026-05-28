from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS


def reciprocal_rank_fusion(
    faiss_results: List[Dict],
    bm25_results: List[Dict],
    k: int = 60,
    top_n: int = 5,
) -> List[Dict]:
    """
    Merges two ranked lists using Reciprocal Rank Fusion (RRF).

    RRF score for a document = sum of 1 / (k + rank) across all lists.
    Higher score = more relevant. No weight tuning needed.

    Args:
        faiss_results: list of dicts from FAISS, each with 'text' and 'metadata'
        bm25_results:  list of dicts from BM25, each with 'text' and 'metadata'
        k:             RRF constant (default 60, standard in literature)
        top_n:         how many final chunks to return

    Returns:
        top_n chunks sorted by RRF score, each with text + metadata
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict] = {}

    for rank, doc in enumerate(faiss_results):
        key = doc["text"][:120]  # use first 120 chars as unique key
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    for rank, doc in enumerate(bm25_results):
        key = doc["text"][:120]
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    sorted_keys = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [doc_map[key] for key in sorted_keys[:top_n]]


def hybrid_search(
    query: str,
    faiss_store: FAISS,
    bm25_index: BM25Okapi,
    chunks: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Runs FAISS semantic search and BM25 keyword search in parallel,
    then merges results via RRF.

    Args:
        query:       the user's question
        faiss_store: the FAISS vector store
        bm25_index:  the BM25 index
        chunks:      the original list of chunk dicts (for BM25 lookup)
        top_k:       number of results to return

    Returns:
        list of top_k merged chunk dicts
    """
    
    faiss_docs = faiss_store.similarity_search(query, k=top_k * 2)
    faiss_results = [
        {"text": doc.page_content, "metadata": doc.metadata}
        for doc in faiss_docs
    ]

    tokenised_query = query.lower().split()
    bm25_scores = bm25_index.get_scores(tokenised_query)
    top_bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[: top_k * 2]

    bm25_results = [
        {
            "text": chunks[i]["text"],
            "metadata": {
                "source": chunks[i]["source"],
                "page": chunks[i]["page"],
                "chunk_index": chunks[i]["chunk_index"],
            },
        }
        for i in top_bm25_indices
    ]

    merged = reciprocal_rank_fusion(faiss_results, bm25_results, top_n=top_k)
    return merged