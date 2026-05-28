from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from agents.retrieval import run_retrieval
from agents.response import run_response
from agents.evaluator import run_evaluator

class AgentState(TypedDict):
    # Ingestion (set once, persisted in session_state)
    uploaded_files: List[Any]
    chunks: List[Dict[str, Any]]
    faiss_store: Any
    bm25_index: Any
    ingestion_done: bool

    # Per-query
    query: str
    retrieved_chunks: List[Dict[str, Any]]
    answer: str
    final_answer: str

    # Evaluator / retry loop
    should_retry: bool
    retry_count: int
    evaluator_feedback: str

    # Conversation memory
    conversation_history: List[Dict[str, str]]


def route_after_evaluator(state: AgentState) -> str:    
    if state.get("should_retry", False):
        return "response"
    return END


def build_query_graph() -> StateGraph:
    """
    Builds the query-time graph (Retrieval → Response → Evaluator).
    Ingestion is handled separately in the Streamlit session.
    """
    graph = StateGraph(AgentState)

    graph.add_node("retrieval", run_retrieval)
    graph.add_node("response", run_response)
    graph.add_node("evaluator", run_evaluator)

    graph.set_entry_point("retrieval")
    graph.add_edge("retrieval", "response")
    graph.add_edge("response", "evaluator")

    graph.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {
            "response": "response",
            END: END,
        },
    )

    return graph.compile()