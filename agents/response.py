import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


def build_context(retrieved_chunks: list) -> str:
    """
    Formats retrieved chunks into a numbered context block
    that the LLM can reference for citations.
    """
    lines = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"].get("source", "unknown")
        page = chunk["metadata"].get("page", "?")
        lines.append(f"[{i}] Source: {source} | Page: {page}\n{chunk['text']}")
    return "\n\n---\n\n".join(lines)


def run_response(state: dict) -> dict:
    """
    LangGraph node function.
    Combines query + retrieved chunks, calls the LLM,
    and returns a grounded answer with source citations.
    """
    query = state["query"]
    retrieved_chunks = state["retrieved_chunks"]
    conversation_history = state.get("conversation_history", [])
    evaluator_feedback = state.get("evaluator_feedback", "")

    context = build_context(retrieved_chunks)

    system_prompt = """You are a precise document assistant. Answer the user's question
using ONLY the provided context chunks. 

Rules:
- Always cite sources using [chunk number] inline, e.g. "According to [1]..."
- If the answer spans multiple chunks, cite all relevant ones.
- If the context does not contain enough information, say so clearly.
- Do not hallucinate or add information not present in the chunks.
- Be concise but complete."""

    user_prompt = f"""Context chunks:
{context}

{"Previous evaluator feedback (use this to improve your answer): " + evaluator_feedback if evaluator_feedback else ""}

Question: {query}

Answer with inline citations:"""

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )

    messages = [SystemMessage(content=system_prompt)]
    for turn in conversation_history:
        messages.append(HumanMessage(content=turn["user"]))
        messages.append(SystemMessage(content=turn["assistant"]))
    messages.append(HumanMessage(content=user_prompt))

    response = llm.invoke(messages)
    answer = response.content

    return {
        **state,
        "answer": answer,
        "evaluator_feedback": "",  
    }
