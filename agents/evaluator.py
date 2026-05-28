import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

MAX_RETRIES = 2


def run_evaluator(state: dict) -> dict:
    """
    LangGraph node function.
    Evaluates the quality of the generated answer.
    If it fails the check, sets a retry flag and provides feedback.
    If it passes (or max retries hit), marks the answer as final.
    """
    query = state["query"]
    answer = state["answer"]
    retrieved_chunks = state["retrieved_chunks"]
    retry_count = state.get("retry_count", 0)

    # Build context summary for the evaluator
    context_texts = "\n\n".join(
        f"[{i+1}] {c['text']}" for i, c in enumerate(retrieved_chunks)
    )

    system_prompt = """You are a strict answer quality evaluator. 
Your job is to check if an AI-generated answer is grounded in the provided context.

Respond ONLY in this exact format (no extra text):
VERDICT: PASS or FAIL
SCORE: a number from 1-10
FEEDBACK: one sentence explaining what is wrong (only if FAIL)

Criteria for PASS:
- Every factual claim in the answer can be traced back to the context
- All citations [1], [2] etc. are present and correct
- No hallucinated information

Criteria for FAIL:
- Answer contains claims not supported by context
- Citations are missing or wrong
- Answer is vague or refuses to answer when context is sufficient"""

    user_prompt = f"""Context:
{context_texts}

Question: {query}

Answer to evaluate:
{answer}"""

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.0,
    )

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    raw = response.content.strip()

    # Parse the evaluator response
    verdict = "PASS"
    feedback = ""
    for line in raw.splitlines():
        if line.startswith("VERDICT:"):
            verdict = line.replace("VERDICT:", "").strip()
        elif line.startswith("FEEDBACK:"):
            feedback = line.replace("FEEDBACK:", "").strip()

    if verdict == "PASS" or retry_count >= MAX_RETRIES:
        return {
            **state,
            "final_answer": state["answer"],
            "should_retry": False,
            "retry_count": retry_count,
        }
    else:
        return {
            **state,
            "should_retry": True,
            "retry_count": retry_count + 1,
            "evaluator_feedback": feedback,
        }
