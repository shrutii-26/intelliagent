# IntelliAgent — Multi-Agent RAG Knowledge Assistant

A production-grade RAG system built with LangGraph, featuring hybrid search and self-reflection.

## Architecture

```
Upload → Ingestion Agent → FAISS + BM25 index
Query  → Retrieval Agent (Hybrid Search: FAISS + BM25 via RRF)
       → Response Agent (Groq LLM + cited answer)
       → Evaluator Agent (self-reflection, retry up to 2x)
       → Final answer displayed in Streamlit UI
```

## Bonus Features Implemented
-  Evaluator Agent with self-correction loop (up to 2 retries)
-  Conversational Memory (multi-turn context passed to LLM)
-  Hybrid Search (FAISS vector + BM25 keyword, merged via RRF)

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/your-username/intelliagent-your-name.git
cd intelliagent-your-name
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your API key
```bash
cp .env
```
Open `.env` and add your Groq API key. Get a free key at https://console.groq.com

```
GROQ_API_KEY=your_key_here
```

### 5. Run the app
```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Usage

1. Upload 2–5 PDF or TXT files using the sidebar.
2. Click **Process Documents** — this chunks, embeds, and indexes them.
3. Type a question in the chat input.
4. The system retrieves relevant chunks, generates a cited answer, and self-evaluates it.
5. Expand **Source citations** under any answer to see which document and page it came from.

## Tech Stack

| Component | Library |
|---|---|
| Agent orchestration | LangGraph (StateGraph) |
| Document loading | pdfplumber |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (local) |
| Vector store | FAISS |
| Keyword search | rank-bm25 |
| Result merging | Reciprocal Rank Fusion (RRF) |
| LLM | Groq (llama-3.3-70b-versatile) |
| UI | Streamlit |

## Project Structure

```
intelliagent/
├── app.py                  # Streamlit entry point
├── agents/
│   ├── ingestion.py        # Load, chunk, embed, index
│   ├── retrieval.py        # Hybrid search node
│   ├── response.py         # LLM answer generation node
│   └── evaluator.py        # Self-reflection + retry node
├── graph/
│   └── pipeline.py         # LangGraph StateGraph definition
├── utils/
│   └── hybrid_search.py    # FAISS + BM25 RRF merge
├── .env.example
├── requirements.txt
└── README.md
```

## LLM Used
Groq — `llama-3.3-70b-versatile` (free tier, fast)
