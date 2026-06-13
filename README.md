# Resume Analyzer 🎯

An AI-powered Resume Analyzer that automatically matches resumes to job descriptions, extracts structured information, detects hallucinations, and generates professional feedback — built end-to-end with NVIDIA NIM, LangGraph, RAG, Pydantic v2, and Streamlit.

---

## Demo

Upload a PDF resume or paste resume text → get instant analysis with match score, skill breakdown, and professional feedback.

---

## Features

- 📄 **PDF Upload or Text Input** — accepts resumes in any format
- 🔍 **Automatic JD Matching** — RAG pipeline finds the best matching job description using FAISS vector search
- 🧠 **Structured Extraction** — extracts skills, experience, and education using Pydantic v2 validated output
- 📊 **Match Scoring** — scores the resume against the JD from 0–100
- 🚨 **Hallucination Detection** — grounding check verifies every extracted skill against the raw resume text
- ✋ **HITL Checkpoint** — human approval before feedback generation
- 💬 **Professional Feedback** — LangGraph multi-node agent generates constructive candidate feedback

---

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | NVIDIA NIM — `meta/llama-3.3-70b-instruct` |
| Embeddings | NVIDIA NIM — `nvidia/nv-embedqa-e5-v5` |
| Orchestration | LangGraph |
| Vector Store | FAISS |
| Output Validation | Pydantic v2 |
| PDF Parsing | pdfplumber |
| UI | Streamlit |

---

## Architecture

```
PDF / Text Input
      │
      ▼
[Node 1] retrieve_jd       → FAISS vector search finds best matching JD
      │
      ▼
[Node 2] analyze_resume    → LLM extracts skills, score, gaps (Pydantic validated)
      │
      ▼
[Node 3] check_hallucination → Grounding check removes unverified skills
      │
      ▼
[HITL]  human_approval     → User approves before feedback generation
      │
      ▼
[Node 4] generate_feedback → LLM generates professional feedback
      │
      ▼
    Streamlit UI
```

---

## Project Structure

```
resume-analyzer/
├── app.py              # Streamlit UI
├── main.py             # LangGraph agent — nodes and graph wiring
├── agent.py            # ResumeState TypedDict
├── model.py            # Pydantic models (ResumeAnalysis, Skill)
├── vector_store.py     # FAISS vector store + NVIDIA embeddings
├── pdf_parser.py       # PDF text extraction using pdfplumber
├── requirements.txt    # Dependencies
└── .env.example        # Environment variable template
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/nikhilbathla-arch/resume-analyzer.git
cd resume-analyzer
```

### 2. Create a virtual environment
```bash
python -m venv myenv
myenv\Scripts\activate      # Windows
source myenv/bin/activate   # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables
Create a `.env` file in the project root:
```
NVIDIA_API_KEY=your_nvidia_nim_api_key_here
```
Get your free API key at [build.nvidia.com](https://build.nvidia.com)

### 5. Run the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## What I Learned Building This

- **Prompt Engineering** — system vs user roles, temperature tuning, iterative prompt refinement
- **Structured Output** — Pydantic v2 models + LangChain output parsers for reliable JSON
- **RAG Pipeline** — NVIDIA NIM embeddings, FAISS vector store, asymmetric retrieval (query vs passage)
- **LangGraph Agents** — StateGraph, nodes, edges, conditional routing, MemorySaver
- **Hallucination Handling** — grounding check node verifying LLM claims against source text
- **HITL Pattern** — human-in-the-loop checkpoint with conditional graph branching

---

## License

MIT