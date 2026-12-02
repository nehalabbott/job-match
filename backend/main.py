import logging
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from agent import JobMatchAgent, rerank_jobs
from embeddings import embed_text
from resume_parser import extract_text_from_pdf
from vector_store import JobVectorStore
from config import RETRIEVAL_TOP_K

app = FastAPI(title="JobMatch AI")

# Loaded once at startup; ingest.py must have been run beforehand to create it
store: JobVectorStore | None = None

# Very small in-memory session store: session_id -> JobMatchAgent.
# Fine for a side project / demo; swap for Redis if this needs to survive
# restarts or run across multiple backend instances.
sessions: dict[str, JobMatchAgent] = {}


@app.on_event("startup")
def load_index():
    global store
    try:
        store = JobVectorStore.load()
    except FileNotFoundError:
        logging.warning("No index found — run `python ingest.py` before using /search or /chat.")


class SearchResponse(BaseModel):
    results: list[dict]


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    jobs: list[dict]


@app.get("/")
def home():
    return {"message": "JobMatch AI is online."}


@app.post("/resume/upload")
async def upload_resume(file: UploadFile = File(...)):
    """Parses an uploaded resume and starts a new chat session seeded with it,
    so the agent already knows the candidate's background from message one.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")
    if store is None:
        raise HTTPException(status_code=503, detail="Job index not loaded — run ingest.py first.")

    file_bytes = await file.read()
    resume_text = extract_text_from_pdf(file_bytes)
    if not resume_text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from this PDF.")

    session_id = str(uuid.uuid4())
    sessions[session_id] = JobMatchAgent(store=store, profile_text=resume_text)
    return {"session_id": session_id, "message": "Resume parsed. Start chatting to get matches."}


@app.get("/search", response_model=SearchResponse)
def search_jobs(query: str, top_k: int = RETRIEVAL_TOP_K):
    """Stateless semantic search + LLM re-rank, no resume or conversation
    needed — useful for a simple search box or for the eval harness.
    """
    if store is None:
        raise HTTPException(status_code=503, detail="Job index not loaded — run ingest.py first.")
    query_vector = embed_text(query)
    hits = store.search(query_vector, top_k=top_k)
    ranked = rerank_jobs(query, hits)
    return {"results": ranked}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Multi-turn chat. Pass the session_id returned by /resume/upload to
    keep using the same agent (and its memory); if it's unseen, a fresh
    agent with no resume context is created for it.
    """
    if store is None:
        raise HTTPException(status_code=503, detail="Job index not loaded — run ingest.py first.")

    agent = sessions.get(req.session_id)
    if agent is None:
        agent = JobMatchAgent(store=store)
        sessions[req.session_id] = agent

    result = agent.chat(req.message)
    return {"session_id": req.session_id, "reply": result["reply"], "jobs": result["jobs"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
