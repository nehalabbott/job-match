# JobMatch AI

A semantic job-matching agent: upload a resume, chat with an agent that
remembers the conversation, and get ranked job matches backed by vector
search + LLM re-ranking.

## Architecture

```
Resume (PDF) --> resume_parser.py --> profile text
                                           |
User message --> JobMatchAgent (agent.py) --+--> search_jobs tool
                     |  (keeps message           |
                     |   history = memory)       v
                     |                    embeddings.py --> FAISS (vector_store.py)
                     |                                          |
                     |                                   top-K candidates
                     |                                          |
                     +---------------- rerank_jobs() <----------+
                                     (LLM, structured JSON output)
```

- **Semantic search**: `embeddings.py` + `vector_store.py` — jobs are embedded
  with `sentence-transformers` and indexed in FAISS (`ingest.py` builds this
  once from `data/jobs.json`).
- **Retrieval + ranking + personalization**: `agent.py::rerank_jobs` — the
  vector search shortlist gets re-scored by the LLM against the candidate's
  actual profile, with structured JSON output (fit score, matched skills,
  gaps) instead of free text.
- **Agent with tool use + memory**: `agent.py::JobMatchAgent` — exposes a
  `search_jobs` tool via function calling and keeps full message history per
  session, so "show me more like the second one" resolves correctly.
- **Eval harness**: `eval.py` — a small labeled query set measuring
  precision/recall for retrieval-only vs. retrieval+re-rank, so changes to
  the prompt/model/K can be judged by a number instead of vibes.

## Setup

```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # then put a real GROQ_API_KEY in .env
python ingest.py             # builds the FAISS index from data/jobs.json
uvicorn main:app --reload
```

Get a free Groq API key at console.groq.com — it's OpenAI-compatible and has
a generous free tier, good for a side project.

## Try it

```bash
# Stateless semantic search
curl "http://localhost:8000/search?query=LLM%20agent%20internship%20with%20RAG"

# Upload a resume, get a session_id back
curl -F "file=@/path/to/resume.pdf" http://localhost:8000/resume/upload

# Chat, using the session_id from above
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "<id-from-above>", "message": "find me remote backend roles"}'

# Run the eval harness
python eval.py
```

## Docker

```bash
docker build -t jobmatch-ai .
docker run -p 8000:8000 --env-file .env jobmatch-ai
```

## Extending this

- Swap the 20-job `data/jobs.json` for a real scraped dataset (RemoteOK API,
  HN "Who's Hiring" threads, a Kaggle jobs dataset) — nothing else needs to
  change, `ingest.py` re-embeds whatever is in that file.
- Swap FAISS for `pgvector` if you want the jobs + embeddings in Postgres
  alongside other app data.
- Persist `sessions` in Redis instead of an in-memory dict if this needs to
  survive restarts or run across multiple backend processes.
