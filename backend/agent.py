import json

from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL, FINAL_TOP_K, RETRIEVAL_TOP_K
from embeddings import embed_text
from vector_store import JobVectorStore, JobHit

_client = Groq(api_key=GROQ_API_KEY)


# ---------------------------------------------------------------------------
# Step 1: semantic retrieval (cheap, fast) -> LLM re-ranking (slower, smarter)
# This two-stage shape is what the "retrieval, ranking and personalisation"
# and "run semantic search" requirements in the JD are actually asking for.
# ---------------------------------------------------------------------------

RERANK_SYSTEM_PROMPT = """You are a job-matching assistant. You will be given a
candidate profile and a list of candidate job postings that were already
pre-filtered by semantic search. Score how well each job fits the candidate.

Respond ONLY with a JSON array, no prose, no markdown fences. Each element:
{"job_id": "<id>", "fit_score": <0-100 integer>, "matched_skills": ["..."],
"gaps": ["..."]}

Order the array from best fit to worst fit."""


def rerank_jobs(profile_text: str, candidates: list[JobHit], top_k: int = FINAL_TOP_K) -> list[dict]:
    """Re-ranks the vector-search shortlist using the LLM with a structured
    JSON response, then merges the LLM's judgement back with the job records.
    """
    candidate_payload = [
        {
            "job_id": hit.job["id"],
            "title": hit.job["title"],
            "company": hit.job["company"],
            "description": hit.job["description"],
            "tags": hit.job["tags"],
            "semantic_score": round(hit.score, 3),
        }
        for hit in candidates
    ]

    user_prompt = (
        f"Candidate profile:\n{profile_text}\n\n"
        f"Candidate jobs (JSON):\n{json.dumps(candidate_payload)}"
    )

    response = _client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": RERANK_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()
    ranked = _safe_parse_json_array(raw)

    jobs_by_id = {hit.job["id"]: hit.job for hit in candidates}
    merged = []
    for entry in ranked[:top_k]:
        job = jobs_by_id.get(entry.get("job_id"))
        if not job:
            continue
        merged.append({**job, **entry})
    return merged


def _safe_parse_json_array(raw: str) -> list[dict]:
    """LLMs occasionally wrap JSON in prose or code fences despite instructions
    not to — strip the common wrappers before giving up."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[-1] if "\n" in text else text
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


# ---------------------------------------------------------------------------
# Step 2: the conversational agent. It exposes one tool — search_jobs — and
# keeps full message history per session, which is what gives it "memory":
# a user can say "show me more like the second one" and the agent still has
# the earlier results and the earlier turn of conversation to resolve that.
# ---------------------------------------------------------------------------

SEARCH_JOBS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_jobs",
        "description": (
            "Semantically search the job index and return ranked matches. "
            "Call this whenever the user asks for jobs, wants to refine "
            "results, or wants to filter by a constraint (remote, location, "
            "skill, etc.)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to semantically search for, e.g. 'backend internship with LLM experience'",
                },
                "location_filter": {
                    "type": "string",
                    "description": "Optional location keyword to filter on, e.g. 'remote' or 'Bengaluru'",
                },
            },
            "required": ["query"],
        },
    },
}

AGENT_SYSTEM_PROMPT = """You are Elip's career agent. You help users find jobs
that fit their background and preferences through conversation. Use the
search_jobs tool whenever you need fresh results instead of guessing. Keep
responses concise, and when you show jobs, briefly say why each one fits."""


class JobMatchAgent:
    """One instance per user session. Message history is kept in memory for
    the lifetime of the process — swap `self.history` for a Redis- or
    DB-backed store to persist it across restarts/users at scale.
    """

    def __init__(self, store: JobVectorStore, profile_text: str = ""):
        self.store = store
        self.profile_text = profile_text
        self.history: list[dict] = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}]
        if profile_text:
            self.history.append(
                {"role": "system", "content": f"Candidate profile/resume:\n{profile_text}"}
            )

    def _search_jobs(self, query: str, location_filter: str | None = None) -> list[dict]:
        query_vector = embed_text(query)
        hits = self.store.search(query_vector, top_k=RETRIEVAL_TOP_K)
        if location_filter:
            loc = location_filter.lower()
            hits = [h for h in hits if loc in h.job["location"].lower()] or hits
        ranked = rerank_jobs(self.profile_text or query, hits, top_k=FINAL_TOP_K)
        return ranked

    def chat(self, user_message: str) -> dict:
        """Runs one turn of the agent loop: LLM decides whether to call the
        tool, we execute it if asked, then the LLM composes the final reply.
        Returns both the reply text and the structured job results (if any)
        so the frontend can render cards instead of parsing prose.
        """
        self.history.append({"role": "user", "content": user_message})

        response = _client.chat.completions.create(
            model=GROQ_MODEL,
            messages=self.history,
            tools=[SEARCH_JOBS_TOOL],
            tool_choice="auto",
            temperature=0.3,
        )
        message = response.choices[0].message
        jobs_result: list[dict] = []

        if message.tool_calls:
            # Record the assistant's tool-call turn, then satisfy each call
            self.history.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [tc.model_dump() for tc in message.tool_calls],
                }
            )
            for tool_call in message.tool_calls:
                args = json.loads(tool_call.function.arguments)
                jobs_result = self._search_jobs(
                    query=args.get("query", user_message),
                    location_filter=args.get("location_filter"),
                )
                self.history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(jobs_result),
                    }
                )

            follow_up = _client.chat.completions.create(
                model=GROQ_MODEL,
                messages=self.history,
                temperature=0.3,
            )
            final_text = follow_up.choices[0].message.content
            self.history.append({"role": "assistant", "content": final_text})
            return {"reply": final_text, "jobs": jobs_result}

        self.history.append({"role": "assistant", "content": message.content})
        return {"reply": message.content, "jobs": jobs_result}
