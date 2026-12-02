"""Evaluation harness for the retrieval + re-ranking pipeline.

This is the piece that maps directly onto "evaluate and improve LLM output
quality" in the JD. The idea: hand-label, for a handful of realistic queries,
which job IDs count as a correct match. Then measure how many of those the
pipeline actually surfaces in its top-K, both before and after LLM re-ranking.
That gives you a number to report and to track as you change the prompt,
the embedding model, or K.

Run with:  cd backend && python eval.py
"""
from embeddings import embed_text
from vector_store import JobVectorStore
from agent import rerank_jobs
from config import RETRIEVAL_TOP_K, FINAL_TOP_K

# Each case: a realistic user query + the job IDs (from data/jobs.json) a
# human would consider a genuinely good match. Extend this as you add jobs.
TEST_CASES = [
    {
        "query": "backend internship with FastAPI and PostgreSQL",
        "relevant_ids": {"j001", "j010", "j016"},
    },
    {
        "query": "LLM agent engineer role with tool use and memory",
        "relevant_ids": {"j003", "j011", "j015"},
    },
    {
        "query": "semantic search and ranking internship",
        "relevant_ids": {"j002", "j007", "j013", "j019"},
    },
    {
        "query": "devops or kubernetes internship",
        "relevant_ids": {"j006", "j012", "j020"},
    },
    {
        "query": "remote frontend internship in React",
        "relevant_ids": {"j004"},
    },
]


def precision_recall(predicted_ids: list[str], relevant_ids: set[str]) -> tuple[float, float]:
    predicted_set = set(predicted_ids)
    true_positives = len(predicted_set & relevant_ids)
    precision = true_positives / len(predicted_set) if predicted_set else 0.0
    recall = true_positives / len(relevant_ids) if relevant_ids else 0.0
    return precision, recall


def run_eval():
    store = JobVectorStore.load()

    retrieval_scores, rerank_scores = [], []

    for case in TEST_CASES:
        query, relevant = case["query"], case["relevant_ids"]

        # Stage 1: raw semantic retrieval, no LLM involved
        hits = store.search(embed_text(query), top_k=RETRIEVAL_TOP_K)
        retrieval_ids = [h.job["id"] for h in hits[:FINAL_TOP_K]]
        p, r = precision_recall(retrieval_ids, relevant)
        retrieval_scores.append((p, r))

        # Stage 2: after LLM re-ranking
        reranked = rerank_jobs(query, hits, top_k=FINAL_TOP_K)
        rerank_ids = [job["id"] for job in reranked]
        p2, r2 = precision_recall(rerank_ids, relevant)
        rerank_scores.append((p2, r2))

        print(f"\nQuery: {query}")
        print(f"  Retrieval-only  -> precision={p:.2f} recall={r:.2f}  ids={retrieval_ids}")
        print(f"  After re-rank   -> precision={p2:.2f} recall={r2:.2f}  ids={rerank_ids}")

    avg = lambda scores, i: sum(s[i] for s in scores) / len(scores)
    print("\n=== Averages across all test cases ===")
    print(f"Retrieval-only : precision={avg(retrieval_scores,0):.2f} recall={avg(retrieval_scores,1):.2f}")
    print(f"After re-rank  : precision={avg(rerank_scores,0):.2f} recall={avg(rerank_scores,1):.2f}")


if __name__ == "__main__":
    run_eval()
