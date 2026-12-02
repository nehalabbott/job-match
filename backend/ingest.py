"""Run once (and again whenever jobs.json changes) to build the vector index:

    cd backend && python ingest.py
"""
import json

from config import JOBS_FILE
from embeddings import embed_texts
from vector_store import JobVectorStore


def job_to_text(job: dict) -> str:
    # What actually gets embedded — title and tags carry a lot of the semantic
    # signal, so they're repeated rather than relying on the description alone.
    return f"{job['title']}. {job['description']} Tags: {', '.join(job['tags'])}"


def main():
    with open(JOBS_FILE) as f:
        jobs = json.load(f)

    texts = [job_to_text(job) for job in jobs]
    vectors = embed_texts(texts)

    store = JobVectorStore(dim=vectors.shape[1])
    store.add(vectors, jobs)
    store.save()
    print(f"Indexed {len(jobs)} jobs -> backend/data/index/")


if __name__ == "__main__":
    main()
