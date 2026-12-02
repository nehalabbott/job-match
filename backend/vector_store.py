import json
import os
from dataclasses import dataclass

import faiss
import numpy as np

from config import INDEX_DIR


@dataclass
class JobHit:
    job: dict
    score: float  # cosine similarity, higher is better


class JobVectorStore:
    """Thin wrapper around a FAISS flat index plus the job metadata it indexes.

    Flat (brute-force) search is used deliberately: at a few thousand jobs it's
    fast enough and exact, so there's no need for an approximate index (IVF/HNSW)
    yet. Swapping to one later only touches this file.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # inner product on normalized vectors == cosine sim
        self.jobs: list[dict] = []

    def add(self, vectors: np.ndarray, jobs: list[dict]) -> None:
        assert len(vectors) == len(jobs)
        self.index.add(vectors)
        self.jobs.extend(jobs)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[JobHit]:
        query_vector = query_vector.reshape(1, -1)
        scores, indices = self.index.search(query_vector, min(top_k, len(self.jobs)))
        hits = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            hits.append(JobHit(job=self.jobs[idx], score=float(score)))
        return hits

    def save(self, directory: str = INDEX_DIR) -> None:
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "jobs.index"))
        with open(os.path.join(directory, "jobs_meta.json"), "w") as f:
            json.dump(self.jobs, f)

    @classmethod
    def load(cls, directory: str = INDEX_DIR) -> "JobVectorStore":
        index = faiss.read_index(os.path.join(directory, "jobs.index"))
        with open(os.path.join(directory, "jobs_meta.json")) as f:
            jobs = json.load(f)
        store = cls(dim=index.d)
        store.index = index
        store.jobs = jobs
        return store
