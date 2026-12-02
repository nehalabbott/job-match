import os
from dotenv import load_dotenv

load_dotenv()

# Groq is OpenAI-compatible and free-tier friendly — get a key at console.groq.com
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Local, free embedding model — no API key needed
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

# Where the FAISS index + job metadata get persisted after ingest.py runs
INDEX_DIR = os.getenv("INDEX_DIR", "backend/data/index")
JOBS_FILE = os.getenv("JOBS_FILE", "backend/data/jobs.json")

# How many candidates the vector search pulls before the LLM re-ranks them
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", 15))
# How many final results are shown to the user after re-ranking
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", 5))
