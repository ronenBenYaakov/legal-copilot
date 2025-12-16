import os
from dotenv import load_dotenv

# Load .env once, globally
load_dotenv()

# ======================
# Hugging Face
# ======================
HF_API_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
if not HF_API_TOKEN:
    raise RuntimeError("HUGGINGFACEHUB_API_TOKEN is not set")

# Models (API-based)
QUERY_EXPANDER_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SOLVER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

# ======================
# SERPER
# ======================
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "").strip()
SERPER_ENDPOINT = "https://google.serper.dev/search"
SERPER_TOP_K = 5

# ======================
# Neo4j
# ======================
NEO4J_URI = os.getenv("NEO4J_URI", "").strip()
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "").strip()

# ======================
# Graph / RAG parameters
# ======================
COMMUNITY_MIN_SCORE = 0.35
TOP_K_COMMUNITIES = 3

# ======================
# LLM behavior
# ======================
LLM_TEMPERATURE = 0.0
MAX_QUERY_EXPAND_TOKENS = 100
MAX_SOLVER_TOKENS = 450
