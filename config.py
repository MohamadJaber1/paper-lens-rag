"""Application settings kept in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# Files and API input limits
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", ROOT / "data" / "papers"))
MAX_PDF_BYTES = 30 * 1024 * 1024
MAX_SELECTED_PAPERS = 8
QUESTION_MAX_LENGTH = 2_000
SESSION_HISTORY_TURNS = 4
SESSION_ANSWER_CHARS = 1_500

# Structure-aware parsing and local embeddings
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIMENSION = 384
CHUNK_MAX_TOKENS = 512
CHUNKER_VERSION = "docling-hybrid-v2"
FASTEMBED_CACHE_PATH = os.getenv("FASTEMBED_CACHE_PATH", str(ROOT / ".cache"))

# OpenSearch and hybrid retrieval
OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "http://localhost:9200")
OPENSEARCH_TIMEOUT = 45
CHUNK_INDEX = os.getenv("OPENSEARCH_INDEX", "scientific-paper-chunks")
CACHE_INDEX = f"{CHUNK_INDEX}-responses"
INDEX_SHARDS = 1
INDEX_REPLICAS = 0
LEXICAL_CANDIDATES = 10
VECTOR_CANDIDATES = 10
RESULTS_PER_QUERY = 4
MAX_CONTEXT_CHUNKS = 12
RRF_K = 60

# LLM providers. Environment variables always override these inexpensive defaults.
DEFAULT_LLM_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
LLM_TIMEOUT = 90
LLM_RETRIES = 3
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 2_000

# Cached grounded answers expire after four weeks.
CACHE_RETENTION_DAYS = 28
CACHE_VERSION = 1
