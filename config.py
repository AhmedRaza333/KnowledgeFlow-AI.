"""All settings, read from environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "data" / "documents"))
LLM_BACKEND = os.getenv("LLM_BACKEND", "local")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_PATH = Path(os.getenv("ADAPTER_PATH", ROOT / "models" / "lora_adapter"))
RETRIEVER = os.getenv("RETRIEVER", "embeddings")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "200"))
MAX_FILE_BYTES = 5 * 1024 * 1024
