"""Central settings. Change the model name here (or with the TIDECREW_MODEL environment variable)."""
import os
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("TIDECREW_MODEL", "llama3.2:3b")   # faster fallback: "llama3.2:1b"
