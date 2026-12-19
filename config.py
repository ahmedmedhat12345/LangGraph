# Flow: Load .env -> define project paths and model names -> expose helpers for LLM, embeddings, and knowledge lines.

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# Load environment variables from .env (expects GROQ_API_KEY)
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WORKSPACE_DIR = BASE_DIR / "workspace"

# Default models (swap EMBEDDING_MODEL to "sentence-transformers/all-MiniLM-L6-v2" for a lighter download)
MODEL_NAME = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "BAAI/bge-m3"


# Initialize the Groq chat model
def get_llm(temperature: float = 0):
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing in .env")
    return ChatGroq(model=MODEL_NAME, temperature=temperature)


# Initialize local HuggingFace embeddings for RAG
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


# Read non-empty lines from data/knowledge.txt
def load_knowledge() -> list[str]:
    path = DATA_DIR / "knowledge.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
