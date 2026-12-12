"""Embeddings through any OpenAI-compatible API (Gemini when hosted, Ollama locally).

Uses the same OpenAI-compatible API as the LLM, so switching to a hosted
provider later only means changing .env."""
import numpy as np
from openai import OpenAI

from core import config

_client = OpenAI(base_url=config.EMBED_BASE_URL, api_key=config.EMBED_API_KEY)

# Qwen3-Embedding works best when queries carry a short instruction; documents don't.
QUERY_PREFIX = "Instruct: Given a student's question, retrieve university policy passages that answer it\nQuery: "


def embed(texts, is_query=False):
    if is_query and "qwen" in config.EMBED_MODEL.lower():   # the prefix is only for Qwen3-Embedding
        texts = [QUERY_PREFIX + t for t in texts]
    resp = _client.embeddings.create(model=config.EMBED_MODEL, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)   # unit length -> cosine = 1 - L2²/2
    return vecs.tolist()
