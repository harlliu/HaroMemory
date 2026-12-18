#!/usr/bin/env python3
"""
Lightweight local OpenAI-compatible /v1/embeddings server for running the
Dense Vector RAG baseline in `haro-mem-bench`.

Usage:
    uv run --with sentence-transformers --with fastapi --with uvicorn \
      python scripts/embed_server.py --model BAAI/bge-small-en-v1.5 --port 8098
"""
import argparse
import threading
from typing import List, Optional, Union

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn

app = FastAPI()
_model: Optional[SentenceTransformer] = None
_model_lock = threading.Lock()


class EmbedRequest(BaseModel):
    model: str = "embed"
    input: Union[str, List[str]]


@app.post("/v1/embeddings")
def embed(req: EmbedRequest):
    texts = [req.input] if isinstance(req.input, str) else list(req.input)
    if not texts:
        return {"object": "list", "data": [], "model": req.model}
    assert _model is not None, "Embedding model not initialized"
    # Serialize encode() across FastAPI worker threads to prevent HuggingFace tokenizer
    # `Already borrowed` errors and PyTorch MPS/CUDA threading races.
    with _model_lock:
        vecs = _model.encode(texts, normalize_embeddings=True).tolist()
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": v}
            for i, v in enumerate(vecs)
        ],
        "model": req.model,
    }


def main() -> None:
    global _model
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        help="Local directory path or Hugging Face Hub model ID (e.g. BAAI/bge-small-en-v1.5)",
    )
    parser.add_argument("--port", type=int, default=8098)
    args = parser.parse_args()

    print(f"Loading embedding model: {args.model} ...", flush=True)
    _model = SentenceTransformer(args.model)
    print(f"Embedding server ready on http://127.0.0.1:{args.port}/v1/embeddings", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
