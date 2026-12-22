"""Turn text into vectors (embeddings) with a local Ollama model.

An embedding is a list of numbers where texts with similar meaning get
vectors pointing in similar directions, even across languages.
"""
from typing import Callable

import numpy as np

# Multilingual: a Chinese question lands near the English rule it asks about
EMBED_MODEL = "bge-m3"

# Takes a batch of texts, returns one vector per text (same order)
EmbedFn = Callable[[list[str]], list[list[float]]]


def make_ollama_embed(model: str = EMBED_MODEL) -> EmbedFn:
    """An EmbedFn backed by Ollama. Run `ollama pull bge-m3` once first."""
    import ollama  # imported here so tests never need Ollama

    def embed(texts: list[str]) -> list[list[float]]:
        return ollama.embed(model=model, input=texts)["embeddings"]

    return embed


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1, so a dot product equals cosine similarity.

    [[3, 4]] -> [[0.6, 0.8]]
    """
    # keepdims=True keeps the lengths as a column (n, 1), so NumPy divides
    # each row by its own length instead of each column
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / lengths


def embed_in_batches(texts: list[str], embed: EmbedFn, batch_size: int = 32) -> np.ndarray:
    """Embed many texts a batch at a time; returns normalized float32 rows."""
    # One request per batch: fewer round trips than one per text, and smaller
    # than all at once (8 GB of VRAM). The last slice may be short; that's fine
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = embed(texts[start:start + batch_size])
        rows.extend(batch)  # extend, not append: add each vector, not the batch
    # float32 halves the memory of the default float64, plenty for embeddings
    return normalize(np.array(rows, dtype=np.float32))

