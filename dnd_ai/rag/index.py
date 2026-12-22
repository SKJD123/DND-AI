"""A tiny vector index: every chunk with its vector, searched by brute force.

2,000 chunks x 1,024 numbers is about 8 MB, so comparing the question with
every chunk takes about a millisecond. A vector database comes later.
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.embed import EmbedFn, embed_in_batches, normalize


@dataclass
class VectorIndex:
    """chunks[i] belongs to vectors[i]; every vector has length 1."""

    chunks: list[Chunk]
    vectors: np.ndarray  # shape (number of chunks, dimensions)


@dataclass
class Hit:
    """One search result."""

    chunk: Chunk
    score: float  # cosine similarity: 1 = same direction, 0 = unrelated


def build_index(chunks: list[Chunk], embed: EmbedFn, batch_size: int = 32) -> VectorIndex:
    """Embed every chunk (headings included) into an index."""
    vectors = embed_in_batches([c.embed_text() for c in chunks], embed, batch_size)
    return VectorIndex(chunks, vectors)


def save_index(index: VectorIndex, folder: Path) -> None:
    """Save chunks and vectors side by side, so they can't get out of step."""
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", index.vectors)
    with (folder / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for chunk in index.chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_index(folder: Path) -> VectorIndex:
    with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(row)) for row in f]
    return VectorIndex(chunks, np.load(folder / "vectors.npy"))


def search(index: VectorIndex, question: str, embed: EmbedFn, k: int = 5) -> list[Hit]:
    """The k chunks closest in meaning to the question, best first."""
    query = normalize(np.array(embed([question]), dtype=np.float32))[0]

    # (chunks, dims) @ (dims,) -> one dot product per chunk; every vector has
    # length 1, so each dot product is the cosine similarity
    scores = index.vectors @ query
    # argsort is ascending, so negate to put the best first. It gives positions,
    # which find both the chunk and its score
    best = np.argsort(-scores)[:k]
    return [Hit(index.chunks[i], float(scores[i])) for i in best]
