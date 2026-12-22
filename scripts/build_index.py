"""Embed data/srd/chunks.jsonl with bge-m3 into data/srd/index/.

Run once after build_chunks (needs `ollama pull bge-m3` and Ollama running):
    python -m scripts.build_index
"""
import json
import time

from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.embed import make_ollama_embed
from dnd_ai.rag.index import build_index, save_index
from scripts.build_chunks import CHUNKS_PATH
from scripts.ask import INDEX_DIR


def main():
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(row)) for row in f]

    start = time.perf_counter()
    index = build_index(chunks, make_ollama_embed())
    seconds = time.perf_counter() - start

    save_index(index, INDEX_DIR)
    rows, dims = index.vectors.shape
    print(f"{rows} chunks x {dims} dimensions in {seconds:.0f}s -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
