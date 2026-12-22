"""Ask the SRD a question and see the closest chunks (English or Chinese).

    python -m scripts.ask
"""
from pathlib import Path

from dnd_ai.rag.embed import make_ollama_embed
from dnd_ai.rag.index import load_index, search

INDEX_DIR = Path("data/srd/index")


def main():
    index = load_index(INDEX_DIR)
    embed = make_ollama_embed()
    print(f"{len(index.chunks)} chunks loaded. Empty line to quit.")
    while question := input("\nQuestion: ").strip():
        for hit in search(index, question, embed):
            c = hit.chunk
            print(f"  {hit.score:.3f}  {' > '.join(c.path)} (p{c.page_start})")
            print(f"         {c.text[:100]}...")


if __name__ == "__main__":
    main()
