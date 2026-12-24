"""The rulebook the AI DM can search: all of the RAG pipeline behind one call.

It uses the setup the retrieval eval chose (expand: hit@5 87%, MRR 0.75 on
62 questions): rewrite the question into rules terms, search with the
question and the rewrite together.
"""
from pathlib import Path
from typing import Callable

from dnd_ai.agent.llm import make_ollama_chat
from dnd_ai.rag.embed import EmbedFn, make_ollama_embed
from dnd_ai.rag.index import Hit, VectorIndex, load_index, search
from dnd_ai.rag.rewrite import QueryRewriter, expand_query

INDEX_DIR = Path("data/srd/index")

# How many chunks the DM reads per question: enough to usually include the
# right one, few enough to keep the prompt short for an 8B model
TOP_K = 4


class RuleBook:
    """Called like a function: question in, best SRD chunks out."""

    def __init__(self, index: VectorIndex, embed: EmbedFn,
                 rewrite: Callable[[str], str], k: int = TOP_K):
        self.index = index
        self.embed = embed
        self.rewrite = rewrite
        self.k = k

    def __call__(self, question: str) -> list[Hit]:
        # expand (the eval's choice): the player's words keep their meaning,
        # the rewrite adds the rules terms. expand_query returns a new string,
        # so keep it - the question itself is unchanged
        query = expand_query(question, self.rewrite(question))
        return search(self.index, query, self.embed, k=self.k)


def load_rulebook(index_dir: Path = INDEX_DIR) -> RuleBook:
    """The real rulebook: the saved index, bge-m3 and a qwen3 rewriter.

    Raises FileNotFoundError if the index hasn't been built yet
    (python -m scripts.build_index).
    """
    index = load_index(index_dir)
    rewriter = QueryRewriter(make_ollama_chat(temperature=0, max_tokens=60))
    return RuleBook(index, make_ollama_embed(), rewriter)
