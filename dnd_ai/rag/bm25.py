"""BM25: classic keyword search, the method behind most search engines.

Where embeddings match meaning, BM25 matches exact words, weighted by how
rare they are. "Grappled" appears in few chunks, so a chunk containing it
scores high; "the" appears everywhere, so it is worth almost nothing.
English only: the SRD is English, and the rewrite puts English terms in.
"""
import math
import re
from collections import Counter

import numpy as np

from dnd_ai.rag.chunker import Chunk
from dnd_ai.rag.index import Hit

# Standard BM25 settings. k1: how fast repeating a word stops adding score.
# b: how much longer chunks are penalised (0 = not at all, 1 = fully)
K1 = 1.5
B = 0.75

# Words too common to say anything about which rule is meant
STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "and", "or", "is",
    "are", "be", "it", "its", "you", "your", "i", "me", "my", "can", "do",
    "does", "how", "what", "when", "if", "with", "this", "that", "while",
}


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without stopwords.

    "Grappled [Condition]: Your Speed is 0." -> ["grappled", "condition", "speed", "0"]
    """
    # [a-z0-9]+ = a run of letters or digits, so spaces and punctuation split
    # words; lower() first, or [a-z] would drop capital letters
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


class BM25Index:
    """Keyword index over chunks (headings included), searched with BM25."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [tokenize(c.embed_text()) for c in chunks]
        self.term_counts = [Counter(doc) for doc in docs]  # word -> times, per chunk
        self.lengths = [len(doc) for doc in docs]
        self.average_length = sum(self.lengths) / len(docs)

        # Document frequency: in how many chunks each word appears (once per chunk)
        doc_freq = Counter(word for counts in self.term_counts for word in counts)

        # Inverse document frequency: the rarer a word, the more it says about which
        # chunk is meant. The +0.5s keep it finite, the +1 keeps it above 0
        self.idf = {word: math.log((len(chunks) - doc_freq[word] + 0.5) / (doc_freq[word] + 0.5) + 1)
                    for word in doc_freq}

    def score(self, query: str) -> np.ndarray:
        """One BM25 score per chunk for the query."""
        scores = np.zeros(len(self.chunks))
        for word in set(tokenize(query)):
            idf = self.idf.get(word)
            if idf is None:
                continue  # a word no chunk contains can't help
            # tf * (K1 + 1) / (tf + K1 * ...) grows with tf but levels off, so repeating
            # a word helps less each time; dl / average_length scales it down for long
            # chunks (B sets how much). Words add up, so +=
            for i in range(len(self.chunks)):
                tf = self.term_counts[i][word]
                dl = self.lengths[i]
                if tf == 0:
                    continue
                scores[i] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / self.average_length))
        return scores

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The k chunks with the highest BM25 score (only those above 0)."""
        scores = self.score(query)
        best = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]
