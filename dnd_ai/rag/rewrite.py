"""Query rewriting: turn a player's question into the words the rules use.

Players say "grabbed" or "被擒抱"; the SRD says "Grappled". An LLM that knows
D&D can bridge that gap before we search, in any language.
"""
from dnd_ai.agent.loop import ChatFn

# The examples are deliberately NOT questions from the retrieval eval, so the
# prompt can't simply memorise the answers it is tested on
REWRITE_PROMPT = """You turn a D&D player's question into a search query for the
D&D 5e (2024 rules) System Reference Document. The player may write in any language.

Reply with ONE line in English: at most 4 official rules terms the answer would
use (conditions, actions, class features, spells, items, rules), the most
important term first. No explanation, no quotes, no other lines.

The examples below only show the format. Never copy their words unless the
question is about the same thing.

Examples:
可以骑着马战斗吗 -> Mounted Combat, mount, controlled mount
how much stuff can my character carry -> Carrying Capacity, Strength, Encumbered
我想换掉准备好的法术 -> Preparing Spells, changing prepared spells"""


def clean_query(text: str, fallback: str) -> str:
    """Keep only the query from a model reply; fall back if nothing is left.

    '"Grappled condition, Speed"\n(because...)' -> 'Grappled condition, Speed'
    """
    # Models add extras: blank lines, quotes, a line of explanation. The query
    # is the first line that still has something in it once those are removed
    for line in text.splitlines():
        # strip() spaces, then quote marks (straight and curly), then spaces
        # again, so ' "Grappled" ' and '"" ' both clean up properly
        line = line.strip().strip('"“”\'').strip()
        if line:
            return line
    return fallback  # nothing usable: search with the player's own words


def expand_query(question: str, rewritten: str) -> str:
    """The original question plus the rewritten terms, one per line.

    Keeps the player's own meaning in the search, in case the rewrite drifts.
    """
    # A rewrite that only repeats the question adds nothing, so don't search
    # the same words twice
    if rewritten.strip().lower() == question.strip().lower():
        return question
    return question + "\n" + rewritten


class QueryRewriter:
    """Rewrites questions with an LLM, remembering every rewrite it made.

    Called like a function (thanks to __call__), so it fits anywhere a
    `str -> str` function is expected, while `seen` keeps a log for the eval.
    """

    def __init__(self, chat: ChatFn):
        self.chat = chat
        self.seen: dict[str, str] = {}  # question -> rewritten query

    def __call__(self, question: str) -> str:
        # Cache: the eval asks each question in several setups; one model call
        # per question keeps the run fast and the setups using the same rewrite
        if question in self.seen:
            return self.seen[question]

        messages = [
            {"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": question},
        ]
        reply = self.chat(messages, [])  # no tools: we only want text back
        query = clean_query(reply["content"], fallback=question)

        self.seen[question] = query
        return query
