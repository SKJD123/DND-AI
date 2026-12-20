"""Shared fakes for tests that involve the dice or the LLM."""


class SequenceDice:
    """Fake dice that roll the given values in order."""

    def __init__(self, *values):
        self.values = list(values)

    def randint(self, a, b):
        return self.values.pop(0)


class FakeLLM:
    """Plays back scripted replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []  # a copy of the messages it saw on each call
        self.tools_seen = []  # the tools it was offered on each call

    def __call__(self, messages, tools):
        self.calls.append(list(messages))
        self.tools_seen.append(tools)
        return self.replies.pop(0)


def text(content):
    return {"role": "assistant", "content": content, "tool_calls": []}


def tool_call(name, **arguments):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}
