import re

from dnd_ai.agent.loop import ChatFn

# Chosen from evals/narration_eval.py: 100% story match and no numbers,
# against 95% and 35% for qwen2.5:7b with the same fixes
MODEL = "qwen3:8b"

# Lower temperature = less randomness, so the model sticks closer to the facts
TEMPERATURE = 0.3


def make_ollama_chat(model: str = MODEL, temperature: float = TEMPERATURE) -> ChatFn:
    """Build a chat function for one Ollama model.

    The loop only ever sees the plain dict it returns, so tests can swap in a fake.
    """

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        import ollama  # imported here so tests can run without Ollama installed

        extra = {}
        if model.startswith("qwen3"):
            extra["think"] = False  # Qwen 3 "thinks" out loud unless told not to

        message = ollama.chat(
            model=model,
            messages=messages,
            tools=tools,
            options={"temperature": temperature},
            **extra,
        ).message

        # Drop any <think>...</think> block that slips into the reply
        content = re.sub(r"<think>.*?</think>", "", message.content or "", flags=re.S)
        return {
            "role": "assistant",
            "content": content.strip(),
            "tool_calls": [
                {
                    "function": {
                        "name": call.function.name,
                        "arguments": dict(call.function.arguments),
                    }
                }
                for call in (message.tool_calls or [])
            ],
        }

    return chat


# The default chat function used by the game
ollama_chat = make_ollama_chat()
