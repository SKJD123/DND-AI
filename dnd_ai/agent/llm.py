MODEL = "qwen2.5:7b"

# Lower temperature = less randomness, so the model sticks closer to the facts
TEMPERATURE = 0.3


def ollama_chat(messages: list[dict], tools: list[dict]) -> dict:
    """Send the conversation to Ollama and return the reply as a plain dict.

    The loop only ever sees this dict format, so tests can swap in a fake.
    """
    import ollama  # imported here so tests can run without Ollama installed

    message = ollama.chat(
        model=MODEL,
        messages=messages,
        tools=tools,
        options={"temperature": TEMPERATURE},
    ).message
    return {
        "role": "assistant",
        "content": message.content or "",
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
