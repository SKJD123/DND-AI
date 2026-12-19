"""Lesson 2: one tool call, done by hand without a loop.

Run from the project folder with:  python -m scripts.first_tool_call
"""
import json
from dataclasses import asdict

import ollama

from dnd_ai.rules.character import Character
from dnd_ai.rules.checks import roll_check

MODEL = "qwen2.5:7b"

# The menu the LLM sees. It never sees the Python code, only this.
ROLL_CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "roll_check",
        "description": (
            "Roll a skill check for the player when the outcome is uncertain. "
            "Never invent a result yourself."
            "Describe results in the story; don't mention numbers, DCs or dice unless the player asks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "enum": ["stealth", "athletics", "perception"],
                },
                "dc": {
                    "type": "integer",
                    "description": "5 easy, 10 medium, 15 hard, 20 very hard",
                },
            },
            "required": ["skill", "dc"],
        },
    },
}

player = Character("Rogue", {"dex": 16, "str": 9, "wis": 12}, skills={"stealth"})

# The messages list is the LLM's only memory of the conversation
messages = [
    {
        "role": "system",
        "content": (
            "You are the Dungeon Master of a fantasy adventure. "
            "Keep replies to 2-3 sentences. "
            "When an action's outcome is uncertain, call a tool instead of deciding it."
        ),
    },
    {"role": "user", "content": "I try to lift the fallen gate."},
]

# First call: the model either answers or asks for a tool
response = ollama.chat(model=MODEL, messages=messages, tools=[ROLL_CHECK_TOOL])
print("First reply:", response.message, "\n")

if not response.message.tool_calls:
    print("No tool call. The model answered directly:")
    print(response.message.content)
    raise SystemExit

# The arguments arrive as a dict, already parsed from the model's JSON
call = response.message.tool_calls[0]
args = call.function.arguments
print(f"Tool requested: {call.function.name}({args})")

# Our code decides the outcome; errors go back to the model, not to the player
try:
    result = roll_check(player, args["skill"], args["dc"])
    tool_output = json.dumps(asdict(result))
except (ValueError, KeyError) as error:
    tool_output = json.dumps({"error": str(error)})
print("Tool result:", tool_output, "\n")

# Keep the tool call AND its result, so the model knows what it asked for
messages.append(response.message)
messages.append(
    {"role": "tool", "content": tool_output, "tool_name": call.function.name}
)

# Second call: now the model can narrate the real outcome
response = ollama.chat(model=MODEL, messages=messages, tools=[ROLL_CHECK_TOOL])
print("DM:", response.message.content)
