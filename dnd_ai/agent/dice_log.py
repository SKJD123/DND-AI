"""Turn the player's tool results into plain dice lines ("open dice").

Separate from play.py so it can be tested without running the game.
"""
import json


def describe_check(args: dict, result: dict) -> str:
    """e.g. "Stealth check: 11 + 5 = 16 vs DC 15, success (hidden)"."""
    skill = str(args.get("skill", "skill")).capitalize()
    line = (
        f"{skill} check: {result['roll']} {result['modifier']:+d} = {result['total']} "
        f"vs DC {args.get('dc', '?')}, {'success' if result['success'] else 'failure'}"
    )
    if "hidden" in result:
        line += " (hidden)" if result["hidden"] else " (not hidden)"
    return line


def describe_attack(args: dict, result: dict) -> str:
    """e.g. "Attack: 3 and 11, keep 11 (advantage) +5 = 16, HIT for 12 (Sneak Attack)"."""
    rolls = result["rolls"]
    bonus = result["attack_total"] - result["roll"]
    if len(rolls) == 2:
        how = "advantage" if result.get("advantage") else "disadvantage"
        dice = f"{rolls[0]} and {rolls[1]}, keep {result['roll']} ({how})"
    else:
        dice = str(result["roll"])
    line = f"Attack on {args.get('target', '?')}: {dice} {bonus:+d} = {result['attack_total']}, "
    if not result["hit"]:
        return line + "MISS"
    line += "CRITICAL HIT" if result["critical"] else "HIT"
    line += f" for {result['damage']} damage"
    if result.get("damage_rolls"):
        line += f" (dice {', '.join(map(str, result['damage_rolls']))})"
    if result.get("sneak_attack"):
        line += " (Sneak Attack)"
    return line


DESCRIBERS = {"roll_check": describe_check, "attack": describe_attack}


def dice_lines(new_messages: list[dict]) -> list[str]:
    """Pair each tool call with its result and describe the ones that rolled dice."""
    pending = []  # tool calls waiting for their result, in order
    lines = []
    for message in new_messages:
        for call in message.get("tool_calls") or []:
            pending.append(call["function"])
        if message["role"] == "tool":
            call = pending.pop(0) if pending else {"name": message.get("tool_name"), "arguments": {}}
            result = json.loads(message["content"])
            describe = DESCRIBERS.get(call["name"])
            # Errors rolled no dice, so there is nothing to show
            if describe and "error" not in result:
                lines.append(describe(call["arguments"], result))
    return lines
