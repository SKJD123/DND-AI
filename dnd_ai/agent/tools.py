import json
import random
from dataclasses import asdict

from dnd_ai.agent.initiative import HIDE_DC, begin_combat
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.state import GameState
from dnd_ai.rules.attack import perform_attack
from dnd_ai.rules.checks import SKILL_ABILITY, roll_check
from dnd_ai.rules.health import condition_of
from dnd_ai.rules.inventory import HEALING_ITEMS, use_item
from dnd_ai.rules.spells import resolve_spell, spell_attack_bonus, spell_save_dc

# The menu the LLM sees: one schema per tool
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "roll_check",
            "description": (
                "Roll a skill check for the player when an action's outcome is "
                "uncertain. Never invent a result yourself. A stealth check that "
                "fails while enemies are near starts combat automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": sorted(SKILL_ABILITY)},
                    "dc": {
                        "type": "integer",
                        "description": "5 easy, 10 medium, 15 hard, 20 very hard",
                    },
                },
                "required": ["skill", "dc"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "attack",
            "description": "The player attacks an enemy with their weapon.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "The enemy's name"},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_item",
            "description": "The player uses a healing item from their inventory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item": {"type": "string", "enum": sorted(HEALING_ITEMS)},
                },
                "required": ["item"],
            },
        },
    },
]


TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "start_combat",
            "description": (
                "Start combat when enemies notice the player and become hostile, "
                "e.g. after a failed stealth check. Enemies then act every round."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    }
)


TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "lookup_rule",
            "description": (
                "Look up how a D&D rule works in the System Reference Document (SRD). "
                "Use it whenever the player asks about a rule, and before ruling on "
                "anything you are unsure of. Answer only from the text it returns and "
                "cite the page, e.g. (SRD p.182). If nothing relevant comes back, say "
                "the SRD doesn't cover it; never make a rule up."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The rule question, in the player's own words (any language)",
                    },
                },
                "required": ["question"],
            },
        },
    }
)

TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "not_possible",
            "description": (
                "The player asked for something their character cannot do at all, "
                "e.g. casting a spell without being a spellcaster, or using an item "
                "they don't have. Call this instead of narrating an attempt: their "
                "turn is not used. Do NOT call it if the player explicitly insists "
                "on trying anyway - then narrate the attempt failing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Why the character can't, in a few words"},
                },
                "required": ["reason"],
            },
        },
    }
)

TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "cast_spell",
            "description": (
                "The player casts a damage spell they know at one enemy. The code "
                "checks they know it and have a spell slot, rolls everything and "
                "applies the damage. Use the spell's English name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "spell": {"type": "string", "description": "e.g. Fire Bolt"},
                    "target": {"type": "string", "description": "The enemy's name"},
                },
                "required": ["spell", "target"],
            },
        },
    }
)

# Long rules are cut so four of them still fit comfortably in the prompt
MAX_RULE_CHARS = 1200
NO_RULES_FOUND = "Nothing found in the SRD. Tell the player the SRD doesn't cover this."


# Each handler takes the game state, the model's arguments and the dice,
# and returns a plain dict that can be turned into JSON.
def handle_roll_check(state: GameState, args: dict, rng) -> dict:
    result = roll_check(state.player, args["skill"], args["dc"], rng=rng)
    output = asdict(result)
    state.rolls.append(RollEvent(
        state.player.name, "check", "1d20", [result.roll], result.modifier, result.total,
        detail=f"{args['skill']} vs DC {args['dc']}: {'success' if result.success else 'failure'}",
    ))

    # Hiding is a rule: only a stealth total of HIDE_DC or more counts,
    # whatever DC the model chose for the check
    if args["skill"] == "stealth":
        state.player_hidden = result.total >= HIDE_DC
        output["hidden"] = state.player_hidden

        # Failing to sneak past hostile enemies means they spot you. That is a
        # rule, so the code marks it; the round then starts combat the same
        # way as any other time the player is noticed
        if not state.player_hidden and not state.in_combat and state.active_enemies():
            state.player_noticed = True
            output["noticed"] = True

    return output


def find_enemy(state: GameState, name: str) -> str:
    """Return the enemy's real name, ignoring case and spaces.

    "goblin" -> "Goblin"; an alias works too: "哥布林" -> "Goblin".
    """
    wanted = name.strip().lower()
    for real_name in state.enemies:
        if real_name.lower() == wanted:
            return real_name
    # The player (and so the model) may use another language's name
    for alias, real_name in state.enemy_aliases.items():
        if alias.lower() == wanted:
            return real_name
    # The model only knows names, so list the real ones if it guesses wrong
    raise ValueError(f"Unknown target: {name}. Use the exact name, one of "
                     f"{list(state.enemies)}, and call the tool again")


def handle_attack(state: GameState, args: dict, rng) -> dict:
    # Small spelling differences in the name should not make an attack fail
    name = find_enemy(state, args["target"])
    target = state.enemies[name]

    # An enemy that ran away is no longer a valid target
    if name in state.fled:
        raise ValueError(f"{name} has fled and can't be attacked")
    if target.hp == 0:
        raise ValueError(f"{name} is already down")

    # Attacking starts combat; attacking from hiding means the enemies are surprised
    begin_combat(state, rng, surprise=state.player_hidden)

    # Read the hidden state first, then clear it: attacking gives the player away
    advantage = state.player_hidden
    result = perform_attack(state.player, target, state.weapon, rng=rng,
                            advantage=advantage)
    state.player_hidden = False

    # Open dice: the player's own attack and damage rolls
    roll = result.attack
    outcome = ("CRITICAL HIT" if roll.critical else "HIT") if roll.hit else "MISS"
    state.rolls.append(RollEvent(
        state.player.name, "attack", "1d20", roll.rolls, roll.total - roll.roll, roll.total,
        detail=f"vs {name}: {outcome}" + (" (advantage)" if advantage else ""),
    ))
    if roll.hit:
        dice_count = state.weapon.dice_count * (2 if roll.critical else 1)
        sneak = state.player.sneak_attack_dice * (2 if roll.critical else 1) if result.sneak_attack else 0
        dice = f"{dice_count}d{state.weapon.dice_sides}" + (f"+{sneak}d6" if sneak else "")
        state.rolls.append(RollEvent(
            state.player.name, "damage", dice, result.damage_rolls,
            result.damage - sum(result.damage_rolls), result.damage,
            detail="(Sneak Attack)" if result.sneak_attack else "",
        ))

    # A plain-English summary, with the real weapon, leaves nothing to invent
    attack = f"{state.player.name} attacks {name} with a {state.weapon.name.lower()}"
    if advantage:
        attack += " from hiding, with advantage"
    if result.attack.hit:
        extra = ", including Sneak Attack" if result.sneak_attack else ""
        summary = f"{attack} and HITS for {result.damage} damage{extra}."
    else:
        summary = f"{attack} and MISSES. No damage is dealt."

    # Send only what the model needs to tell the story, plus the dice for the player
    return {
        "summary": summary,
        "rolls": result.attack.rolls,
        "roll": result.attack.roll,
        "attack_total": result.attack.total,
        "advantage": advantage,
        "sneak_attack": result.sneak_attack,
        "hit": result.attack.hit,
        "critical": result.attack.critical,
        "damage": result.damage,
        "damage_rolls": result.damage_rolls,
        # How the enemy looks, not its HP: the DM describes wounds, it doesn't
        # read out numbers the players' characters couldn't know
        "target_condition": condition_of(target),
        "target_down": result.target_down,
    }


def handle_use_item(state: GameState, args: dict, rng) -> dict:
    use_item(state.player, state.inventory, args["item"])
    return {"hp": state.player.hp, "max_hp": state.player.max_hp}


def handle_start_combat(state: GameState, args: dict, rng) -> dict:
    # The enemies noticed the player, so nobody is surprised and nobody is hidden
    state.player_hidden = False
    begin_combat(state, rng)
    return {"in_combat": True, "initiative": state.initiative}


def handle_lookup_rule(state: GameState, args: dict, rng) -> dict:
    """Search the SRD and return the rule text with where it came from."""
    # No rulebook: execute_tool turns the ValueError into an error for the model
    if state.rulebook is None:
        raise ValueError("No rulebook is loaded, so rules can't be looked up")

    # Only what the model needs: where the rule is (to cite it) and its text,
    # cut short so four rules still fit. The search score is left out
    results = [
        {
            "source": " > ".join(hit.chunk.path),
            "page": hit.chunk.page_start,
            "text": hit.chunk.text[:MAX_RULE_CHARS],
        }
        for hit in state.rulebook(args["question"])
    ]

    output = {"question": args["question"], "results": results}
    # Only when nothing was found: say plainly not to make a rule up
    if not results:
        output["note"] = NO_RULES_FOUND
    return output


def handle_cast_spell(state: GameState, args: dict, rng) -> dict:
    """Check the spell can be cast, cast it, and spend the slot."""
    player = state.player
    if not player.known_spells:
        raise ValueError(f"{player.name} can't cast spells")
    known = {name.lower(): name for name in player.known_spells}
    name = known.get(args["spell"].strip().lower())
    if name is None:
        raise ValueError(f"{player.name} doesn't know {args['spell']}. Known: {player.known_spells}")
    if name not in state.spellbook:  # known, but the game can't cast it yet
        raise ValueError(f"{name} isn't supported by the game yet")
    spell = state.spellbook[name]
    if spell.level > 0 and player.spell_slots.get(spell.level, 0) == 0:
        raise ValueError(f"No level {spell.level} spell slots left")

    target_name = find_enemy(state, args["target"])
    if target_name in state.fled:
        raise ValueError(f"{target_name} has fled and can't be targeted")
    target = state.enemies[target_name]
    if target.hp == 0:
        raise ValueError(f"{target_name} is already down")

    # Casting at an enemy is an attack: it starts combat and gives you away
    begin_combat(state, rng, surprise=state.player_hidden)
    state.player_hidden = False
    result = resolve_spell(spell, player, target, rng=rng)
    if spell.level > 0:
        player.spell_slots[spell.level] -= 1

    # Open dice for the player's rolls; the target's save is the DM's roll
    if result.attack is not None:
        roll = result.attack
        state.rolls.append(RollEvent(
            player.name, "spell attack", "1d20", roll.rolls, roll.total - roll.roll, roll.total,
            detail=f"{name} vs {target_name}: {'HIT' if roll.hit else 'MISS'}"))
    if result.save is not None:
        save = result.save
        state.rolls.append(RollEvent(
            target_name, "save", "1d20", [save.roll], save.modifier, save.total, visible=False,
            detail=f"{spell.save_ability} vs DC {spell_save_dc(player)}: "
                   f"{'success' if save.success else 'failure'}"))
    if result.damage_rolls:
        rolled = sum(result.damage_rolls) + spell.bonus
        detail = name
        if rolled != result.damage:  # a successful save: half, or nothing
            detail += f", target takes {result.damage} after its save"
        state.rolls.append(RollEvent(
            player.name, "damage", f"{spell.dice_count}d{spell.dice_sides}", result.damage_rolls,
            spell.bonus, rolled, detail=detail))

    if result.save is not None:
        outcome = (f"{target_name} resists" if result.save.success else f"{target_name} fails to resist")
        outcome += f" and takes {result.damage} damage." if result.damage else " and takes no damage."
    elif result.attack is not None and not result.attack.hit:
        outcome = "it MISSES. No damage is dealt."
    else:
        outcome = f"it HITS for {result.damage} damage."
    return {
        "summary": f"{player.name} casts {name} at {target_name}: {outcome}",
        "damage": result.damage,
        "target_condition": condition_of(target),
        "target_down": result.target_down,
        "slots_left": dict(player.spell_slots),
    }


def handle_not_possible(state: GameState, args: dict, rng) -> dict:
    """Mark the action as refused, so the round doesn't move on."""
    state.action_refused = True
    return {
        "refused": True,
        "reason": args.get("reason", ""),
        "note": "Nothing happened and the player's turn is NOT used. Tell them "
                "plainly why they can't, and ask what they do instead.",
    }


# Maps each tool name to the Python function that runs it
HANDLERS = {
    "roll_check": handle_roll_check,
    "attack": handle_attack,
    "use_item": handle_use_item,
    "start_combat": handle_start_combat,
    "lookup_rule": handle_lookup_rule,
    "not_possible": handle_not_possible,
    "cast_spell": handle_cast_spell,
}

# Tools that are the player DOING something in the game. If every one of them
# failed this turn (e.g. using an item they don't have), nothing happened
ACTION_TOOLS = {"attack", "use_item", "roll_check", "start_combat", "cast_spell"}


def execute_tool(state: GameState, name: str, args: dict, rng=random) -> str:
    """Run one tool call and return its result as a JSON string.

    Never raises: any problem is returned as {"error": ...} for the model to read.
    """
    # A tool the model made up
    if name not in HANDLERS:
        return json.dumps({"error": f"Unknown tool: {name}. Choose from {list(HANDLERS)}"},
                          ensure_ascii=False)

    # Bad arguments become an error message the model can fix
    try:
        result = HANDLERS[name](state, args, rng)
    except (ValueError, KeyError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)

    # ensure_ascii=False keeps Chinese as Chinese, not \u escapes the model must decode
    return json.dumps(result, ensure_ascii=False)
