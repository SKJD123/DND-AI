import json
import random
import re
from dataclasses import asdict

from dnd_ai.agent.initiative import HIDE_DC, begin_combat
from dnd_ai.agent.language import SPELL_LOCAL_NAMES
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.state import GameState
from dnd_ai.agent.table import Refusal, TableEvent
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
                "on trying anyway - then narrate the attempt failing. Never make up "
                "a rule: if you aren't sure the rules forbid it, call lookup_rule "
                "first. Spells can be cast at objects or empty space (cast_spell with "
                "target 'none')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "One short sentence telling the "
                               "player why not, in their language (it is shown to them)"},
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
                "applies the damage. Use the spell's English name. Only cast the "
                "exact spell the player named: if they don't know it, call "
                "not_possible - never cast a different spell instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "spell": {"type": "string", "description": "e.g. Fire Bolt"},
                    "target": {"type": "string", "description": "The enemy's name, or "
                               "'none' to cast it at an object or empty space"},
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
    state.events.append(RollEvent(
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


# Things a player may aim at that aren't creatures. "对墙连续释放两次燃烧之手"
# was cast at the goblin instead: it started a fight the player never chose
OBJECT_WORDS = ("墙", "地面", "地上", "天花板", "空中", "门", "楼梯", "柱子", "石头",
                "wall", "walls", "floor", "ground", "ceiling", "air", "door", "stairs",
                "pillar", "rock")


def aims_at_object(state: GameState) -> bool:
    """Did the player name an object as the target, and no enemy?

    Naming no target at all ("放火焰箭") still means the enemy: with one enemy
    in sight that's how people talk. English words count whole ("air" is not
    in "stairs"), Chinese ones anywhere.
    """
    said = state.player_words.lower()
    if not said:
        return False
    names = [*state.enemies, *state.enemy_aliases]
    if any(name.lower() in said for name in names):
        return False
    english = set(re.findall(r"[a-z]+", said))
    return any(word in english if word.isascii() else word in said for word in OBJECT_WORDS)


def handle_attack(state: GameState, args: dict, rng) -> dict:
    if aims_at_object(state):
        raise ValueError(f"The player aimed at an object, not at {args['target']}: "
                         f"don't attack it; narrate what they do instead.")
    # Small spelling differences in the name should not make an attack fail
    name = find_enemy(state, args["target"])
    target = state.enemies[name]

    # An enemy that ran away is no longer a valid target
    if name in state.fled:
        raise Refusal(f"{name} has fled and can't be attacked", "target_fled", target=name)
    if target.hp == 0:
        raise Refusal(f"{name} is already down", "target_down", target=name)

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
    state.events.append(RollEvent(
        state.player.name, "attack", "1d20", roll.rolls, roll.total - roll.roll, roll.total,
        detail=f"vs {name}: {outcome}" + (" (advantage)" if advantage else ""),
    ))
    if roll.hit:
        dice_count = state.weapon.dice_count * (2 if roll.critical else 1)
        sneak = state.player.sneak_attack_dice * (2 if roll.critical else 1) if result.sneak_attack else 0
        dice = f"{dice_count}d{state.weapon.dice_sides}" + (f"+{sneak}d6" if sneak else "")
        state.events.append(RollEvent(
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
    # None left is the player's problem; a wrong item name is the DM's to fix
    if args["item"] in HEALING_ITEMS and state.inventory.count(args["item"]) == 0:
        raise Refusal(f"No {args['item']} left", "no_item", item=args["item"])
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


def names_spell(words: str, spell: str) -> bool:
    """Does the player's message name this spell, in English or their own word?

    Spaces and case don't matter: "firebolt", "Fire bolt" and "火焰箭" all name Fire Bolt.
    """
    said = words.lower().replace(" ", "")
    names = [spell, SPELL_LOCAL_NAMES.get(spell, "")]
    return any(name and name.lower().replace(" ", "") in said for name in names)


# Where a spell comes from, as a bare fact: Burning Hands was once told as the
# goblin's own hands catching fire. Not a sentence: given "a thin sheet of
# flame fans out from the caster's own hands", every story copied it, and a
# Chinese one even kept the English word ("一道火焰 streak")
SPELL_SOURCE = {
    # "caster" is game jargon: "caster's hands" still got told as the goblin's
    "Burning Hands": "player's hands (you)",
}
# A rule with nothing in it to copy: an earlier note's "chars and smokes"
# turned up word for word in the stories
DAMAGE_NOTE = "Wounds must fit damage_type: fire never cuts or bleeds. No lasting changes."



# What the DM may pass as the target of a spell cast at no creature
NO_TARGET = {"", "none", "nothing", "object", "air"}


# "再来一次" names no spell, but it means the last one. Only these words count,
# so a vague "attack it" still can't become whatever spell the DM picks
REPEAT_WORDS = ("再来", "再一次", "再放", "再施放", "再释放", "again", "repeat", "once more",
                "same spell")


def asks_again(state: GameState, spell: str) -> bool:
    """Is the player asking to cast the spell they cast last, without naming it?"""
    said = state.player_words.lower()
    return spell == state.last_spell and any(word in said for word in REPEAT_WORDS)


def handle_cast_spell(state: GameState, args: dict, rng) -> dict:
    """Check the spell can be cast, cast it, and spend the slot."""
    player = state.player
    if not player.known_spells:
        raise Refusal(f"{player.name} can't cast spells", "cannot_cast")
    # What the player can actually cast, offered when a spell is refused
    castable = [s for s in player.known_spells if s in state.spellbook] or player.known_spells
    # The English name or the player's own word for it ("火焰箭")
    known = {name.lower(): name for name in player.known_spells}
    known.update({SPELL_LOCAL_NAMES[name]: name for name in player.known_spells
                  if name in SPELL_LOCAL_NAMES})
    name = known.get(args["spell"].strip().lower())
    if name is None:
        # "Fix the call and try again" must not mean "cast another spell": the
        # DM once turned a Fireball the wizard doesn't know into a Fire Bolt
        raise Refusal(
            f"{player.name} doesn't know {args['spell']}, so it is NOT cast. Do not "
            f"cast a different spell instead: tell the player they don't know it "
            f"(known: {', '.join(player.known_spells)}).",
            "spell_unknown", known=castable)
    # A rule, not the model's judgement: cast only a spell the player named.
    # Asked for 闪电束 (Lightning Bolt), the DM cast Fire Bolt instead - twice
    # in two tries, despite the prompt saying never to
    if state.player_words and not (names_spell(state.player_words, name)
                                   or asks_again(state, name)):
        raise Refusal(
            f"The player didn't name {name}, so it is NOT cast. Don't pick a spell "
            f"for them: tell them what they can cast and ask which one they mean "
            f"(known: {', '.join(player.known_spells)}).",
            "spell_not_named", known=castable)
    if name not in state.spellbook:  # known, but the game can't cast it yet
        raise Refusal(f"{name} isn't supported by the game yet",
                      "spell_unsupported", spell=name, known=castable)
    spell = state.spellbook[name]
    if spell.level > 0 and player.spell_slots.get(spell.level, 0) == 0:
        raise Refusal(f"No level {spell.level} spell slots left", "no_slots", level=spell.level)

    # At a wall, at the air: the spell goes off and the slot is spent, but no
    # creature is affected. The DM once refused this with a rule it made up
    # ("this spell only works on living things")
    if args.get("target", "").strip().lower() in NO_TARGET:
        if spell.level > 0:
            player.spell_slots[spell.level] -= 1
        state.last_spell = name
        # "at no creature" was read as "no target": the story said the wizard
        # called the spell back, while the slot was already spent. Say it plainly
        return {
            "summary": f"The spell IS cast and the slot is spent: {player.name}'s {name} "
                       f"hits an object or empty space, and no creature is harmed. "
                       f"Describe it going off.",
            "damage": 0,
            "slots_left": dict(player.spell_slots),
            "damage_type": spell.damage_type,
            "comes_from": SPELL_SOURCE.get(name, ""),
        }

    if aims_at_object(state):
        raise ValueError(f"The player aimed at an object, not at {args['target']}: "
                         f"cast it with target 'none'.")
    target_name = find_enemy(state, args["target"])
    if target_name in state.fled:
        raise Refusal(f"{target_name} has fled and can't be targeted",
                      "target_fled", target=target_name)
    target = state.enemies[target_name]
    if target.hp == 0:
        raise Refusal(f"{target_name} is already down", "target_down", target=target_name)

    # Casting at an enemy is an attack: it starts combat and gives you away
    begin_combat(state, rng, surprise=state.player_hidden)
    state.player_hidden = False
    result = resolve_spell(spell, player, target, rng=rng)
    if spell.level > 0:
        player.spell_slots[spell.level] -= 1
    state.last_spell = name

    # Open dice for the player's rolls; the target's save is the DM's roll
    if result.attack is not None:
        roll = result.attack
        state.events.append(RollEvent(
            player.name, "spell attack", "1d20", roll.rolls, roll.total - roll.roll, roll.total,
            detail=f"{name} vs {target_name}: {'HIT' if roll.hit else 'MISS'}"))
    if result.save is not None:
        save = result.save
        state.events.append(RollEvent(
            target_name, "save", "1d20", [save.roll], save.modifier, save.total, visible=False,
            detail=f"{spell.save_ability} vs DC {spell_save_dc(player)}: "
                   f"{'success' if save.success else 'failure'}"))
    if result.damage_rolls:
        rolled = sum(result.damage_rolls) + spell.bonus
        detail = name
        if rolled != result.damage:  # a successful save: half, or nothing
            detail += f", target takes {result.damage} after its save"
        state.events.append(RollEvent(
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
        "damage_type": spell.damage_type,
        "comes_from": SPELL_SOURCE.get(name, ""),
        "note": DAMAGE_NOTE,
    }


def handle_not_possible(state: GameState, args: dict, rng) -> dict:
    """Mark the action as refused, so the round doesn't move on."""
    state.action_refused = True
    # The player hears it in the code's words; the DM's reason fills the gap.
    # A refusal from the rules (e.g. cast_spell) is more exact, so it stays
    if state.refusal is None:
        state.refusal = TableEvent("refused", {"reason": "not_possible",
                                               "text": args.get("reason", "")})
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

# One Action per turn: attacking and casting a spell each use it. Drinking a
# potion is a Bonus Action in the 2024 rules, so use_item is not on this list
ONE_ACTION = {"attack", "cast_spell"}


def execute_tool(state: GameState, name: str, args: dict, rng=random) -> str:
    """Run one tool call and return its result as a JSON string.

    Never raises: any problem is returned as {"error": ...} for the model to read.
    """
    # A tool the model made up
    if name not in HANDLERS:
        return json.dumps({"error": f"Unknown tool: {name}. Choose from {list(HANDLERS)}"},
                          ensure_ascii=False)

    # The rules allow one Action a turn. A Fire Bolt was once followed by a
    # dagger attack in the same turn. This is the DM's mistake, so the player
    # isn't told; the DM is told to narrate only what already happened
    # Only in combat: outside it there are no turns, and "cast it twice at the
    # wall" is just two casts, one after the other (each spending its slot)
    if name in ONE_ACTION and state.action_used and state.in_combat:
        return json.dumps({"error": f"{state.player.name} already used their action this turn "
                                    f"({state.action_used}). Nothing else happens: narrate only "
                                    f"that action's result."}, ensure_ascii=False)

    # Bad arguments become an error message the model can fix
    try:
        result = HANDLERS[name](state, args, rng)
    except Refusal as refusal:
        # The rules said no: the DM reads why, the player is told by the code
        state.refusal = refusal.event
        return json.dumps({"error": str(refusal)}, ensure_ascii=False)
    except (ValueError, KeyError) as error:
        return json.dumps({"error": str(error)}, ensure_ascii=False)

    if name in ONE_ACTION:
        state.action_used = name
    # ensure_ascii=False keeps Chinese as Chinese, not \u escapes the model must decode
    return json.dumps(result, ensure_ascii=False)
