import random
from dataclasses import dataclass, field

from dnd_ai.agent.awareness import enemy_notices
from dnd_ai.agent.enemy_ai import choose_enemy_action
from dnd_ai.agent.initiative import (announce_turn, begin_combat, end_combat,
                                     end_round, enemies_before_player, start_round)
from dnd_ai.agent.judge import guard_player_story
from dnd_ai.agent.language import player_language
from dnd_ai.agent.loop import ChatFn, looks_like_fake_tool_call, run_turn
from dnd_ai.agent.rolls import RollEvent
from dnd_ai.agent.state import GameState
from dnd_ai.agent.table import Narration, TableEvent
from dnd_ai.agent.tools import ACTION_TOOLS
from dnd_ai.rules.attack import perform_attack, resolve_attack
from dnd_ai.rules.weapon import SHORTSWORD


# The narrator only sees this prompt and the events, not the whole conversation
NARRATOR_PROMPT = (
    "You narrate what enemies do in a fantasy adventure. You are given the final "
    "outcome of each enemy attack. Describe exactly those outcomes in 1-2 vivid "
    "sentences, speaking to the player as 'you'. If an attack MISSES, the player "
    "is not touched at all. If it HITS, the player is hurt. "
    "Describe only the attacks listed in the outcomes; never add another. "
    "Never mention numbers, dice, HP or game terms. Describe only the enemy's "
    "action and what happens to the player; never invent what the player does. "
    "Never describe lasting changes the outcome doesn't state: nobody drops a "
    "weapon, falls, flees or is knocked down."
)

# Being noticed is not an attack. With the attack prompt above, the narrator
# once wrote "a dagger cuts your shoulder, blood seeps out" for a goblin that
# had only looked up: the story said hurt, the HP said untouched
NOTICE_PROMPT = (
    "You narrate the moment an enemy in a fantasy adventure notices the player. "
    "In 1-2 vivid sentences, speaking to the player as 'you', describe the enemy "
    "spotting you and getting ready to fight: its head turning, a weapon drawn, "
    "a snarl or a shout. Nobody attacks yet: no blow is struck, no weapon touches "
    "anyone, and nobody is hurt or bleeding. "
    "Never mention numbers, dice or game terms, and never invent what the player does."
)

# One angle per narration, taken in turn, so hits don't all read alike. Chosen
# by the code, not by quoting earlier narrations (the model copied those, hit
# or miss), and in a fixed rotation so the eval stays repeatable
NARRATION_ANGLES = (
    "the sound of the clash",
    "the place around you: stone, dust, shadows",
    "the enemy's face and snarl",
    "how your own body feels it",
    "the enemy's footwork",
    "the weapon's path through the air",
)

# Angles for being noticed. "How your own body feels it" is left out on
# purpose: it is the angle that produced the invented wound
NOTICE_ANGLES = (
    "the sound that gives you away",
    "the enemy's eyes",
    "the place around you: stone, dust, shadows",
    "the enemy's weapon coming out",
)

# Tools that only look things up: a turn that used nothing else changed nothing
RULE_ONLY_TOOLS = {"lookup_rule"}

# Used when the whole conversation is sent instead (the old behaviour)
INLINE_INSTRUCTION = (
    "Narrate exactly these outcomes in 1-2 sentences. "
    "Do not change who hit or missed, and do not invent damage or weapons."
)


@dataclass
class RoundResult:
    """What happened in one round of play."""

    player_reply: str  # the DM narrating the player's action
    enemy_reply: str | None  # the DM narrating the enemies that acted after the player
    game_over: bool  # True once the player is at 0 HP
    enemy_first_reply: str | None = None  # enemies faster than the player, if any
    # Everything shown this round, in order: table talk, dice and story
    events: list = field(default_factory=list)


def living_enemies(state: GameState) -> list[str]:
    """Return the names of enemies still in the fight."""
    # Moved onto GameState so the initiative code can use it too
    return state.active_enemies()


def run_enemy_turns(
    state: GameState,
    rng=random,
    chat: ChatFn | None = None,
    names: list[str] | None = None,
) -> list[str]:
    """The given enemies (default: every living one) each take one action.

    Whether enemies act is a rule, so the code decides that. What they do is
    chosen by the model when `chat` is given; without it, they always attack.
    Returns one log line per action.
    """
    log = []
    for name in (living_enemies(state) if names is None else names):
        # The model chooses when it is given; otherwise enemies just attack
        if chat is not None:
            action = choose_enemy_action(state, name, chat)
        else:
            action = "attack"
        # A fleeing enemy leaves the fight and skips its attack
        if action == "flee":
            state.fled.add(name)
            log.append(f"{name} FLEES from the fight and is gone.")
            continue

        # An attack from the database (a real stat block) if the enemy has one,
        # otherwise the old weapon-based attack
        profile = state.enemy_attacks.get(name)
        if profile is not None:
            result = resolve_attack(profile, state.player, rng=rng)
        else:
            weapon = state.enemy_weapons.get(name, SHORTSWORD)
            result = perform_attack(state.enemies[name], state.player, weapon, rng=rng)
        weapon_name = enemy_weapon(state, name)  # "scimitar"

        # The DM's roll, behind the screen: the player learns hit or miss from
        # the story and their own HP; the numbers are kept for the DM view
        roll = result.attack
        outcome = ("CRITICAL HIT" if roll.critical else "HIT") if roll.hit else "MISS"
        state.events.append(RollEvent(
            name, "attack", "1d20", roll.rolls, roll.total - roll.roll, roll.total,
            visible=False, detail=f"vs AC {state.player.armor_class}: {outcome}",
            extra={"damage": result.damage},
        ))

        # Blunt wording and the real weapon name leave the model nothing to twist
        player = state.player
        if result.attack.hit:
            log.append(
                f"{name} attacks {player.name} with a {weapon_name} and HITS "
                f"for {result.damage} damage ({player.name} now at "
                f"{player.hp}/{player.max_hp} HP)."
            )
        else:
            log.append(
                f"{name} attacks {player.name} with a {weapon_name} and "
                f"MISSES ({player.name} takes no damage)."
            )

        # A downed player takes no more attacks
        if result.target_down:
            break
    return log


def run_enemy_phase(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    names: list[str],
    rng=random,
    focused_narration: bool = True,
    enemy_chat: ChatFn | None = None,
    narrator_chat: ChatFn | None = None,
) -> str | None:
    """Run the given enemies' turns, one at a time, and return the DM's narration.

    Each enemy's turn is announced, then it acts, then the DM tells its story,
    so a table with several enemies hears them in turn order.
    """
    stories = []
    for name in names:
        # An enemy can drop out before its turn (the player is down)
        if state.player.hp == 0 or name not in living_enemies(state):
            continue
        announce_turn(state, name)

        # The code runs the enemy's turn; the result goes in as a world event
        lines = run_enemy_turns(state, rng, chat=enemy_chat, names=[name])
        event = "Enemy turn. These outcomes are final: " + " ".join(lines)
        # Without the place, a fleeing goblin vanished "into the deep forest"
        # - from inside a tower
        if state.place:
            event += f" Place: {state.place}."
        story = narrate_event(messages, narrator_chat or chat, event, focused_narration,
                              local_names(state), state.player.name)
        state.events.append(Narration(story, about="enemy"))
        stories.append(story)

    # If the last enemy fled, combat is over straight away, not next round
    if not living_enemies(state):
        end_combat(state)
    return " ".join(stories) if stories else None


def local_names(state: GameState) -> dict[str, str]:
    """Each enemy's Chinese name, from its aliases: {"Goblin": "哥布林"}."""
    names = {}
    for alias, real in state.enemy_aliases.items():
        if real not in names and any("\u4e00" <= ch <= "\u9fff" for ch in alias):
            names[real] = alias
    return names


def count_narrations(messages: list[dict]) -> int:
    """How many world events (enemy turns, being noticed) the DM has narrated."""
    return sum(1 for m in messages if m["role"] == "system"
               and (m["content"].startswith("Enemy turn") or "NOTICES" in m["content"]))


def narrate_event(messages: list[dict], chat: ChatFn, event: str,
                  focused_narration: bool = True, names: dict[str, str] | None = None,
                  player: str | None = None, prompt: str = NARRATOR_PROMPT,
                  angles: tuple[str, ...] = NARRATION_ANGLES) -> str:
    """Have the DM narrate a world event, and keep both in the history.

    `prompt` and `angles` say what kind of event it is: an enemy's attacks by
    default, NOTICE_PROMPT / NOTICE_ANGLES for being spotted.
    """
    # No tools during narration, so the model cannot act on the enemies' turn
    # The narrator never sees the player's words, so tell it their language
    language = player_language(messages)

    # The event names enemies in English; give the narrator the player's own
    # word for them, or it guesses (a goblin became a "矮人", a dwarf)
    name_hint = ""
    if language == "Chinese" and names:
        name_hint = " Call them: " + ", ".join(f"{real} = {local}" for real, local in names.items()) + "."
    # The event names the player too ("Rogue"); left alone, the narrator wrote
    # "罗格", "盗贼", even "游侠" (a ranger!). The player is always "you"
    if player:
        you = "你" if language == "Chinese" else "you"
        name_hint += f" {player} is the player: always call them {you}."
    if language == "Chinese":
        language = "Simplified Chinese"  # one narration came out in traditional characters

    if focused_narration:
        # The focused narrator sees no history, so without help it describes
        # every hit the same way: give each narration a different angle
        angle = angles[count_narrations(messages) % len(angles)]
        system = (f"{prompt} Open your first sentence with {angle}, not "
                  f"with the enemy's name. Write in {language}.{name_hint}")
        # A short, single-purpose prompt: small models copy less and skip less
        narrator_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": event},
        ]
        narration = chat(narrator_messages, [])
        messages.append({"role": "system", "content": event})
    else:
        messages.append({"role": "system",
                         "content": f"{event} {INLINE_INSTRUCTION} Write in {language}."})
        narration = chat(messages, [])

    # Keep both in the main history so the next turn remembers what happened
    messages.append(narration)
    return narration["content"]


def enemy_weapon(state: GameState, name: str) -> str:
    """The enemy's weapon in plain words: "scimitar"."""
    profile = state.enemy_attacks.get(name)
    if profile is not None:
        return profile.name.removesuffix(" attack").lower()
    return state.enemy_weapons.get(name, SHORTSWORD).name.lower()


def notice_event(state: GameState, spotted: list[str]) -> str:
    """The world event for being noticed, with the facts the story needs.

    Without the weapon and the place the narrator made them up: a goblin with
    a scimitar drew an axe, in a forest, in a tower.
    """
    weapons = " ".join(f"{name} carries a {enemy_weapon(state, name)}." for name in spotted)
    place = f" Place: {state.place}." if state.place else ""
    return (f"{' and '.join(spotted)} NOTICES {state.player.name} and turns hostile. "
            f"Combat begins; nobody has attacked yet. {weapons}{place}")


def turn_did_nothing(state: GameState, turn_messages: list[dict], reply: str = "") -> bool:
    """Was the player's turn refused, or did every game action in it fail?

    Then nothing happened in the game, so the round doesn't move on. A turn
    with no tools at all (talking, dodging) still counts as a turn, unless the
    DM's answer is a tool call written as text ("not_possible"): then no game
    action ran, and the player was told nothing either.
    """
    if state.action_refused:
        return True
    actions = [m for m in turn_messages
               if m["role"] == "tool" and m.get("tool_name") in ACTION_TOOLS]
    if actions:
        return all('"error"' in m["content"] for m in actions)
    return looks_like_fake_tool_call(reply)


def start_player_turn(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    focused_narration: bool = True,
    enemy_chat: ChatFn | None = None,
    narrator_chat: ChatFn | None = None,
) -> RoundResult:
    """Before the player is asked what they do: open the round, let faster enemies act.

    Call it before asking for the player's action. Otherwise a faster goblin
    acts only after the player has typed theirs, and the player decides
    without seeing what it did (found by playing a wizard). run_round then
    carries on from here: the round is open and those enemies have acted.
    """
    first_event = len(state.events)
    # Nothing to do outside combat, or when it is already the player's turn
    if not state.in_combat or state.current_turn == state.player.name:
        return RoundResult("", None, False, events=[])

    start_round(state)
    before = [name for name in enemies_before_player(state)
              if name not in state.acted_this_round]
    first_reply = None
    if before:
        first_reply = run_enemy_phase(
            state, messages, chat, before, rng=rng,
            focused_narration=focused_narration, enemy_chat=enemy_chat,
            narrator_chat=narrator_chat,
        )
        state.acted_this_round += before

    # Only a player still standing, in a fight still going, gets a turn
    if state.player.hp > 0 and state.in_combat:
        announce_turn(state, state.player.name)
    return RoundResult("", None, state.player.hp == 0, first_reply,
                       events=state.events[first_event:])


def run_round(
    state: GameState,
    messages: list[dict],
    chat: ChatFn,
    rng=random,
    focused_narration: bool = True,
    retry_fake_calls: bool = True,
    enemy_chat: ChatFn | None = None,
    narrator_chat: ChatFn | None = None,
    judge_chat: ChatFn | None = None,
) -> RoundResult:
    """One round in initiative order.

    With `judge_chat`, the story of the player's attack or spell is checked
    against the code's result and rewritten if it says the opposite."

    Enemies faster than the player act first, then the player, then the rest.
    In the round that combat starts, the player's action comes first.
    Everything shown is also added to state.events, in order, and returned
    in RoundResult.events.
    """
    first_event = len(state.events)

    def result(player_reply: str, enemy_reply: str | None, game_over: bool,
               first_reply: str | None) -> RoundResult:
        return RoundResult(player_reply, enemy_reply, game_over, first_reply,
                           events=state.events[first_event:])

    first_reply = None

    # Enemies with a higher initiative act before the player's action, unless
    # they already did this round (the player's last try was refused)
    if state.in_combat:
        start_round(state)
        before = [name for name in enemies_before_player(state)
                  if name not in state.acted_this_round]
        if before:
            first_reply = run_enemy_phase(
                state, messages, chat, before, rng=rng,
                focused_narration=focused_narration, enemy_chat=enemy_chat,
                narrator_chat=narrator_chat,
            )
            state.acted_this_round += before

            # A player knocked out before their turn doesn't get to act
            if state.player.hp == 0:
                return result("", None, True, first_reply)
        announce_turn(state, state.player.name)

    # The player's words this round, for the awareness check afterwards
    action = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    turn_start = len(messages)
    reply = run_turn(state, messages, chat, rng=rng, retry_fake_calls=retry_fake_calls)

    # A rules question asked in character ("法术位怎么恢复") during combat is
    # table talk, not an action: answered, and the turn is still the player's
    used = {m.get("tool_name") for m in messages[turn_start:] if m["role"] == "tool"}
    if state.in_combat and used and used <= RULE_ONLY_TOOLS:
        state.events.append(Narration(reply, about="rules"))
        return result(reply, None, False, first_reply)

    # An impossible action: the round waits for the player's real action, and
    # enemies that already went keep their place. The player is told why by
    # the code, not the DM's story: the story once narrated a refused Fire
    # Bolt as a hit, echoed the player's words, or was just "not_possible"
    if turn_did_nothing(state, messages[turn_start:], reply):
        state.action_refused = False
        told = state.refusal or TableEvent("refused", {"reason": "failed"})
        state.events.append(told)
        # The DM's next turn should know what the player actually heard
        messages.append({"role": "system", "content":
                         "The player was told: " + told.text("English", state.player.name)})
        state.refusal = None
        return result(reply, None, False, first_reply)

    # A guardrail: the story of the player's own attack is checked against
    # the dice (it once said 8 fire damage "did no real harm")
    if judge_chat is not None:
        fixed = guard_player_story(state, chat, judge_chat, messages[turn_start:], reply)
        if fixed is not None:
            last = max(i for i, m in enumerate(messages) if m["role"] == "assistant")
            messages[last] = {**messages[last], "content": fixed, "story_fixed_from": reply}
            reply = fixed

    state.events.append(Narration(reply, about="player"))

    # Killing the last enemy ends combat before anyone strikes back
    if not living_enemies(state):
        end_combat(state)

    # Outside combat, any enemy that spots the player starts a fight. Nobody
    # attacks yet: initiative decides who goes first from the next round
    if not state.in_combat:
        if state.player_noticed:  # a failed stealth check: the rule decides
            spotted = living_enemies(state)
        elif enemy_chat is not None:  # anything else: the enemy's judgement
            spotted = [name for name in living_enemies(state)
                       if enemy_notices(state, name, action, reply, enemy_chat)]
        else:
            spotted = []
        state.player_noticed = False
        if spotted:
            event = notice_event(state, spotted)
            notice_reply = narrate_event(messages, narrator_chat or chat, event,
                                         focused_narration, local_names(state),
                                         state.player.name, prompt=NOTICE_PROMPT,
                                         angles=NOTICE_ANGLES)
            state.events.append(Narration(notice_reply, about="notice"))
            # The story first ("it turns towards you"), then "Roll initiative!"
            begin_combat(state, rng, player_acting=False)
            end_round(state)
            return result(reply, notice_reply, False, first_reply)

    if not state.in_combat:
        end_round(state)
        return result(reply, None, False, first_reply)

    # The rest act now; enemies that already went this round don't act twice
    after = [name for name in living_enemies(state) if name not in state.acted_this_round]
    enemy_reply = None
    if after:
        enemy_reply = run_enemy_phase(
            state, messages, chat, after, rng=rng,
            focused_narration=focused_narration, enemy_chat=enemy_chat,
            narrator_chat=narrator_chat,
        )
    end_round(state)  # the round is over after this
    return result(reply, enemy_reply, state.player.hp == 0, first_reply)
