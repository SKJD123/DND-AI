from dataclasses import dataclass, field
from typing import Callable

from dnd_ai.agent.rolls import RollEvent
from dnd_ai.rag.index import Hit
from dnd_ai.rules.attack import AttackProfile
from dnd_ai.rules.spells import SpellProfile

from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory
from dnd_ai.rules.weapon import Weapon


@dataclass
class GameState:
    """Everything the tools are allowed to read and change."""

    player: Character
    weapon: Weapon
    inventory: Inventory
    enemies: dict[str, Character] = field(default_factory=dict)  # name -> enemy
    enemy_weapons: dict[str, Weapon] = field(default_factory=dict)  # name -> weapon
    # Spells the player can actually cast, loaded from the content database
    spellbook: dict[str, "SpellProfile"] = field(default_factory=dict)
    # name -> attack from the content database; used instead of a weapon
    enemy_attacks: dict[str, AttackProfile] = field(default_factory=dict)
    in_combat: bool = False  # enemies only take turns during combat
    fled: set[str] = field(default_factory=set)  # enemies that ran away
    player_hidden: bool = False  # set by a stealth check of 15+, lost on attacking
    player_noticed: bool = False  # a failed stealth check: enemies spot the player this round
    # The player's message this turn, set by run_turn. "" = unknown (a tool
    # called directly, as in many tests): rules that check it then stand aside
    player_words: str = ""
    # Where the scene happens, so stories don't invent a forest or a cave
    place: str = ""
    action_refused: bool = False
    # Why the player's action didn't happen this turn (a TableEvent), shown
    # instead of the DM's story. Reset by run_turn
    refusal: object = None
    # The Action this turn has been used by this tool ("attack"), or "" if not yet
    action_used: str = ""
    # The last spell the player cast, so "再来一次" (again) can mean it
    last_spell: str = ""  # the DM said the player's action is impossible: no turn used
    acted_this_round: list[str] = field(default_factory=list)  # enemies that went this round
    # Everything the player is shown, in the order it happened: table talk
    # (TableEvent), dice (RollEvent) and story (Narration). The front end
    # prints or sends them, then clears the list
    events: list = field(default_factory=list)
    combat_round: int = 0  # 1 in the first round of combat
    round_started: bool = False  # "Round N" has been announced and the round isn't over
    current_turn: str | None = None  # whose turn was last announced
    # A table choice, not a rule: many tables (and VTTs by default) show every
    # initiative number; others keep the monsters' behind the screen
    open_enemy_initiative: bool = True
    initiative: dict[str, int] = field(default_factory=dict)  # name -> score
    # Other names the player may use for an enemy, e.g. "哥布林" -> "Goblin"
    enemy_aliases: dict[str, str] = field(default_factory=dict)
    # Searches the SRD: question -> best chunks. None = no rules lookup in this
    # game (e.g. most tests). Not part of the story, so left out of repr
    rulebook: Callable[[str], list[Hit]] | None = field(default=None, repr=False)

    @property
    def rolls(self) -> list[RollEvent]:
        """Just the dice from events, seen or not (a read-only view)."""
        return [event for event in self.events if isinstance(event, RollEvent)]

    def active_enemies(self) -> list[str]:
        """Names of enemies still in the fight: above 0 HP and not fled."""
        return [
            name for name, enemy in self.enemies.items()
            if enemy.hp > 0 and name not in self.fled
        ]
