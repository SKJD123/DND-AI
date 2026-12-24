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
    action_refused: bool = False  # the DM said the player's action is impossible: no turn used
    acted_this_round: list[str] = field(default_factory=list)  # enemies that went this round
    rolls: list[RollEvent] = field(default_factory=list)  # every die this round, seen or not
    # A table choice, not a rule: many tables (and VTTs by default) show every
    # initiative number; others keep the monsters' behind the screen
    open_enemy_initiative: bool = True
    initiative: dict[str, int] = field(default_factory=dict)  # name -> score
    # Other names the player may use for an enemy, e.g. "哥布林" -> "Goblin"
    enemy_aliases: dict[str, str] = field(default_factory=dict)
    # Searches the SRD: question -> best chunks. None = no rules lookup in this
    # game (e.g. most tests). Not part of the story, so left out of repr
    rulebook: Callable[[str], list[Hit]] | None = field(default=None, repr=False)

    def active_enemies(self) -> list[str]:
        """Names of enemies still in the fight: above 0 HP and not fled."""
        return [
            name for name, enemy in self.enemies.items()
            if enemy.hp > 0 and name not in self.fled
        ]
