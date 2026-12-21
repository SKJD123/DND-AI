from dataclasses import dataclass, field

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
    in_combat: bool = False  # enemies only take turns during combat
    fled: set[str] = field(default_factory=set)  # enemies that ran away
