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
