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
    player_hidden: bool = False  # set by a stealth check of 15+, lost on attacking
    initiative: dict[str, int] = field(default_factory=dict)  # name -> score

    def active_enemies(self) -> list[str]:
        """Names of enemies still in the fight: above 0 HP and not fled."""
        return [
            name for name, enemy in self.enemies.items()
            if enemy.hp > 0 and name not in self.fled
        ]
