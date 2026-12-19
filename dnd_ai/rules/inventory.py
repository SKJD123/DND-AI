from dataclasses import dataclass, field

from dnd_ai.rules.character import Character
from dnd_ai.rules.health import heal


@dataclass
class Inventory:
    """Items a character carries, stored as item name -> quantity."""

    items: dict[str, int] = field(default_factory=dict)

    def add(self, item: str, quantity: int = 1) -> None:
        """Add one or more of an item."""
        # Zero or negative quantities make no sense
        if quantity <= 0:
            raise ValueError("Quantity must be positive")

        # count() returns 0 for a new item, so no KeyError
        self.items[item] = self.count(item) + quantity

    def remove(self, item: str, quantity: int = 1) -> None:
        """Remove one or more of an item."""
        # Check everything before changing any data
        if quantity <= 0:
            raise ValueError("Quantity must be positive")
        if self.count(item) - quantity < 0:
            raise ValueError("Not enough item")

        # Delete the key at 0 so empty items are not listed
        self.items[item] = self.count(item) - quantity
        if self.count(item) == 0:
            self.items.pop(item)

    def count(self, item: str) -> int:
        """Return how many of an item are carried (0 if none)."""
        return self.items.get(item, 0)


# How much each healing item restores; dice are added later
HEALING_ITEMS = {"Potion of Healing": 7}


def use_item(character: Character, inventory: Inventory, item: str) -> int:
    """Use a healing item from the inventory and return the new HP."""
    # Check the item first so a failed use keeps it in the bag
    if item not in HEALING_ITEMS:
        raise ValueError("Not a healing item")

    inventory.remove(item, 1)
    heal(character, HEALING_ITEMS[item])
    return character.hp
