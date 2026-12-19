import pytest
from dnd_ai.rules.character import Character
from dnd_ai.rules.inventory import Inventory, use_item

def make_fighter(hp=12):
    return Character("Test", {"str": 16}, max_hp=12, hp=hp)

# Adding the same item twice stacks the quantity
def test_add_stacks_items():
    bag = Inventory()
    bag.add("Torch")
    bag.add("Torch", 2)
    assert bag.count("Torch") == 3


# Removing 2 of 3 torches leaves 1
def test_remove_reduces_count():
    bag = Inventory()
    bag.add("Torch", 3)
    bag.remove("Torch", 2)
    assert bag.count("Torch") == 1


# Removing the last torch deletes it from the bag
def test_remove_last_item_deletes_it():
    bag = Inventory()
    bag.add("Torch", 1)
    bag.remove("Torch", 1)
    assert "Torch" not in bag.items


# Removing more than you carry is rejected
def test_remove_too_many_raises_error():
    bag = Inventory()
    bag.add("Torch", 1)
    with pytest.raises(ValueError):
        bag.remove("Torch", 2)


# Adding 0 or a negative quantity is rejected
def test_add_non_positive_quantity_raises_error():
    bag = Inventory()
    with pytest.raises(ValueError):
        bag.add("Card", 0)
    with pytest.raises(ValueError):
        bag.add("Card", -1)


# A potion at 3/12 HP heals to 10 and is used up
def test_potion_heals_and_is_used_up():
    bag = Inventory()
    bag.add("Potion of Healing", 1)
    fighter = make_fighter(3)
    use_item(fighter, bag, "Potion of Healing")
    assert fighter.hp == 10
    assert "Potion of Healing" not in bag.items


# A torch cannot heal, and a failed use keeps it in the bag
def test_non_healing_item_is_rejected_and_kept():
    bag = Inventory()
    bag.add("Torch", 1)
    fighter = make_fighter()
    with pytest.raises(ValueError):
        use_item(fighter, bag, "Torch")
    assert "Torch" in bag.items
