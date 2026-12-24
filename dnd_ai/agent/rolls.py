"""Every die the game rolls, recorded as data rather than text.

A RollEvent says who rolled, what for, which dice came up and whether the
player may see it. The terminal prints them as lines; a web front end can
send the same events as JSON and animate the dice. Text for people is made
from the data at the edge, never the other way round.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class RollEvent:
    who: str  # "Rogue", "Goblin Warrior"
    kind: str  # "initiative", "attack", "damage", "check"
    dice: str  # what was rolled: "1d20", "2d6"
    rolls: list[int]  # each die as it came up (both d20s with advantage)
    modifier: int
    total: int
    visible: bool = True  # False: behind the DM's screen
    detail: str = ""  # "vs AC 14: HIT", "stealth vs DC 15: success"
    extra: dict = field(default_factory=dict)  # anything a front end may want

    def text(self) -> str:
        """One line for the terminal: "Rogue attack 1d20 [14] +5 = 19 vs AC 15: HIT"."""
        dice = ", ".join(map(str, self.rolls))
        line = f"{self.who} {self.kind} {self.dice} [{dice}] {self.modifier:+d} = {self.total}"
        return f"{line} {self.detail}".rstrip()

    def to_json(self) -> dict:
        """Plain data for a front end."""
        return {"type": "roll", **asdict(self)}
