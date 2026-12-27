"""What is said at the table, in order: announcements, dice and story.

A real DM does two kinds of talking. Table talk runs the game: "Roll
initiative!", "Round 2", "Goblin Warrior's turn". The story describes the
world. Table talk must be exactly right (a wrong turn order breaks the game),
so the code says it from templates; the story is left to the model.

Everything the player sees in a round goes into state.events in the order it
happened: TableEvents, RollEvents and Narrations. The terminal prints them;
a web front end can send each one as JSON instead.
"""
from dataclasses import asdict, dataclass, field

from dnd_ai.agent.language import ITEM_LOCAL_NAMES, SPELL_LOCAL_NAMES

# One template per announcement and language; {name} and {n} are filled in
TEMPLATES = {
    "English": {
        "combat_start": "Combat begins! Everyone rolls initiative.",
        "initiative": "Turn order: {order}",
        "round_start": "--- Round {n} ---",
        "turn_start": "{name}'s turn.",
        "player_turn": "Your turn.",
        "player_strikes_first": "You struck first, so this is your turn.",
        "combat_end": "Combat is over.",
        "game_over": "You fall. Game over.",
        # Why an action didn't happen: said by the code, so the story can't
        # claim it worked (a refused Fire Bolt was once narrated as a hit)
        "refused_cannot_cast": "You can't cast spells. What do you do instead?",
        "refused_spell_unknown": "You don't know that spell. You can cast: {known}. What do you do?",
        "refused_spell_not_named": "Which spell do you cast? You can cast: {known}.",
        "refused_spell_unsupported": "{spell} can't be cast in this game yet. You can cast: {known}. What do you do?",
        "refused_no_slots": "You have no level {level} spell slots left. What do you do instead?",
        "refused_target_fled": "{target} has already fled. What do you do?",
        "refused_target_down": "{target} is already down. What do you do?",
        "refused_no_item": "You have no {item} left. What do you do instead?",
        # The DM's reason is a whole sentence ("You don't know Lightning Bolt."),
        # so it isn't prefixed with "You can't do that:" - that read twice
        "refused_not_possible": "{text} What do you do instead?",
        "refused_not_possible_bare": "You can't do that. What do you do instead?",
        "refused_failed": "That didn't work. What do you do?",
    },
    "Chinese": {
        "combat_start": "战斗开始！所有人投先攻。",
        "initiative": "行动顺序：{order}",
        "round_start": "—— 第 {n} 轮 ——",
        "turn_start": "{name}的回合。",
        "player_turn": "轮到你了。",
        "player_strikes_first": "你先出手，这是你的回合。",
        "combat_end": "战斗结束。",
        "game_over": "你倒下了。游戏结束。",
        "refused_cannot_cast": "你不会施法。你想怎么做？",
        "refused_spell_unknown": "你还不会这个法术。你会的有：{known}。你想怎么做？",
        "refused_spell_not_named": "你要用哪个法术？你会的有：{known}。",
        "refused_spell_unsupported": "{spell}在这个游戏里暂时还不能施放。你会的有：{known}。你想怎么做？",
        "refused_no_slots": "你已经没有 {level} 环法术位了。你想怎么做？",
        "refused_target_fled": "{target}已经逃走了。你想怎么做？",
        "refused_target_down": "{target}已经倒下了。你想怎么做？",
        "refused_no_item": "你已经没有{item}了。你想怎么做？",
        "refused_not_possible": "{text}你想怎么做？",
        "refused_not_possible_bare": "这件事做不到。你想怎么做？",
        "refused_failed": "这没能做成。你想怎么做？",
    },
}

YOU = {"English": "you", "Chinese": "你"}
ARROW = " → "
LIST_SEPARATOR = {"English": ", ", "Chinese": "、"}


@dataclass
class TableEvent:
    """An announcement from the DM: combat starts, a round or a turn begins."""

    kind: str  # a key of TEMPLATES: "combat_start", "turn_start", ...
    data: dict = field(default_factory=dict)  # {"who": "Goblin"}, {"n": 2}, {"order": [...]}

    def text(self, language: str = "English", player: str | None = None,
             names: dict[str, str] | None = None) -> str:
        """The announcement in the player's language.

        `player` is the player's character name (shown as "you"); `names` maps
        enemies to the player's own words for them ({"Goblin": "哥布林"}).
        """
        templates = TEMPLATES.get(language, TEMPLATES["English"])
        names = names or {}

        def local(name: str) -> str:
            if name == player:
                return YOU.get(language, "you")
            return names.get(name, name)

        if self.kind == "turn_start" and self.data["who"] == player:
            key = "player_strikes_first" if self.data.get("first_strike") else "player_turn"
            return templates[key]
        if self.kind == "turn_start":
            return templates["turn_start"].format(name=local(self.data["who"]))
        if self.kind == "initiative":
            # A hidden score (open_enemy_initiative off) shows the place, not the number
            parts = [local(who) if score is None else f"{local(who)} {score}"
                     for who, score in self.data["order"]]
            return templates["initiative"].format(order=ARROW.join(parts))
        if self.kind == "round_start":
            return templates["round_start"].format(n=self.data["n"])
        if self.kind == "refused":
            return self._refusal_text(templates, language, local)
        return templates[self.kind]

    def _refusal_text(self, templates: dict, language: str, local) -> str:
        """Fill a refusal template, with spell, item and enemy names in the player's language."""
        chinese = language == "Chinese"

        def spell(name: str) -> str:
            return SPELL_LOCAL_NAMES.get(name, name) if chinese else name

        data = self.data
        fields = {
            "spell": spell(data.get("spell", "")),
            "known": LIST_SEPARATOR.get(language, ", ").join(spell(s) for s in data.get("known", [])),
            "target": local(data.get("target", "")),
            "item": ITEM_LOCAL_NAMES.get(data.get("item", ""), data.get("item", ""))
            if chinese else data.get("item", ""),
            "level": data.get("level", ""),
            "text": sentence(data.get("text", ""), chinese),
        }
        key = "refused_" + data["reason"]
        if data["reason"] == "not_possible" and not fields["text"]:
            key += "_bare"  # no reason given: don't show an empty "做不到：。"
        return templates[key].format(**fields)

    def to_json(self) -> dict:
        return {"type": "table", **asdict(self)}


def sentence(text: str, chinese: bool) -> str:
    """The DM's reason as one sentence: capital letter, one full stop at the end."""
    text = text.strip().rstrip("。.!！?？")
    if not text:
        return ""
    if not chinese:
        text = text[0].upper() + text[1:]
    return text + ("。" if chinese else ".")


class Refusal(ValueError):
    """An action the rules don't allow, with what to tell the player.

    The message is for the DM model, as with any tool error; `event` is what
    the player is shown instead of the DM's story, in their own language.
    """

    def __init__(self, message: str, reason: str, **data):
        super().__init__(message)
        self.event = TableEvent("refused", {"reason": reason, **data})


@dataclass
class Narration:
    """The story: what the DM tells the player happened."""

    text: str
    about: str = "player"  # "player", "enemy" or "notice": whose action it describes

    def to_json(self) -> dict:
        return {"type": "narration", **asdict(self)}
