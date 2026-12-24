"""Build data/content.db from the downloaded SRD 5.2 records, then spot-check it.

    python -m scripts.download_open5e   (once)
    python -m scripts.import_content
"""
import json
from pathlib import Path

from dnd_ai.content.convert import monster_row, parse_dice, spell_row, weapon_row
from dnd_ai.content.db import CONTENT_DB, add_pack, add_rows, connect, find_by_name
from scripts.download_open5e import RAW_DIR

MANIFEST = Path("packs/srd-5.2/manifest.json")
CONVERTERS = {"monsters": monster_row, "spells": spell_row, "weapons": weapon_row}

# Things we know from the PDF, to compare by eye
SPOT_CHECKS = [("monsters", "Goblin Warrior"), ("monsters", "Goblin Minion"),
               ("spells", "Fireball"), ("spells", "Cure Wounds"),
               ("weapons", "Shortsword")]


def bad_dice(conn) -> list[str]:
    """Every dice text in the database that parse_dice can't read."""
    texts = []
    for name, dice in conn.execute("SELECT name, dice FROM spells WHERE dice IS NOT NULL"):
        texts.append((f"spell {name}", dice))
    for name, dice in conn.execute("SELECT name, damage_dice FROM weapons"):
        texts.append((f"weapon {name}", dice))
    for name, data in conn.execute("SELECT name, data FROM monsters"):
        for attack in json.loads(data)["attacks"]:
            if attack["damage_dice"]:
                texts.append((f"monster {name} ({attack['name']})", attack["damage_dice"]))

    problems = []
    for where, dice in texts:
        try:
            parse_dice(dice)
        except ValueError:
            problems.append(f"{where}: {dice!r}")
    return problems


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    CONTENT_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(CONTENT_DB)
    with conn:  # one transaction: all of it is saved, or none
        add_pack(conn, manifest)
        for table, convert in CONVERTERS.items():
            raw = json.loads((RAW_DIR / f"{table}.json").read_text(encoding="utf-8"))
            rows = [convert(record, manifest["id"]) for record in raw]
            add_rows(conn, table, rows)
            print(f"{len(rows)} {table} imported")

    # Check the whole dataset, not just a few rows: the engine will roll these
    problems = bad_dice(conn)
    print(f"\ndice check: {len(problems)} problem(s)")
    for problem in problems:
        print(f"  {problem}")

    print()
    for table, name in SPOT_CHECKS:
        found = find_by_name(conn, table, name, [manifest["id"]])
        if found is None:
            print(f"MISSING: {name}")
            continue
        plain = {k: v for k, v in found.items() if k != "data"}
        print(f"{table}: {plain}")
        print(f"   {json.dumps(found['data'], ensure_ascii=False)[:300]}...\n")


if __name__ == "__main__":
    main()
