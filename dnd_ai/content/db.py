"""The content database: monsters, spells and weapons, grouped into packs.

Every row says which pack it came from, so a game can switch packs on and off.
Each table keeps a few plain columns we want to search or filter on, plus a
JSON "data" column with the rest: one table per kind of thing, without a
column for every last field of a stat block.
"""
import json
import sqlite3
from pathlib import Path

CONTENT_DB = Path("data/content.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS packs (
    id TEXT PRIMARY KEY,           -- e.g. "srd-5.2"
    name TEXT NOT NULL,
    rules_version TEXT NOT NULL,   -- "2024": packs of different versions don't mix
    manifest TEXT NOT NULL         -- the whole manifest.json
);
CREATE TABLE IF NOT EXISTS monsters (
    pack TEXT NOT NULL REFERENCES packs(id),
    key TEXT NOT NULL,             -- unique within its pack: "goblin-warrior"
    name TEXT NOT NULL,
    challenge_rating REAL NOT NULL,
    armor_class INTEGER NOT NULL,
    hit_points INTEGER NOT NULL,
    data TEXT NOT NULL,            -- JSON: ability scores, attacks, actions
    PRIMARY KEY (pack, key)
);
CREATE TABLE IF NOT EXISTS spells (
    pack TEXT NOT NULL REFERENCES packs(id),
    key TEXT NOT NULL,
    name TEXT NOT NULL,
    level INTEGER NOT NULL,        -- 0 = cantrip
    school TEXT NOT NULL,
    saving_throw TEXT,             -- "dexterity", or NULL when there is none
    attack_roll INTEGER NOT NULL,  -- 1 if the caster makes a spell attack
    dice TEXT,                     -- damage or healing dice at base level: "8d6"
    concentration INTEGER NOT NULL,
    data TEXT NOT NULL,            -- JSON: description, range, higher levels...
    PRIMARY KEY (pack, key)
);
CREATE TABLE IF NOT EXISTS weapons (
    pack TEXT NOT NULL REFERENCES packs(id),
    key TEXT NOT NULL,
    name TEXT NOT NULL,
    damage_dice TEXT NOT NULL,     -- "1d6"
    damage_type TEXT NOT NULL,     -- "piercing"
    data TEXT NOT NULL,            -- JSON: properties, mastery, range
    PRIMARY KEY (pack, key)
);
CREATE INDEX IF NOT EXISTS monsters_name ON monsters (name);
CREATE INDEX IF NOT EXISTS spells_name ON spells (name);
CREATE INDEX IF NOT EXISTS weapons_name ON weapons (name);
"""

# Table names can't be "?" placeholders in SQL, so only these are allowed
TABLES = ("monsters", "spells", "weapons")


def connect(path: Path | str = CONTENT_DB) -> sqlite3.Connection:
    """Open (or create) the content database. ":memory:" works for tests."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows can be read by column name
    conn.executescript(SCHEMA)
    return conn


def add_pack(conn: sqlite3.Connection, manifest: dict) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO packs (id, name, rules_version, manifest) VALUES (?, ?, ?, ?)",
        (manifest["id"], manifest["name"], manifest["rules_version"],
         json.dumps(manifest, ensure_ascii=False)),
    )


def add_rows(conn: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    """Insert rows (dicts whose keys are the column names); "data" is turned into JSON."""
    if table not in TABLES:
        raise ValueError(f"Unknown table: {table}")
    if not rows:
        return
    columns = list(rows[0])
    sql = (f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) "
           f"VALUES ({', '.join('?' for _ in columns)})")
    values = [
        [json.dumps(row[c], ensure_ascii=False) if c == "data" else row[c] for c in columns]
        for row in rows
    ]
    conn.executemany(sql, values)


def row_to_dict(row: sqlite3.Row) -> dict:
    """A database row as a plain dict, with the JSON "data" column unpacked."""
    result = dict(row)
    result["data"] = json.loads(result["data"])
    return result


def find_by_name(conn: sqlite3.Connection, table: str, name: str,
                 packs: list[str]) -> dict | None:
    """Look up one monster / spell / weapon by name in the enabled packs.

    When several packs have it, the one LATER in `packs` wins, so a homebrew
    pack listed after the SRD can override an SRD spell.
    """
    if table not in TABLES:
        raise ValueError(f"Unknown table: {table}")
    if not packs:
        return None

    # One "?" per enabled pack: only the question marks go into the SQL text,
    # the values travel separately, so nothing a caller passes can change the query
    substitute = ", ".join("?" for _ in packs)
    rows = conn.execute(f"SELECT * FROM {table} WHERE lower(name) = lower(?) AND pack IN ({substitute})",
                        [name, *packs]).fetchall()
    if not rows:
        return None
    # Several packs have it: the one later in `packs` (higher index) wins
    return row_to_dict(max(rows, key=lambda x: packs.index(x["pack"])))
