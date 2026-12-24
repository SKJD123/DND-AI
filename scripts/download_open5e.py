"""Download the SRD 5.2 monsters, spells and weapons from the Open5e API.

Saves the raw records to data/packs/srd-5.2/ (not committed: anyone can
download them again). Run from the project folder:

    python -m scripts.download_open5e
"""
import json
import urllib.request
from pathlib import Path

API = "https://api.open5e.com/v2"
DOCUMENT = "srd-2024"  # Open5e's key for SRD 5.2
RAW_DIR = Path("data/packs/srd-5.2")
RESOURCES = {"creatures": "monsters", "spells": "spells", "weapons": "weapons"}


def fetch_all(resource: str) -> list[dict]:
    """Every record of one resource, following the "next" page links."""
    url = f"{API}/{resource}/?document__key={DOCUMENT}&limit=100"
    records = []
    while url:
        request = urllib.request.Request(url, headers={"User-Agent": "DND-AI learning project"})
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.load(response)
        records.extend(page["results"])
        print(f"  {resource}: {len(records)}/{page['count']}")
        url = page["next"]
    return records


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for resource, name in RESOURCES.items():
        records = fetch_all(resource)
        path = RAW_DIR / f"{name}.json"
        path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(records)} {name} -> {path}")


if __name__ == "__main__":
    main()
