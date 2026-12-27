"""Check that everything the game needs is in place, and say what to run if not.

Run from the project folder:  python -m scripts.doctor

Exits with 0 when every required check passes and 1 otherwise, so a script
(or CI) can stop early instead of failing halfway through a game.
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from dnd_ai.agent.llm import MODEL
from dnd_ai.content.db import CONTENT_DB
from dnd_ai.rag.embed import EMBED_MODEL
from dnd_ai.rag.rulebook import INDEX_DIR

# numpy 2.4 (pinned in requirements.txt) needs Python 3.11
MIN_PYTHON = (3, 11)

# What must exist, and the commands that make it (from the README)
DATA_FILES = [
    (CONTENT_DB, "python -m scripts.download_open5e && python -m scripts.import_content"),
    (INDEX_DIR / "vectors.npy", "python -m scripts.download_srd && python -m scripts.extract_srd"
                                " && python -m scripts.build_chunks && python -m scripts.build_index"
                                "  (build_index takes several minutes)"),
]


@dataclass
class Check:
    """One thing the game needs, and how to fix it if it's missing."""

    name: str
    ok: bool
    fix: str = ""  # what to run when ok is False
    # A failed optional check is a warning: it is printed but doesn't fail the
    # run. The venv check is one: CI machines run without a venv, on purpose
    required: bool = True


def check_python(version: tuple = tuple(sys.version_info)) -> Check:
    """Is this Python new enough?"""
    needed = ".".join(map(str, MIN_PYTHON))
    # Tuples compare item by item: (3, 9) < (3, 10) < (3, 11), as versions do.
    # Strings would not: "3.9" > "3.10"
    return Check(f"Python {needed}+", tuple(version[:2]) >= MIN_PYTHON,
                 f"Install Python {needed} or newer")


def check_venv(prefix: str = sys.prefix, base_prefix: str = sys.base_prefix) -> Check:
    """Is this running inside a virtual environment?

    Found in a clean install: the venv was never activated, so every package
    went into the global Python and every step still "worked". Inside a venv,
    sys.prefix points at the venv and sys.base_prefix at the Python it came from.
    """
    return Check("Running in a virtual environment", prefix != base_prefix,
                 r"Activate it: .venv\Scripts\activate  (macOS/Linux: source .venv/bin/activate)",
                 required=False)


def base_name(model: str) -> str:
    """"bge-m3:latest" -> "bge-m3": Ollama adds :latest to a model pulled without a tag."""
    return model.removesuffix(":latest")


def check_ollama(list_models: Callable[[], list[str]]) -> list[Check]:
    """One check that Ollama is running, then one per model the game needs.

    `list_models` returns the names of the pulled models and raises if Ollama
    isn't running. It is passed in, so tests can use a fake one.
    """
    try:
        pulled = {base_name(name) for name in list_models()}
    except Exception:
        # No point checking models when Ollama can't be reached
        return [Check("Ollama is running", False, "Start the Ollama app")]

    checks = [Check("Ollama is running", True)]
    for model in (MODEL, EMBED_MODEL):
        checks.append(Check(f"Model {model}", base_name(model) in pulled, f"ollama pull {model}"))
    return checks


def check_files(files: list[tuple[Path, str]] = DATA_FILES) -> list[Check]:
    """One check per data file, ok when it exists."""
    return [Check(str(path), path.exists(), fix) for path, fix in files]


def ollama_models() -> list[str]:
    """The names of the models Ollama has pulled. Raises if Ollama isn't running."""
    import ollama
    return [model.model for model in ollama.list().models]


def report(checks: list[Check]) -> tuple[list[str], int]:
    """The lines to print and the exit code: 1 if any required check failed."""
    lines = []
    for check in checks:
        if check.ok:
            lines.append(f"[ok] {check.name}")
        else:
            mark = "[!!]" if check.required else "[warn]"
            lines.append(f"{mark} {check.name} -> {check.fix}")
    failed = any(not check.ok and check.required for check in checks)
    return lines, 1 if failed else 0


def main() -> int:
    checks = [check_python(), check_venv(), *check_ollama(ollama_models), *check_files()]
    lines, code = report(checks)
    print("\n".join(lines))
    print("\nAll set: python -m scripts.play" if code == 0 else "\nFix the [!!] lines above, then run this again.")
    return code


if __name__ == "__main__":
    sys.exit(main())
