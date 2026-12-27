"""scripts/doctor.py: each check, with fakes instead of the real Ollama, Python and files."""
import pytest

from scripts.doctor import (Check, base_name, check_files, check_ollama, check_python,
                            check_venv, report)


# Versions compare as numbers: 3.9 is older than 3.10, though "3.9" > "3.10" as text
@pytest.mark.parametrize("version, ok", [
    ((3, 11, 0), True),
    ((3, 11, 7), True),   # the clean install's Python
    ((3, 10, 12), False),  # too old for numpy 2.4
    ((3, 9, 18), False),
    ((2, 7, 18), False),
    ((4, 0), True),
])
def test_check_python(version, ok):
    check = check_python(version)
    assert check.ok is ok
    assert check.fix == "Install Python 3.11 or newer"


# The clean install's mistake: no venv. A warning, not a failure (CI has no venv)
def test_check_venv():
    assert check_venv("D:/clean-test/DND-AI/.venv", "C:/Python311").ok is True
    outside = check_venv("C:/Python311", "C:/Python311")
    assert outside.ok is False and outside.required is False
    assert "activate" in outside.fix


@pytest.mark.parametrize("name, base", [
    ("bge-m3:latest", "bge-m3"),
    ("bge-m3", "bge-m3"),
    ("qwen3:8b", "qwen3:8b"),       # a real tag stays
    ("qwen3:latest", "qwen3"),
])
def test_base_name(name, base):
    assert base_name(name) == base


# Ollama lists "bge-m3:latest" for a model pulled as "bge-m3": still found
def test_check_ollama_all_there():
    checks = check_ollama(lambda: ["qwen3:8b", "bge-m3:latest", "llama3:8b"])
    assert [(c.name, c.ok) for c in checks] == [
        ("Ollama is running", True), ("Model qwen3:8b", True), ("Model bge-m3", True)]


# A missing model says exactly what to pull; a different size of it doesn't count
def test_check_ollama_missing_model():
    checks = check_ollama(lambda: ["qwen3:4b"])
    missing = [c for c in checks if not c.ok]
    assert [(c.name, c.fix) for c in missing] == [
        ("Model qwen3:8b", "ollama pull qwen3:8b"), ("Model bge-m3", "ollama pull bge-m3")]


# Ollama not running: one failed check, and no model checks that can't be answered
def test_check_ollama_not_running():
    def not_running():
        raise ConnectionError("Failed to connect to Ollama")
    assert check_ollama(not_running) == [Check("Ollama is running", False, "Start the Ollama app")]


def test_check_files(tmp_path):
    here = tmp_path / "content.db"
    here.touch()
    checks = check_files([(here, "build it"), (tmp_path / "missing.npy", "make it")])
    assert [(c.ok, c.fix) for c in checks] == [(True, "build it"), (False, "make it")]
    assert checks[1].name.endswith("missing.npy")


# The exit code CI will read: only a failed required check fails the run
@pytest.mark.parametrize("checks, code", [
    ([Check("a", True), Check("b", True)], 0),
    ([Check("a", True), Check("venv", False, "activate", required=False)], 0),
    ([Check("a", True), Check("ollama", False, "start it")], 1),
    ([], 0),
])
def test_report_exit_code(checks, code):
    assert report(checks)[1] == code


def test_report_lines():
    lines, _ = report([Check("Python 3.10+", True),
                       Check("venv", False, "activate it", required=False),
                       Check("Model bge-m3", False, "ollama pull bge-m3")])
    assert lines == ["[ok] Python 3.10+", "[warn] venv -> activate it",
                     "[!!] Model bge-m3 -> ollama pull bge-m3"]
