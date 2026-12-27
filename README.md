# DND-AI: an AI Dungeon Master that can't touch the dice

[![tests](https://github.com/SKJD123/DND-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/SKJD123/DND-AI/actions/workflows/tests.yml)

A text-based D&D 5e (2024 rules) game run by a local LLM, in English or Chinese.
The model tells the story and chooses which tool to call. Tested Python code
rolls the dice, applies the rules and updates the game state, so the model
cannot decide that an attack hit or change anyone's hit points.

Everything runs locally with [Ollama](https://ollama.com): no API key, no cost.

## Results

All numbers come from the scripts in `evals/`.

**Finding the right rule** (62 questions, 32 in English and 30 in Chinese, over 2,029 rulebook chunks)

| Search method | hit@5 | MRR |
|---|---|---|
| Embeddings only (baseline) | 79% | 0.55 |
| LLM rewrites the question | 79% | 0.67 |
| **Question + rewrite in one query (used)** | **87%** | **0.75** |
| Two searches merged by rank (RRF) | 89% | 0.75 |
| RRF + BM25 keyword search | 89% | 0.71 |

The last two find one more question out of 62 and rank no better, so the game
uses the simpler method.

**Can an LLM judge the story?** Does each narration describe a hit or a miss?
Both judges were scored on 286 narrations: 52 labelled by hand (40 hard cases
and 12 spot checks), the rest labelled automatically.

| Judge | Correct, all 286 | Correct, 52 by hand | Hit and miss confused |
|---|---|---|---|
| Keyword rules | 230 (80%) | 15 | 23 |
| **LLM judge (qwen3:8b, used)** | **273 (95%)** | **39** | **0** |

The LLM judge's 13 mistakes were all unclear narrations that it read as a miss.

## How it works

```
player message
   -> LLM picks a tool   (attack, cast_spell, roll_check, use_item, lookup_rule, ...)
   -> code checks it     (unknown target? spell not known? action already used?)
   -> rules engine rolls and updates the state
   -> LLM narrates the result it was given
   -> enemies act: LLM chooses attack or flee, code resolves it
```

- **Agent loop, no framework** (`dnd_ai/agent/loop.py`): a step limit, and checks
  for tool calls written as plain text.
- **Errors the model can use** (`dnd_ai/agent/tools.py`): a bad tool call returns a
  message such as the list of valid targets instead of crashing the game.
- **Rules engine** (`dnd_ai/rules/`): attacks, advantage, saving throws, spells,
  inventory. It never imports the agent, so it runs and is tested without an LLM.
- **Rules lookup** (`dnd_ai/rag/`): heading-based chunks of the SRD, `bge-m3`
  embeddings, and BM25 and RRF written from scratch.
- **Content packs** (`dnd_ai/content/`): 331 monsters, 339 spells and 38 weapons in
  SQLite, not hard-coded.

## Run it

You need Python 3.10+ and Ollama.

```
git clone https://github.com/SKJD123/DND-AI.git
cd DND-AI
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # check the prompt shows (.venv) first

ollama pull qwen3:8b
ollama pull bge-m3

# Monsters, spells and weapons
python -m scripts.download_open5e
python -m scripts.import_content

# Rulebook search
python -m scripts.download_srd
python -m scripts.extract_srd
python -m scripts.build_chunks
python -m scripts.build_index      # takes several minutes (about 7 on a laptop)

python -m scripts.doctor           # checks Python, the venv, Ollama, the models and the data
python -m scripts.play
```

If the prompt doesn't show `(.venv)`, the packages go into your global Python
and every step still seems to work. `python -m scripts.doctor` warns about this.

Start a message with `?` to ask a rules question without using your turn.

## Test and evaluate

```
python -m pytest                    # 498 tests, no LLM needed (plain `pytest` works too)
python -m evals.retrieval_eval      # add --questions evals/heldout_questions.jsonl for the held-out set
python -m evals.narration_eval      # does the story match the dice?
python -m evals.judge_eval          # is the LLM judge reliable?
python -m evals.behaviour_eval      # does the DM refuse spells you don't know?
```

## Limits

- One short scene in the terminal, with a rogue or a wizard. No campaign or web interface yet.
- The evaluation sets are small, so a difference of one or two questions is not meaningful.
- An 8B model still slips sometimes. The code protects the game state, not every sentence of the story.

## How it was built

I built this with AI-assisted development: the tests were written with AI
assistance, and I used AI for code review and fixes.

## Licence and attribution

The code is under the [MIT License](LICENSE).

Game rules and content come from the SRD 5.2.1 by Wizards of the Coast, under
CC-BY-4.0. See [ATTRIBUTION.md](ATTRIBUTION.md). This is an unofficial fan project.
