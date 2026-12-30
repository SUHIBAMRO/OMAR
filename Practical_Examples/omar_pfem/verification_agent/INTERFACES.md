# The agent's interfaces

There are three ways to see and use the verification agent outside the code. Two pages hold them, and both are
private claude.ai artifacts owned by Omar. Nobody else can open them unless he shares them.

| Interface | Link | What it shows | Source in this folder |
|---|---|---|---|
| Dashboard | https://claude.ai/artifact/3D6Qhhxbt274qUgzgd1jPv | All 243 pre-registered predictions by study; round NB's choice of mesh level from memory; round NB's operator learning curves, break-even numbers and 11 predictions; a von Mises error map; the running large-scale pilot | `dashboard/index.html`, data from `dashboard_data.py` |
| Ask the agent: by features or from memory | https://claude.ai/artifact/9Sz7CfgnpLwTYCQaad4Jdt | The coarsest mesh level the agent trusts for a problem and a target error, with its nearest classes, corrected errors per level, its round NB record and, for a class from memory, whether the choice was right | `agent_app/index.html`, `agent_app/agent_core.js`, data from `agent_app_data.py` |
| Ask the agent: in words | the same page, mode "In words" | Claude turns a description into the eight features (corner exponents come from a table) and explains the answer. The level always comes from `agent_core.js` | `agent_app/index.html`, `agent_app/corner_table.json` |

## How the numbers get there

- `python -m omar_pfem.verification_agent.dashboard_data` writes the five CSV files in `dashboard/`:
  `predictions_by_study`, `nb_learning`, `nb_breakeven`, `nb_predictions` and `nb_memory`.
  - They come from Appendix A of the paper, `nb_score.json` and `knowledge_experiment_nb.json`.
  - The script stops if any total or headline number differs from the paper, the report or the email draft.
  - The dashboard reads the CSVs as uploaded files. After a change, upload the files again and point the datasets at
    the new uploads.
- `python -m omar_pfem.verification_agent.agent_app_data build KB.jsonl` writes `agent_app/memory.json` and
  `agent_app/reference.json`.
  - `KB.jsonl` is round NB's memory, rebuilt with `round_cf build`.
  - `memory.json` holds the 5,000 classes, the calibration and round NB's stored decisions.
  - `reference.json` holds the decisions that `knowledge.py` itself makes.
- `python -m omar_pfem.verification_agent.agent_app_data corners` writes `agent_app/corner_table.json`.
  - The exponents come from `corners_ext`, by the same rule `geometry2d.corners` uses for the memory's classes.
  - Values checked: clamped-free at 90 degrees = 0.7112; free-free at 270 degrees = 0.5445.

## Tests

- `node agent_app/test_core.js` checks the browser code against `knowledge.py`. The last run passed:
  - 60,000 of 60,000 decisions on held-out classes;
  - 720 of 720 decisions on new problems;
  - the round NB miss rate, 2,412 / 48,984 = 0.04924, equal to NBK2.

  Two classes are flagged because they are the only class with a given feature: `class_A` (symmetry) and
  `E_nh_square_hole` (polygonal hole). For them, the ranking of neighbours depends on rounding, and the page says so.
- `node agent_app/test_chat.js` tests the "In words" mode end to end in Chromium (serve `agent_app` on port 8765 first).
  A stand-in for Claude calls the two page tools. The test checks:
  - the form is set exactly;
  - the page's level equals `AgentCore.decide`;
  - the history is carried to the second turn;
  - the page throws no errors.
- The record table in the app was compared cell by cell with `dashboard/nb_memory.csv`. All 12 cells are equal.

## What could not be tested here

- The real Claude call in the "In words" mode. It runs on the viewer's own claude.ai account, with no API key, and asks
  for consent on first use. The quality of Claude's translation is checked only when Omar tries it.
- How the dashboard looks with its data. The page checker available in this session cannot load the dashboard's
  stored data. The dashboard runs its own check when it is opened.

## After the large-scale (LS) pilot

Add an LS section to the dashboard from the scored results of `round_ls score`, with the same checks in
`dashboard_data.py`.
