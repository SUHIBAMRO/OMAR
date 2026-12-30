# The agent's interfaces

There are three ways to see and use the verification agent outside the code. Two pages hold them, and both are
private claude.ai artifacts owned by Omar. Nobody else can open them unless he shares them.

| Interface | Link | What it shows | Source in this folder |
|---|---|---|---|
| Dashboard | https://claude.ai/artifact/3D6Qhhxbt274qUgzgd1jPv | All 243 pre-registered predictions by study; round NB's choice of mesh level from memory; round NB's operator learning curves, break-even numbers and 11 predictions; a von Mises error map; the running large-scale pilot | `dashboard/index.html`, data from `dashboard_data.py` |
| Ask the agent: by features or from memory | https://claude.ai/artifact/9Sz7CfgnpLwTYCQaad4Jdt | The coarsest mesh level the agent trusts for a problem and a target error, with its nearest classes, corrected errors per level, its round NB record and, for a class from memory, whether the choice was right | `agent_app/index.html`, `agent_app/agent_core.js`, data from `agent_app_data.py` |
| Ask the agent: in words | the same page, mode "In words" | Claude turns a description into the eight features (corner exponents come from a table) and explains the answer; every tool call is shown as a card you can open. The level always comes from `agent_core.js` | `agent_app/index.html`, `agent_app/corner_table.json` |

## How the numbers get there

- `python -m omar_pfem.verification_agent.dashboard_data` writes the five CSV files in `dashboard/`:
  `predictions_by_study`, `nb_learning`, `nb_breakeven`, `nb_predictions` and `nb_memory`.
  - They come from Appendix A of the paper, `nb_score.json` and `knowledge_experiment_nb.json`.
  - The script reads numbers from the paper (`paper/platform_paper/main.tex`) and stops if the files differ from them,
    rounded as written there: the Total row of Appendix A; round NB's medians (DeepONet L2 at 100, 250, 500 and 1,000
    samples, H1 at 100 and 1,000; Transolver-FiLM L2 at 100 and 1,000, H1 at 1,000), class counts, training and
    generation times, median break-evens (also their copies in the abstract and the conclusions), "grew in all 200
    classes" and the 163 upper bounds at 1,000 samples; the round NB column of the paper's memory table (the four
    agents' misses, two mean cost regrets); and the abstract's "4.9% of 48,984 decisions on 4,082 further verified
    classes".
  - It checks the memory's overall misses against `nb_score.json` (NBK2, NBK4, NBK5) and the summary stored in
    `knowledge_experiment_nb.json`.
  - A few numbers are pinned at their 30 Dec values in the script, not read from a document: the totals 243 / 165 / 74 / 4
    (also written in the report and the email draft, which the script does not read); the 23 upper bounds at 100
    samples and the median growth 9.9 of the break-even (written in none of the paper, the report or the email draft);
    2,412 misses, 22,624 feasible decisions, 10 of 11 predictions confirmed.
  - The dashboard reads the CSVs as uploaded files. After a change, upload the files again and point the datasets at
    the new uploads.
- `python -m omar_pfem.verification_agent.agent_app_data build KB.jsonl` writes `agent_app/memory.json` and
  `agent_app/reference.json`.
  - `KB.jsonl` is round NB's memory, rebuilt with `round_cf build`.
  - `memory.json` holds the 5,000 classes, the calibration and round NB's stored decisions.
  - `reference.json` holds two sets of decisions:
    - (a) 60,000 decisions on held-out classes (5,000 classes x 4 quantities x 3 targets), made by `agent_app_data.py`'s
      own re-implementation of the rule of `knowledge.py`, spot-checked against `knowledge._nearest` and
      `knowledge._predict` on 25 classes;
    - (b) 720 decisions on new problems (60 problems x 12), made by `knowledge.choose_level_v2` itself.
- `python -m omar_pfem.verification_agent.agent_app_data corners` writes `agent_app/corner_table.json`.
  - The exponents come from `corners_ext`, by the same rule `geometry2d.corners` uses for the memory's classes.
  - The table has 858 rows: interior angles every 5 degrees from 5 to 360, six pairs of edge conditions, and Poisson's
    ratios 0.3 and 0.45. A straight edge with one condition (180 degrees, same condition) is not a corner and is left
    out.
  - The module's root search misses double roots, so the script finds them itself: clamped/clamped at 360 degrees
    (0.5, a rigid line inclusion) and symmetry/symmetry at 270 and 360 degrees (1/3 and 1/2). No class in the memory
    has such a corner.
  - Known limit: at symmetry/symmetry 355 degrees the exact smallest exponent is 5/355 = 0.014, below the module's
    search start of 0.02. The table keeps the module's value 0.493, as the memory's features would.
  - Values asserted in the script: free/free at 360 degrees = 0.5 and at 270 degrees = 0.5445; clamped/clamped at 360
    degrees = 0.5; free/clamped at 90 degrees = 0.7112 (Poisson's ratio 0.3); symmetry/symmetry at 270 degrees = 1/3
    and at 360 degrees = 1/2.

## Tests

- `node agent_app/test_core.js` checks the browser code against `reference.json` (see above for how its two sets are
  made). The last run passed:
  - 60,000 of 60,000 decisions on held-out classes;
  - 720 of 720 decisions on new problems;
  - the round NB miss rate, 2,412 / 48,984 = 0.04924, equal to NBK2.

  Two classes are flagged because they are the only class with a given feature: `class_A` (symmetry) and
  `E_nh_square_hole` (polygonal hole). For them, the ranking of neighbours depends on rounding, and the page says so.
- `node agent_app/test_chat.js` tests the "In words" mode end to end in Chromium (serve `agent_app` on port 8765 first).
  A stand-in for Claude calls the two page tools. `test_chat.js` asserts (exits 1 on any failure):
  - the form values equal the tool inputs;
  - the page's level equals `AgentCore.decide` on the same features, in a scenario where the level depends on the
    features;
  - invalid tool calls are rejected with an error;
  - 180 degrees with one condition is not a corner;
  - the history is carried to the second turn;
  - `features_used` comes back without float noise (12 significant digits: aspect 3 as 3, aspect 25 clamped as
    9.97418245481); the level is still decided from the unrounded values;
  - the rules sent to Claude ask for the answer in the language of the engineer's latest message (judged by its
    sentences, not its technical terms), every number copied with the digits 0-9 and not rounded, and the level as the
    tool returned it, with only its words translated. The test also checks that:
    - rule 1 says the engineer may write in any language;
    - a message without a full sentence is judged by its own other words first, then by the latest earlier message
      that has such words, then English;
    - Claude's own questions are in the same language;
    - numbers are copied with the digits 0-9 and a decimal point (also from Arabic-Indic digits or a decimal comma),
      not rounded;
    - targets and errors are given in percent, and a target given as a fraction is converted (0.005 is 0.5%);
    - a target stricter than all three becomes 0.001;
    - no other number is quoted (counts may be words);
    - the answer has at most six short sentences, with the six items listed word for word, and the rules contain no
      other sentence limit;
    - the two older wordings that contradicted these ("quote only numbers that the tools returned" and a word-count
      majority) are gone;
  - each chat message's direction and `lang` follow the share of its words written in a right-to-left script (Arabic,
    Hebrew, Syriac, Thaana): at least half gives `dir="rtl"`, otherwise `dir="ltr"`, no words `dir="auto"`. A
    right-to-left message in Arabic script without Persian or Urdu letters gets `lang="ar"`, any other right-to-left
    message `lang=""` (unknown), a left-to-right one no `lang`. Cases: an Arabic question and answer; Arabic text that
    starts with `rel_L2`, with a class name (`B_nh_cook`) or with a digit; an Arabic question with a few English
    technical words; exactly half Arabic words; a mostly English sentence with one Arabic word (left to right); a
    Persian question, two Urdu questions (one with only Urdu-specific letters), a Hebrew question, and Arabic with
    one Hebrew word (`lang=""`); Arabic partial text followed by an English answer or an English error (left to right,
    `lang` removed); streamed text that has no `text` field (no error, an empty bubble, the answer still arrives);
  - after a long final answer the chat is scrolled to its end;
  - each tool call Claude makes shows as a card between the question and the answer (in the plate scenario two corner
    look-ups and one decision per turn; turn 2 then makes one more decision, which changes all ten form fields).
    Collapsed, the card shows the state (Done or Rejected), the tool and a one-line result: "Corner look-up: 90°,
    clamped/free → exponent 0.7112", or "Agent's decision: rel_L2 within 0.3% → level 8". Only an opened card shows its
    table: the inputs as asked and the result as returned, with no raw JSON in any card (the tool's error message is
    shown as the tool wrote it). List items (nearest classes, notes, rare features) stand on their own lines; a field
    name breaks only at its underscores (`n_stress_singular` has two break points, and in every opened card no part between
    underscores is split), but one with more than 24 characters
    in a row without an underscore may break anywhere, so the chat gets no wider; an input that is not an object is
    shown as `input`. A rejected call gets a card whose border and state word have the page's red (`--bad`), one for
    each rejected call; its one-line result is the tool's message without the tool name, cut after a whole word and
    marked "…" when it is longer than 160 characters, and the table has the full message. The tools return and throw
    exactly what they did without the cards: the results have the same keys, and the error keeps its tool prefix. If the
    card's own code fails, the card shows a note and the tool's result or error is unchanged. Only an accepted decision
    card has the button "Open in By features"; its accessible name names the decision ("Open in By features: rel_L2
    within 0.3% → level 8"). The button puts that call's values back into the form, switches to By features and moves
    the focus to the first field: all ten of turn 1's values, and level 8, after turn 2's last decision changed every
    one of them. These buttons are disabled while an answer is running (an earlier card's button and the new one) and
    enabled when it is complete. After each card, the chat scrolls to its end, so the newest card and "Thinking…" stay
    in view. A tool call of a cleared conversation adds no card. A turn of eleven calls (both tools, valid and rejected,
    an input that is not an object, a warning, a clamped value) checks every card: its table equals every input and
    the whole result (or the full message), the chat is at its end after it, and each accepted decision's button reads
    "Open in By features" with a name that gives that decision's quantity, target and level; it ends with a decision at
    rel_L2 0.3%, the state the From memory checks after it are written for;
  - the answer's 3 px bar sits at the start of the line: on the left of a left-to-right answer, on the right of a
    right-to-left one;
  - the page throws no errors.
- Known limit of the `lang` mark: only Arabic is recognised. German, French or any other left-to-right text is still
  declared as English (it inherits the page's `lang="en"`). Hebrew text, and Persian or Urdu text that contains one of
  their own letters (پ چ ژ گ ک ی ٹ ڈ ڑ ں ھ ہ ے), is declared unknown (`lang=""`), not as its own language; a short
  Persian or Urdu text without any of these letters is declared Arabic.
- Known limits of the rule checks in test_chat.js (they read the rules' text, not Claude's answers):
  - the length check counts the English word "sentence" in the rules, so a limit worded otherwise (lines, words, a
    paragraph, another language) or placed outside the rules (a tool description) would not be caught;
  - the check for the older contradicting wordings is case-sensitive and looks for those exact phrases.
- Other known limits of the direction rule (found by the verifier; none affects the agent's decision):
  - Arabic in which half or more of the words are Latin names (for example a list of class names) is shown left to
    right; a short sentence, or the start of a streamed answer, can therefore flip.
  - Words are split at apostrophes, hyphens and Arabic vowel marks, so "Neo-Hookean" counts as two words and a fully
    vowelled Arabic word as several.
  - Right-to-left scripts other than Arabic, Hebrew, Syriac and Thaana (for example N'Ko) are shown left to right.
  - Kurdish in Arabic script is declared Arabic; Arabic written with the letter گ is declared unknown.
  - The question box uses the browser's own rule (`dir="auto"`, first strong letter): an Arabic question that starts
    with rel_L2 is typed left to right, and shown right to left once sent.
- The record table in the app was compared cell by cell with `dashboard/nb_memory.csv`. All 12 cells are equal.

## What could not be tested here

- The real Claude call in the "In words" mode. It runs on the viewer's own claude.ai account, with no API key, and asks
  for consent on first use. The quality of Claude's translation is checked only when Omar tries it.
- A real Arabic answer from Claude: whether it answers in Arabic, copies the numbers and the level unchanged and keeps
  the quantity and class names. The test's Arabic answers come from the stand-in.
- A screen reader switching to an Arabic voice on `lang="ar"`. The test checks only that the attribute is set.
- How the dashboard looks with its data. The page checker available in this session cannot load the dashboard's
  stored data. The data-artifact type says that, when someone opens the page, the viewer stores a check of it at
  `data/users/<id>/check`. The main session looks there on every wake of the work loop; nothing has been stored yet,
  so this has not been seen working.

## After the large-scale (LS) pilot

Add an LS section to the dashboard from the scored results of `round_ls score`, with the same checks in
`dashboard_data.py`.
