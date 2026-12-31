# The agent's interfaces

There are three ways to see and use the verification agent outside the code. Two pages hold them, and both are
private claude.ai artifacts owned by Omar. Nobody else can open them unless he shares them.

| Interface | Link | What it shows | Source in this folder |
|---|---|---|---|
| Dashboard | https://claude.ai/artifact/3D6Qhhxbt274qUgzgd1jPv | All 253 pre-registered predictions by study; round NB's choice of mesh level from memory; round NB's operator learning curves, break-even numbers and 11 predictions; a von Mises error map; the scored large-scale (LS) pilot: six 3D bodies at up to millions of unknowns, a convergence figure and its 10 predictions | `dashboard/index.html`, data from `dashboard_data.py`. Two pictures are uploaded images: the LS figure is `figures/ls/ls_convergence.png` (uploaded 30 Dec); the von Mises map is an uploaded image whose source was not recorded (its caption and content match `figures/ggh/maps_von_mises.png`) |
| Ask the agent: by features or from memory | https://claude.ai/artifact/9Sz7CfgnpLwTYCQaad4Jdt | The coarsest mesh level the agent trusts for a problem and a target error, with its nearest classes, corrected errors per level, its round NB record and, for a class from memory, whether the choice was right | `agent_app/index.html`, `agent_app/agent_core.js`, data from `agent_app_data.py` |
| Ask the agent: in words | the same page, mode "In words" | Claude turns a description into the eight features (corner exponents come from a table) and explains the answer; every tool call is shown as a card you can open. The level always comes from `agent_core.js` | `agent_app/index.html`, `agent_app/corner_table.json` |

`interfaces_research.md` holds the web research behind these pages: each source, what it says and what it means here.

## How the numbers get there

All commands in this file run from `Practical_Examples`, unless a line says otherwise.

- `python -m omar_pfem.verification_agent.dashboard_data` writes the seven CSV files in `dashboard/`:
  `predictions_by_study`, `nb_learning`, `nb_breakeven`, `nb_predictions`, `nb_memory`, `ls_bodies` and
  `ls_predictions`. Each file is written only after its own checks pass.
  - They come from Appendix A of the paper, `nb_score.json`, `knowledge_experiment_nb.json`, `ls_pilot_score.json` and
    `ls_pilot_preregistration.json`.
  - The script reads numbers from the paper (`paper/platform_paper/main.tex`) and stops if the files differ from them,
    rounded as written there: the Total row of Appendix A; round NB's medians (DeepONet L2 at 100, 250, 500 and 1,000
    samples, H1 at 100 and 1,000; Transolver-FiLM L2 at 100 and 1,000, H1 at 1,000), class counts, training and
    generation times, median break-evens (the abstract repeats both, the conclusions the one at 1,000 samples),
    "grew in all 200 classes" and the 163 upper bounds at 1,000 samples; the round NB column of the paper's memory
    table (the four agents' misses, two mean cost regrets); and the abstract's "4.9% of 48,984 decisions on 4,082
    further verified classes"; for round LS, every row of `ls_bodies.csv` against the paper's Table tab:ls (formatted
    as written there) and the counts of `ls_predictions.csv` against round LS's row of Appendix A.
  - It checks the memory's overall misses against `nb_score.json` (NBK2, NBK4, NBK5) and the summary stored in
    `knowledge_experiment_nb.json`. NBK2, NBK4 and NBK5 are round NB's pre-registered predictions on the memory: the
    improved memory, learning as it goes, misses at most 10% of its decisions (NBK2); it misses no more than the same
    memory frozen (NBK4); the original memory misses at least 50% (NBK5).
  - A few numbers are pinned in the script, not read from a document: the totals 253 / 173 / 76 / 4 (30 Dec, round LS
    added; 243 / 165 / 74 / 4 before), also written in the report and the email draft, which the script does not
    read; the 23 upper bounds at 100 samples and the median growth 9.9 of the break-even (written in none of the
    paper, the report or the email draft); 2,412 misses, 22,624 feasible decisions, 10 of 11 predictions confirmed.
  - The dashboard reads the CSVs as uploaded files. After a change, upload the files again and point the datasets at
    the new uploads.
- `python -m omar_pfem.verification_agent.agent_app_data build KB.jsonl` writes `agent_app/memory.json` and
  `agent_app/reference.json`.
  - `KB.jsonl` stands for `verification_agent/knowledge_base_nb_cf.jsonl`, round NB's memory. It is written by
    `python -m omar_pfem.verification_agent.round_cf build`. It is git-ignored, so it must be rebuilt first.
  - `memory.json` holds the 5,000 classes, the calibration and round NB's stored decisions.
  - `reference.json` holds two sets of decisions:
    - (a) 60,000 decisions on the memory's own 5,000 classes (x 4 quantities x 3 targets). Each class is predicted from
      the others: its own record is left out of its neighbours but kept in the calibration. They are made by
      `agent_app_data.py`'s own re-implementation of the rule of `knowledge.py`, spot-checked against
      `knowledge._nearest` and `knowledge._predict` on 25 classes;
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
  - Values asserted in the script:
    - Poisson's ratio 0.3: free/free at 270 degrees = 0.5445 and at 360 = 0.5; free/clamped at 90 = 0.7112;
      clamped/clamped at 270 = 0.5952 and at 360 = 0.5; free/symmetry at 90 = null (no singular exponent below 2);
      symmetry/symmetry at 270 = 1/3 (0.3333) and at 360 = 1/2.
    - Poisson's ratio 0.45: free/free at 270 = 0.5445 and at 360 = 0.5; clamped/clamped at 360 = 0.5;
      symmetry/symmetry at 270 = 1/3 and at 360 = 1/2.
    - Every symmetry/symmetry row equals its exact smallest exponent between 0.02 and 2 (from a closed formula).
    - 355 degrees is the only angle whose exact symmetry/symmetry exponent lies below 0.02.
    - The table has 2 x (6 x 72 - 3) = 858 rows.

## Tests

All of them in one command (`interface_tests.py`), one PASS/FAIL line each and exit status 1 if any fails:

    cd Practical_Examples && python -m omar_pfem.verification_agent.interface_tests

- It runs `dashboard_data`, then `test_core.js`, `test_chat.js` and `test_states.js`. The last run took about
  2 minutes.
- `dashboard_data` passes if it exits 0, every CSV is byte-identical to the file in the working tree before the run
  (with a clean tree, the committed one) and no new CSV appeared. A changed CSV is put back and named. A new CSV file
  is named and left in place.
- The browser tests need Node.js with Playwright and its Chromium, and `agent_app` on port 8765. If nothing listens
  there, the runner starts a server and stops it at the end. If another page answers there (an older copy counts), the
  browser tests are not run: each gets a FAIL line that says why, and the exit status is 1.
- A missing `node`, a test past its time limit (900 s) or a syntax error gives a FAIL line with the reason, not a
  traceback.

Each test can also run on its own, from `Practical_Examples/omar_pfem/verification_agent`. The browser tests need a
server first: `cd agent_app && python3 -m http.server 8765`.

- `node agent_app/test_core.js` checks the browser code against `reference.json` (see above for how its two sets are
  made). It needs no browser. It asserts (exits 1 on any difference):
  - (a) the memory's own classes: the three nearest classes of 4,998 of the 5,000 classes (the two flagged classes
    below are not compared) and all 60,000 decisions;
  - (b) new problems: the nearest classes of all 60 problems and all 720 decisions;
  - the round NB miss rate recomputed from the stored decisions, 2,412 / 48,984 = 0.04924, equal to NBK2, over 48,984
    decisions;
  - 50 of round NB's stored decisions are read back (each must give a pick);
  - at most 2 classes are flagged; more is a failure.

  The last run (31 Dec) passed all of them. Two classes are flagged because they are the only class with a given
  feature: `class_A` (symmetry) and `E_nh_square_hole` (polygonal hole). For them, the ranking of neighbours depends
  on rounding, and the page says so.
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
    - rule 3 says to call `decide_level` again in one answer only for another quantity or target the engineer asked
      about, or to correct a call; that the page then shows the latest decision and its result lists the earlier ones;
      that each level is given with its own quantity and target; that a corrected call gives only the corrected
      result, its level and its notes in place of the earlier ones; and that a correction that changes the features
      means calling again for every quantity and target already decided with the old ones; rule 3 goes on with "The
      inputs of decide_level must be:", and the `decide_level` tool description ends with the same point ("From the
      second accepted call of an answer on, the result also lists that answer's earlier decisions
      (earlier_decisions_in_this_answer).");
    - the answer has at most six short sentences, with the six items listed word for word, and for each further
      decision in the same answer (rule 3) at most two more short sentences (its level with its quantity and target,
      its reasons and its record), also word for word and right after the six items; the rules contain no other
      sentence limit (the word "sentence" appears in them exactly 5 times);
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
    exactly what they did without the cards: the results have the same keys, and the error keeps its tool prefix (a later
    decision of the same answer carries exactly one more key, `earlier_decisions_in_this_answer`; see the next item). If the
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
  - two decisions in one answer: from the second accepted `decide_level` call of an answer on, the result also lists
    that answer's earlier accepted decisions in order (`earlier_decisions_in_this_answer`: quantity, target in percent
    and level), and its card's table shows them one per line. The first decision of an answer lists none, also after
    a decision in an earlier answer. Rejected calls are not decisions: after 15 rejected `decide_level` calls (and 11
    rejected corner look-ups) the first accepted one lists none, and in the eleven-call turn the five accepted decisions
    list 0, 1, 2, 3 and 4; the last of them lists the four before it, which all differ, in the order they were made.
    The page still shows the latest decision: after turn 2's second decision, its quantity (energy), its target (0.1%)
    and its level from `AgentCore.decide`;
  - the answer's 3 px bar sits at the start of the line: on the left of a left-to-right answer, on the right of a
    right-to-left one;
  - tool edge cases:
    - 92 degrees snaps to 90 (no warning); an angle below 5 degrees (4 and 1) is looked up at 5 with a warning;
    - Poisson's ratio uses the nearer row of 0.3 and 0.45, with a warning at 0.49 or above or more than 0.05 from
      both (0.2, 0.49 and 0.495 warn; 0.32 does not);
    - numbers given as strings are accepted ('270', '0.45', '1' and '0'); a hexadecimal angle string is rejected;
    - each of 15 invalid `decide_level` inputs throws with its own message and leaves the page unchanged;
    - aspect 25 is clamped to exp(2.3) = 9.97 and `lambda_min` 0.01 to 0.02, each with a note, and the page's level
      equals `AgentCore.decide` at the clamped value;
  - a cleared conversation: a question still running when New conversation is pressed was sent with the old history
    (7 messages); its late tool call throws ("new conversation"), changes nothing on the page and adds no card; the
    chat stays empty; the next question starts with 1 message;
  - From memory mode: an empty or unknown class name clears the answer (level, reasons, bars, the screen-reader
    table, nearest classes, verdict); `B_nh_cook` is then shown again, with its chosen level marked once in the
    screen-reader table;
  - accessibility: the two sliders' `aria-valuetext` equals the value shown; the level's box is `aria-live="polite"`;
    the bar chart is `aria-hidden`, and a screen-reader table (one row per level, with a caption) stands in for it;
  - the page fits a 400 px width (`scrollWidth` at most 400);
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
  - Arabic in which more than half of the words are Latin names (for example a list of class names) is shown left to
    right; at exactly half it is still right to left. A short sentence, or the start of a streamed answer, can
    therefore flip.
  - Words are split at apostrophes, hyphens and Arabic vowel marks, so "Neo-Hookean" counts as two words and a fully
    vowelled Arabic word as several.
  - Right-to-left scripts other than Arabic, Hebrew, Syriac and Thaana (for example N'Ko) are shown left to right.
  - Kurdish (Sorani) text usually contains letters of the Persian and Urdu list above, such as ک ی پ چ, and is then
    declared unknown (`lang=""`); only a Kurdish text without any of those letters is declared Arabic. Arabic written
    with the letter گ is declared unknown.
  - The question box uses the browser's own rule (`dir="auto"`, first strong letter): an Arabic question that starts
    with rel_L2 is typed left to right, and shown right to left once sent.
- `node agent_app/test_states.js` (serve `agent_app` on port 8765 first; about 30 s) tests in Chromium what the app does
  when something fails or is slow, and its keyboard use, with a stand-in for Claude. It asserts (exits 1 on any failure):
  - loading `memory.json`:
    - answered 404 or 500: "could not be loaded (the server answered …)" and Try again; for 404 also: the focus is on
      Try again and the app stays hidden;
    - arrived but unreadable (wrong structure, not JSON, an HTML page): "could not be read … Trying again will not
      help", and no Try again;
    - cut off after 1 MB of its 3 MB (the connection drops): "could not be loaded" and Try again;
    - slow (17 s): no note in the first 1.5 s, a note after 15 s, the note cleared once loaded; a failed load shows no
      note 15 s later; the progress reads "x of y MB received";
    - no answer at all (page clock): the note at 15 s without Try again; after 60 s "nothing arrived from the server
      for 60 s", the slow note cleared and Try again, which then loads; a download whose bytes keep arriving is not cut off after 100 s and
      then loads;
    - Try again after a 404: the loading box goes, 5,000 classes are listed (not twice), and the focus moves to By
      features; pressed from the keyboard, By features gets keyboard focus with a ring on all four sides (pixel check
      below);
    - live regions: only the load message and the slow note (`role="status"`); the box around them is not live, and
      the byte counter is `aria-hidden`;
  - the chat ("In words"):
    - Ask with an empty box: a message, the focus in the box, the message cleared on typing; the status line stays in
      the page when empty;
    - Ctrl+Enter sends when no answer runs; plain Enter adds a new line and sends nothing;
    - while an answer runs: Ask is disabled; Ctrl+Enter says why ("still being written"), sends nothing and leaves the
      typed text in the box; when the answer is done that message is cleared and Ask is enabled again;
    - New conversation during an answer: Ask works at once, a status line, the focus in the box, an empty chat;
    - the dropped answer: a late chunk neither shows nor scrolls the new conversation, its late answer is not shown,
      and it does not unlock Ask while the new answer runs (the late tool call of a cleared conversation is tested in
      `test_chat.js`, above);
    - the focus order is box, Ask, New conversation;
    - the corner table answered 500: a chat message ("the corner table did not load: the server answered 500"), and
      Ask is enabled again;
    - a refused `claude.use('sample')`: a message; the next Ask asks again and gets the answer;
    - a `use()` that never settles: after New conversation the next Ask asks again and is sent; when the old `use()`
      succeeds late, nothing is sent or shown and Ask stays busy until the new answer frees it; later turns keep the
      permission and show no error;
  - From memory: Enter in the class box picks the class (the exact name in any case, else the shortest name that
    starts with the text, else one that contains it) and shows a level; Enter in an empty box picks nothing; with no
    match a note says so;
  - the two tables (nearest classes, record) at 360, 380, 400, 621, 870 and 1,200 px: each is a named region; each has
    its hint and a tab stop exactly when it is wider than its box (at least one width makes it so); the page never
    scrolls sideways (`scrollWidth <= clientWidth`);
  - scrollbars: headless Chromium hides them, so a second Chromium is started without `--hide-scrollbars`. At 360, 380
    and 400 px at least one table is wider than its box, every such table has a horizontal scrollbar at least 4 px high
    (10 px measured), and the page still does not scroll sideways;
  - the scroll shadows are dark in light colours and light in dark colours (computed style);
  - focus rings:
    - the three mode buttons, pressed and not, light and dark, at 380 and 1,200 px, and By features after Try again
      from the keyboard: judged on the pixels, because the ring was once clipped although its style was set. Each of
      the four sides must change with a contrast of at least 3:1 within 6 px of its edge, along at least 90% of it;
    - the text box, the nearest-classes box and the record box: a solid outline in the computed style (not judged on
      the pixels);
  - no page errors and no console errors on any page ("Failed to load resource" messages are expected and skipped).
- One-off check, not a test: the app's round NB record table (4 quantities x 3 targets) was compared with
  `dashboard/nb_memory.csv` on 30 Dec, when the table was added, and again on 31 Dec: misses, decisions, feasible
  decisions and percentages are equal in all 12 cells.

## What could not be tested here

- The real Claude call in the "In words" mode. It runs on the viewer's own claude.ai account, with no API key, and asks
  for consent on first use. The quality of Claude's translation is checked only when Omar tries it.
- A real Arabic answer from Claude: whether it answers in Arabic, copies the numbers and the level unchanged and keeps
  the quantity and class names. The test's Arabic answers come from the stand-in.
- Whether a real Claude keeps to the rules for a second decision in one answer: it calls `decide_level` again only for
  another quantity or target or to correct a call, keeps to the length allowance (at most two short sentences for each
  further decision), and for a corrected call gives only the corrected result. The test's calls come from the
  stand-in. Design limit: two different geometries in one message are not supported. Rule 3 allows a second call only
  for another quantity or target or a correction, and the listed earlier decisions carry no features (only quantity,
  target in percent and level), so two geometries could not be told apart.
- Screen readers. None was run. The `role="status"` lines, `aria-live`, `aria-hidden`, the region names and
  `lang="ar"` (whether a screen reader switches to an Arabic voice) are checked only as attributes.
- How the dashboard looks with its data. The page checker available in this session cannot load the dashboard's
  stored data. When someone opens the page, the viewer stores a check of it at `data/users/<id>/check`; the main
  session reads it on every wake of the work loop. It has worked once: on 30 Dec it reported overlapping labels in the
  two learning-curve charts. They were fixed on 31 Dec (page version 7). The fix was checked in a local test page that
  loads the CSV files, in Chromium and Firefox, not in the artifact viewer.
- For the dashboard: the real artifact runtime, Safari, and the viewer's own font (`--font-anthropic-sans`; the local
  test page used other fonts).
- The real claude.ai runtime when consent is refused or left open: whether `claude.use('sample')` rejects or never
  settles. The app handles both (asks again after a rejection; New conversation drops a waiting call); tested with a
  stand-in only.
- Other browsers for the app. The app's tests run only in Chromium. The app was not run in Firefox (Playwright's
  Firefox does start here, from a copy in the session's scratch folder). WebKit (Safari's engine) does not start here.
- Touch scrolling and overlay scrollbars (the hint text is the guard).

## Large-scale (LS) rounds

The dashboard's LS section (since 30 Dec) shows the scored pilot from `ls_bodies.csv` and `ls_predictions.csv`. When
round LSD (the large 3D data set, prepared 31 Dec) is scored, add its results the same way, with checks in
`dashboard_data.py`.
