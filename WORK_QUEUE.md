# Work queue

The autopilot (AUTOPILOT.md) takes the first free `[auto]` item. The tags mean:

- `[auto]`: Claude can do it alone.
- `[Omar]`: needs Omar (cluster, uploads, decisions, emails).

Done items move to the end with their commit.

## Interfaces sprint (Omar, 30 Dec 2026: every 10 minutes for two days, until 1 Jan 2027 14:00 UTC)

Scope: the dashboard, the Ask the agent app and its "In words" chat mode only. Take one item per iteration, check it with
the review team, update the artifact, commit and push. When the list is done, review again from the top; when nothing
useful is left, say so and do nothing.

- [x] S1 (done 30 Dec, commit 19718d40) Review team over all interface code and pages (dashboard_data.py,
      agent_app_data.py, agent_core.js, both index.html, tests); fix what the verifier confirms.
- [x] S2 (done 30 Dec) Chat: answer in the language the engineer writes in (Arabic included); keep numbers and level
      names exact.
- [x] S2b (done 30 Dec) Chat rules, open points from the S2 verifier: fallback language when the latest message has no sentences;
      language of a clarifying question; targets quoted as percent (target_percent) not as fractions; number words and
      Arabic-Indic digits; "five short sentences" against six required items. Tests: an Urdu case and a mixed
      Hebrew/Arabic case; rule 1's "any language" sentence.
- [x] S3 Chat: harden the tools. DONE 31 Dec (last part, a second decide_level call in one answer): from the second
      accepted decide_level call of an answer on, the result lists the answer's earlier decisions in order
      (earlier_decisions_in_this_answer: quantity, target in percent, level); rejected calls are not decisions; the page
      shows the latest. Rule 3 says when to call again (another quantity or target, or a correction; a corrected call
      gives only the corrected result; changed features mean calling again for every decision made with them), rule 5
      allows two more short sentences per further decision, the tool description says the same. test_chat.js 112 -> 123
      checks. Reviewer (0 important, 3 minor, 6 nits), fixer, tester (order gap closed), verifier ALL CONFIRMED;
      29 mutants caught, 1 equivalent.
- [x] D1 Dashboard check fault (written 30 Dec 21:54 UTC when Omar opened the page): labels_overlap in nb-l2-chart and
  nb-h1-chart. DONE 31 Dec: x-axis title touched the tick labels; L2 end labels overlapped (0.0378 % vs 0.0368 % at
  1,000 samples). nbCurve now measures margins, keeps the title inside, spaces end labels (any number), thins crowded
  ticks, drops a y label that reaches the x labels, skips models without rows. Reviewer, tester, verifier: ALL
  CONFIRMED (Chromium + Firefox, 280-1600 px, 11 fonts, 11-16 px; page values identical). Artifact files/index.html v7.
- [x] S4 App: states when something fails and keyboard use. DONE 31 Dec: memory.json 404/500/unreadable/cut/slow
      (progress, slow note at 15 s, Try again after 60 s without bytes), refused or hung claude.use('sample') (asks again;
      New conversation drops a waiting use()), New conversation during a hung answer (late answer ignored), Ctrl+Enter,
      Enter in the class box, visible two-tone focus ring on the mode buttons, tables at 360-400 px (hint, tab stop,
      scrollbar, edge shadows). Reviewer, fixer, tester, fixer, verifier ALL CONFIRMED. Artifact v 1798701033-cba2.
- [ ] S5 App: phone layout at 360-400 px and dark colours, looked at in the checker.
- [ ] S6 Dashboard: read data/users/<id>/check and runs every iteration; fix any fault the page reports.
- [ ] S7 Dashboard: wording pass for a reader outside the project (plain words, every number with its unit and base).
- [x] S8 Tests in one command. DONE 31 Dec: `cd Practical_Examples && python -m omar_pfem.verification_agent.interface_tests`
      runs dashboard_data.py, test_core.js, test_chat.js, test_states.js; one PASS/FAIL line each, exit 1 on any FAIL
      (node missing, timeout, syntax error each give a FAIL line). Verified with deliberate breaks.
- [x] S9 INTERFACES.md matches the pages and tests exactly. DONE 31 Dec: every statement checked against code, data and
      git log; test_states.js got 9 more checks (memory.json 500 / HTML / cut off, Ctrl+Enter sends, plain Enter, typed
      text kept, record-box ring, no sideways page scroll, table scrollbars), each caught by mutants; test_chat.js and
      test_core.js descriptions completed; dates and wording fixed (dashboard_data.py comments, output-identical).
      Reviewer (1 important, 10 minor, 6 nits), fixer, tester, verifier ALL CONFIRMED.
- [x] S10 (done 30 Dec) "What Claude understood": one collapsed card per tool call in the chat (corner look-up or decision, a
      one-line summary, states running / finished / error, expand for an inputs-and-result table, no raw JSON), and a
      button "Edit in By features" that fills the form. Sources: R1 (FEABench; Upadhyay and Reinhart 2026); R5
      (Amershi et al. CHI 2019 G9, G11; Posit shinychat tool UI; LangChain tool-calling states).
      Built: one card per tool call between the question and the answer (Done or Rejected; the running state is
      never visible because the tools run synchronously), a table of inputs and the whole result, the button is called
      "Open in By features" (disabled while an answer runs). Reviewer 12 findings, fixer, tester, verifier ALL CONFIRMED
      after three rounds (43 mutants each fail).
- [ ] S11 Validator in decide_level (out-of-range or inconsistent features go back to Claude once with the reason;
      warning for Poisson's ratio > 0.49). Source: R1 (Upadhyay and Reinhart 2026). (Validation, one error listing all
      problems, and the nu >= 0.49 warning were done in S1; left: limit Claude to one retry and test it.)
- [ ] S13 From memory: convergence view (measured error vs unknowns, log-log; observed order between levels; agent's
      prediction beside it). Source: R2 (ASME VVUQ introduction; NASA NPARC).
- [ ] S14 ASME terms used consistently (code verification, solution verification, discretization error, reference
      solution) on both pages and in INTERFACES.md. Source: R2.
- [ ] S15 Operator card on the dashboard (intended use, out of scope, training and evaluation data, metrics,
      uncertainty, caveats; every number asserted). Source: R3 (Mitchell 2019; SMRS 2025; Jakeman et al. 2025).
- [ ] S16 App: "Application domain of the memory" panel (feature ranges over the 5,000 classes; warning outside them).
      Source: R3 (Jakeman et al. 2025, rec. 2).
- [ ] S17 Charts: series told apart by shape or direct labels, not colour alone (memory chart first). Source: R4 (UK
      Charts checklist; WCAG 1.4.1).
- [ ] S18 One sentence after each chart stating its message (chart type first; numbers from the data). Source: R4.
- [ ] S19 Target size >= 24x24 CSS px or spacing exception, focus never hidden, measured at 1200 and 400 px. Source: R4
      (WCAG 2.2: 2.5.8, 2.4.11).
- [ ] S12 Dashboard sentence: reference-checked accuracy and a published miss rate, against the run-success checks of
      FE agents (FeaGPT, FEABench); wording checked by the verifier. Source: R1.

Research (Omar, 30 Dec: "keep searching the internet, research and other agents; find updates and improvements, add them,
keep it world-class and organised"). One R item per iteration, alternating with the S items.

Rules for the research:
- Use the built-in web search (no paid services) with generic queries, never Omar's name, project or data.
- Write every finding with its source link and date into `verification_agent/interfaces_research.md`.
- Turn a finding into a new S item only if it clearly helps a reader of these pages, and cite the source.
- Build it only through the review team. Never copy another product's look or text.

- [x] R1 (done 30 Dec, interfaces_research.md) LLM agents for finite-element and simulation work (papers and tools, 2024-2026): what they show the user, and
      how they explain their decisions and their limits.
- [x] R2 (done 30 Dec, interfaces_research.md) Solution verification standards and how they are reported: ASME V&V 10/20, grid convergence index, Richardson
      extrapolation. Does the app need a convergence or uncertainty view?
- [x] R3 (done 30 Dec, interfaces_research.md) Model cards and datasheets for surrogate models and neural operators: what the dashboard should state about
      the training data, the validity range and the failure cases.
- [x] R4 (done 30 Dec, interfaces_research.md) Accessibility and data-visualisation standards (WCAG 2.2, colour-blind-safe palettes, tables beside charts):
      an audit of both pages.
- [x] R5 (done 30 Dec, interfaces_research.md) Chat-with-tools patterns: showing the tool calls and their results in the chat, and citing the tool output in
      the answer. Should the "In words" mode show its tool calls?
- [ ] R6 When R1-R5 are done: search again for anything new each day (new papers, tools, standards), and add only what
      passes the rules above.

## Next

1. `[auto]` **Review team on the agent interfaces.** Covers `dashboard_data.py`, `agent_app_data.py`,
   `agent_app/agent_core.js`, both `index.html` pages and the tests. Done when the verifier gives ALL CONFIRMED and
   `node agent_app/test_core.js` and `test_chat.js` pass. The changed pages go to the artifacts through the main
   session.
   Blocked by: none.
2. `[auto]` **Paper number audit.** Run `paper/platform_paper/audit_numbers.py` and fix every failing check, so that
   every number in the paper matches its data file. Done when it reports all checks passing and LaTeX builds with 0
   errors.
   Blocked by: none.
3. `[auto]` **check_figures.py without local data.** It stops with FileNotFoundError when data exist only on the
   cluster. Make it skip such figures with a clear "not checkable here" line, and keep the result identical when the
   data exist (prove it).
   Blocked by: none.
4. `[auto]` **Phase 0c: scalable 3D operators (task #3).** Write the design and a pre-registration draft: architecture,
   memory per sample at 10^5-10^6 nodes, training cost, acceptance criteria. Draft only; Omar approves before anything
   runs.
   Blocked by: none.
5. `[auto]` **Large-study pre-registration draft.** Covers the full LS ladder after the pilot: sizes, limits, the
   test of the early CPU slow-down (cause unknown; whole-node jobs, `bsub -x`, as one proposal to test), and acceptance criteria written before any data.
   (Superseded 31 Dec by the frozen LSD plan, post_hoc_labels: time per sample = setup + Newton of the successful
   attempt, failed attempts NOT included, guard 3x, then LSD's own wall times; the earlier wall-clock idea was not used.) both include the early slow-down; T1, C2, C3 have references; C4 needs about 397 GB at level 48, C5 232 GB at level 48, C6 180 GB at level 64.
   Blocked by: none (pilot scored 30 Dec).
   SUBMITTED 31 Dec 09:14 UTC, running not yet confirmed by go.sh status (was READY 31 Dec 06:05 UTC; Omar: "arrange the millions topic so we run it in the morning"): round LSD (round_lsd.py,
   lsd_preregistration.json frozen 02:26 UTC, round_lsd_figures.py, lsd_job.sh, lsds_job.sh, go.sh lsd, transfer/LSD_DATA.md,
   bundle transfer/lsd.tar.gz b444c3c02a85b25c9ec507c307bdf67d). Reviewer -> fixer -> tester (F1 memory guard) -> fixer ->
   verifier ALL CONFIRMED. SUBMITTED 31 Dec 09:14 UTC (Omar, 10:14 local): check OK, install OK (precheck AMG vs PARDISO
   5.8e-14, flags identical, level-4 meshes same as the pilot on T1/C2/C3/C4, plan 6b896dbc), jobs lsdf[1,13,25]=4102096,
   lsd[2-12,14-24,26-36]=4102097, lsd[37-48]=4102098 (C4, 96 GB), lsds[1-9]=4102099 (BatchGPU, waits for lsdf).
   Next: Omar runs `bash ~/go.sh status` (first look ~30 min after the start; if lsd[37-48] PENDs > 3 h, bjobs -l);
   when finished: fetch (go.sh lsd), score, figures. The bsub -x slow-down test is NOT part of LSD (own round later).
**Hourly loop STOPPED 31 Dec 10:58 UTC (Omar: "stop the hourly program for now, it is not its time; we will start it
again later"). No pending reminder. Work continues only in interactive turns until Omar restarts it.**

## PROGRAM: everything that is still missing, in full detail (Omar, 31 Dec: "we agreed to do everything missing now...
in full detail even if it takes long; and millions to billions, organised and grand")
Order (each step through the review team; every bsub needs Omar's OK; nothing sent to anyone):
P1. Paper + email revision after the ChatGPT review, all of groups A and B in "Needs Omar" below (now approved). Then the
    report (Claude Doc + PDF) and the dashboard follow the paper.
    STATUS 31 Dec 11:55 UTC: reviewer 4 important / 8 minor / 6 nits -> all fixed (first-paper description, figures
    redrawn without "certificate", TS heading, upper bounds at 100 samples and ratio 8.8 on 37 exact classes, CF
    exchangeability, Table 2 row 1.4%, email warning about the old attachment); audit 386/386, email 98/98; WIP patch
    commit 35328675; tester running.
P2. Local analyses from stored data (group C): agent ablation; break-even on the 37 matched classes; train/test
    similarity; class-clustered conformal check; the 100-sample costs for email point 2. Each with figures.
P3. Billions feasibility (item 9) through review, then into paper and report.
P4. SCALE LADDER (transfer/SCALE_LADDER_PLAN.md, draft): R7 1e7 with the current code (prediction frozen first), the
    distributed engine (dolfinx + PETSc, conda-pack, equivalence test <= 1e-8), R8 1e8, R9 1e9. Needs the cluster facts
    (Omar's one read-only command, 31 Dec).
P5. Cluster experiments (group D): levels > 8 for some of the 163 bounded classes; stress/H1 convergence on a sample;
    3D operators on LSD data (item 10); slow-down test (item 14); C5/C6 reference completion (item 13).
P6. Drafts for Omar and Professor Rabczuk (group E): abstract at the journal's limit, highlights, declarations
    (funding, competing interests, AI use), relation to the first paper, title options, length plan (main text +
    appendix).
P7. Data release package (item 11).

## Open items, all prepared now (Omar, 31 Dec 10:30 local: "the things we haven't done, let's do them, prepare them all")
Internal (Claude does them, each through the review team): items 7 and 8 below, then
9. `[auto]` **Billions of unknowns: feasibility note.** From the measured memory and time per unknown of the LS pilot,
   extrapolate to 10^7, 10^8 and 10^9 unknowns; say what one node, the queue limits and the cluster allow; list the missing
   capabilities (distributed mesh, assembly, AMG, I/O over many nodes) WITHOUT implementing them (Professor Rabczuk's
   instruction of 27 Nov: the agent decides feasibility and lists missing capabilities). Draft for the email and the report.
   STATUS 31 Dec 10:50 UTC: scale_feasibility.py + figure; reviewer 5 important / 9 minor -> reworked (per-queue limits,
   GPU queue MEMLIMIT, solve time with setup and failed attempts, post-hoc label, verification in the verdict) -> tester running.
   31 Dec 11:55 UTC: verifier round 4 confirmed A, B, D; label placement (C) still touched lines at some node sizes ->
   round 5: labels placed from measured text boxes; scan over 316 node sizes running. cluster_facts.py parser and
   transfer/CLUSTER_FACTS_QUERY.md (the read-only command) written.
10. `[auto]` **Phase 0c (task #3): 3D operators on the LSD data.** Design + pre-registration DRAFT (architectures that
   scale to 10^5-10^6 nodes, memory per sample, training cost, break-even against the measured FEM cost, acceptance
   criteria). Omar approves before anything runs; training waits for the LSD data.
   STATUS: draft transfer/LS_PHASE3_OPERATORS_DESIGN.md, reviewer running.
11. `[auto]` **Data release package.** Manifest of the paper's data and code (paths, sizes, md5), README with the
   reproduction commands, ready for the repository and licence Professor Rabczuk chooses.
   STATUS 31 Dec 16:10 UTC: reviewer -> fixer -> tester (tests 1-3 PASS; README/DATA_CARD wording errors found, incl. the new LSD sentence) -> fixer running. Inventory now 99 pre-registrations, 89 scores; regenerate inventory.json right before the commit.
   31 Dec 11:55 UTC: reviewer 5 important / 14 minor -> fixer fixed all (DATA_CARD sentence added after); tester running.
Cluster (prepared here; Omar's OK before any bsub):
12. **Read-only: memory of the cluster nodes** (lshosts), to know whether the references of C4, C5, C6 can be completed.
13. **Reference completion round for C5 and C6 (and C4 against its exact solution)** on large-memory nodes; prepared
   after item 12's output, pre-registered, tested end to end locally at small scale.
14. **CPU slow-down test round**: whole-node jobs (bsub -x) against shared nodes, pre-registered, small.
   STATUS 31 Dec 16:10 UTC: SUPERSEDED by item 15. The design reviewer found the likely cause locally (the dense
   coarse-grid pinv of the AMG hierarchy, not the node sharing), so the cluster test would show nothing; the draft
   goes to the fixer only to be replaced by a pointer to round SD.
15. `[auto]` **Round SD: cause of the LS pilot's early CPU slow-down** (post hoc w.r.t. LS; sd_preregistration.json
   frozen 31 Dec 15:55 UTC, amendments 1-4 before any hypothesis result: memory limit 11.5 GB on the pilot's peak;
   local meshes differ from the cluster's gmsh build, so size-matched local levels, fractional where needed; coarse
   calls timed inside the real solve; SD4 not testable locally). round_sd.py: for 32 pilot levels, the first linear
   system with the default (dense pinv) and the splu coarse solver; SD1 coarsest-level separation, SD2 rank
   correlation with the cluster's excess per solve, SD3 splu at most half the time with the same iterations.
   STATUS: tested end to end in an isolated copy (run, second run does nothing, score, figures); full run started
   31 Dec 16:05 UTC (log scratchpad/sd_run.log). Then: score, figures (tidy labels; add `round_figures sd` after the
   feasibility commit), review team; if SD1+SD3 hold: replace "The cause has not been identified" in the paper
   (labelled post hoc), and a splu coarse solver in ls_solver for FUTURE rounds only, after an output-identity proof
   on full Newton solves (round LSD keeps the old code; its solutions stay valid, only timings are affected).
   An exact test on the pilot's own meshes needs the cluster (small job, Omar's OK).
Omar only: send the email; licence and repository; author list; try "In words" once (a sample question is in
INTERFACES.md).

7. DONE 31 Dec (commit below, ALL CONFIRMED). `[auto]` **Email draft of 30 Dec: one outdated sentence.** Point 7 says the large 3D data set "will be pre-registered
   before it is generated"; it was pre-registered (lsd_preregistration.json, frozen 31 Dec 02:26 UTC) and submitted at
   09:14 UTC. Update the draft only (Omar sends), re-run check_email_numbers.py. The billions statement (memory per unknown
   17.3-19.7 kB, distributed multi-node solvers missing) is moved to item 9 on purpose: it goes into the report first, so
   the email can quote checked numbers.
8. DONE 31 Dec (same commit, ALL CONFIRMED). `[auto]` **audit_numbers.py exit code.** It exits 0 when a check fails (tester note of 30 Dec, still open). Make it
   exit 1 on any failed check; prove the report is unchanged when all checks pass.
6. DONE 30 Dec: LS pilot fetched, scored (8 of 10), figures, paper, report (rev 368, PDF 80 pages), email draft and
   dashboard LS section (page version 6). See PROJECT_STATUS.

## Needs Omar

- **Paper revision after the ChatGPT review (Omar, 31 Dec: "give me a list of updates before you do anything").** Each
  point checked against main.tex; list given in the chat, NOTHING changed yet. Groups: (A) text fixes: break-even as an
  upper bound for 163 of 200 classes in abstract, conclusions and email; "error certificate" -> a-posteriori error
  estimate (Professor Rabczuk, 27 Nov: "Certified means guaranteed bounds"); 168 = 128 DeepONet + 40 Transolver-FiLM;
  intro contribution 1 (training data for 910 classes); soften the 817-class sentence; 1.4% dangerous misses in the
  abstract and Table 2; cost-regret trade-off 1.21 vs 1.08; limits of the repair (J>0 at quadrature points, local,
  other hardware), of conformal risk control (within-class dependence) and of the warm-start cause (inference);
  Table 1 note (593,729 stored); define "numerically verified" with its limits; scope (compressible neo-Hookean);
  Algorithm 1; Figure 53. (B) email points 2 and 5. (C) local analyses: agent ablation, break-even on the 37 matched
  classes, train/test similarity. (D) cluster: levels > 8 for some of the 163 classes, stress convergence, 3D operators,
  slow-down test. (E) Omar/Professor: length (35-45 pages + appendix), title, declarations, abstract (466 words; check
  the journal's limit). Waiting for Omar's choice.
- Data repository and licence for the paper's data and code.
- The author list.
- When to send the email to Professor Rabczuk (draft ready with the LS results: verification_workflow/2026-12-30_email_update_DRAFT.txt, report PDF of 30 Dec, 80 pages).
- Try the "In words" mode of the Ask the agent app once, and say how Claude's answer read.

## Done

- 30 Dec: interfaces (dashboard, app, chat). Commits cbf33a99, 751036cb, 1ac28adb, f104f94c.
- 30 Dec: review team agents in `.claude/agents/`. Commit 08c7540d.
