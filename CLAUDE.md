# Start here

Before doing anything else in this repo, read `PROJECT_STATUS.md` at the
repo root. It is the single source of truth for what's done, what's in
progress, and what's still pending on this project (PFEM/Transolver
hyperelasticity neural-operator report for Omar Amro, advised by Prof.
Timon Rabczuk). Chat history resets between sessions; this file does not.

Update `PROJECT_STATUS.md` whenever a task finishes or a new one starts,
and commit+push the update, so the next session (or the next `claude.ai`
tab) picks up exactly where this one left off.

# Working mode (Omar, 22 Dec 2026)

Work autonomously. Do every piece of internal work without asking first: code, analysis, scoring, tests,
report and document updates, drafts, cluster bundles and guides, PROJECT_STATUS updates, commits and pushes.
Finish everything that can be finished, and prepare everything that needs a later step, before ending a turn.
Do not stop to ask "shall I continue?". Ask Omar only for:
- anything sent to Professor Rabczuk or other people (Omar sends all emails himself; prepare drafts only);
- cluster job submissions, kills and deletions (until the cluster is reachable through Omar's computer, and
  even then ask before bsub / bkill / rm);
- anything that costs money or cannot be undone outside the repository.
Scientific rules stay: pre-register before running, label post-hoc changes, never change acceptance criteria
after seeing results without labelling it.

# Quality rule (Omar, 23 Dec 2026): everything must be exact, no avoidable errors

"I want everything perfect: test everything, anticipate the errors that will happen and fix them before they
happen. Always work like this." Before anything is sent to the cluster or shown to Omar or Professor Rabczuk:
- Run the EXACT code path end to end locally on a small scale, through the same entry point as the job
  (`python -m ...`, the job script's commands, the same file names), in an isolated copy of the tree when it writes
  data. A smoke test through a different path does not count.
- Check every assumption against the real files: inputs exist and have the expected keys and sizes, index
  mappings of job arrays, output names, resumability (a second run does no work), the 24 h wall limit with the
  WORST measured case (not the mean), memory per sample x samples, disk, array size <= 200.
- List the failures that can happen on the cluster but not locally (other nodes, other libraries, concurrent
  jobs, network) and make the code detect them and stop with a clear message instead of producing silent wrong
  results (consistency checks, e.g. label residuals, node/element identity, minimum sample counts).
- New rounds add new files; changes to shared modules must be proven output-identical before shipping.
- Verify every number written into a report, paper or email against the data (a script, not memory).
- Bundles: md5 of the tarball and of key files, the exact commands, what the output must look like.
- Say honestly what could not be tested locally (GPU nodes, cluster-only data) and how it is guarded.

# Figures rule (Omar, 25 Dec 2026): every round produces its figures

"Every code we write from today on must produce figures." For every new round or script:
- Case studies (classes, geometries, solutions): figures that show the work and the computation: geometry and mesh,
  deformed shape, von Mises stress, error maps (prediction vs reference), inverted elements where relevant.
- GPU work: line charts of time, speed-up, throughput and memory against problem size or batch, GPU utilisation
  over time (nvidia-smi log written by the job script), training curves (loss against epoch and time).
- Figures are made from the stored results by `omar_pfem.verification_agent.round_figures <round>` (locally after
  fetch, so cluster jobs never depend on plotting), saved as PNG + PDF in verification_agent/figures/<round>/,
  looked at before they are shown, committed, and listed in PROJECT_STATUS.

# Autopilot (Omar, 30 Dec 2026)

Work continues around the clock through a scheduled task. Each run follows `AUTOPILOT.md`, takes the next item from
`WORK_QUEUE.md`, and checks every change with the review team in `.claude/agents/` (reviewer, fixer, tester, verifier)
before committing. Keep WORK_QUEUE.md current in interactive sessions too.
