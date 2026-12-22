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
