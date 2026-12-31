# Autopilot: how one scheduled run works

Omar asked (30 Dec 2026) that the work keep going around the clock: find errors, fix them, test, confirm, and grow the
project. A scheduled task starts a fresh Claude session every few hours, and that session follows this file. Nothing
here overrides CLAUDE.md; where they differ, CLAUDE.md wins.

## 1. Start (5 minutes at most)

1. Work on branch `claude/practical-lamport-2k3504`, with Omar's explicit permission:
   - `git fetch origin claude/practical-lamport-2k3504`
   - `git checkout -B claude/practical-lamport-2k3504 FETCH_HEAD`
2. Read CLAUDE.md, this file, `WORK_QUEUE.md`, and the last 150 lines of `PROJECT_STATUS.md` (the whole file is too long).
3. If the last status entry says another run started less than 3 hours ago and did not finish, stop at once and report
   that. Two runs must never work at the same time.
4. Append one line to PROJECT_STATUS.md: `- <UTC time> AUTOPILOT run started: <item>`. Commit it and push.

## 2. Choose one item

- Take the first item in WORK_QUEUE.md marked `[auto]` whose "blocked by" is empty.
- Do one item per run, within about 2 hours. A larger item is split in the queue, and only its first part is done.
- If no `[auto]` item is free, do the quality pass: the review team reviews the commits of the last 24 hours (step 3).
- If that finds nothing either, stop and say so. Never invent work, restyle, or reword for the sake of change.

## 3. Work and check: the review team

Do the item. Then, for every change, run the four agents in `.claude/agents/`, in this order:

1. **reviewer**: finds errors in the change, with evidence.
2. **fixer**: fixes exactly those errors.
3. **tester**: runs the exact code path end to end in an isolated copy, and gives PASS or FAIL with the real output.
4. **verifier**: re-checks every fix and every number independently, and gives CONFIRMED or REJECTED.

- Anything REJECTED goes back to the fixer, twice at most.
- Commit only after the verifier says ALL CONFIRMED.
- If it is still not confirmed after two rounds, undo your own uncommitted changes (`git checkout -- <files>`), and
  write in the queue what failed and why.

## 4. Never, in an autopilot run

- Any cluster command, or any instruction to Omar to run one. Bundles and guides may be prepared; Omar submits.
- Any email or message to anyone, any comment on GitHub, any sharing of a page. Drafts only.
- Changing a pre-registration, an acceptance criterion or a scored result after the data exist.
- Changing a number in the paper, the report or an email draft unless the verifier recomputed it from the data.
- Deleting files that the run did not create; force-pushing; opening or merging pull requests.
- Anything that costs money or cannot be undone outside the repository.
- Decisions that belong to Omar (licence, data repository, author list, what to send to Professor Rabczuk). Write
  the question into the queue under "Needs Omar" instead.

## 5. Finish

1. Update WORK_QUEUE.md:
   - mark the item done, with its commit;
   - add new items that the work showed are needed.
2. Append to PROJECT_STATUS.md:
   - `AUTOPILOT run finished`;
   - what was done;
   - the evidence (test and verifier results);
   - the commits;
   - what is left.
3. Push to the branch:
   - Fetch first. If the remote has new commits, merge them (`git merge --no-edit FETCH_HEAD`); never rebase or
     force-push.
   - Retry network errors up to 4 times.
4. End with three short lines in simple Arabic for Omar's phone:
   - what was done;
   - whether anything needs him;
   - what comes next.

## Continuous loop in the working session (Omar, 30 Dec 2026)

Omar's request, in his words: "keep going without asking me, keep developing and fixing around the clock, all the
time, without stopping."

A reminder held outside the container (send_later) wakes the working session every hour (Omar, 31 Dec 2026, 10:16
local time: "make the automatic work every hour"; it was every 10 minutes before). It runs until Omar says stop, and at
most until 29 Jan 2027.

Each wake does the following:

1. If a review-team or research agent is still running, only check the dashboard's
   `data/users/u_wZUCWMeQsa244wughoNcZQ/check` and `runs`, then re-arm (step 5).
2. Otherwise:
   - read the dashboard's check and runs, and fix any fault they report;
   - take the next unchecked item of WORK_QUEUE.md, alternating:
     - "Interfaces sprint" S items (build or fix);
     - R items (research with the built-in web search, primary sources read, findings with their links in
       verification_agent/interfaces_research.md).
   - When the sprint list is done, take the `[auto]` items under "Next".
3. Check every change with the review team (reviewer, fixer, tester, verifier). Commit only after ALL CONFIRMED.
   Then update the artifacts, tick the item, add to PROJECT_STATUS.md, and push.
4. Report to Omar in one or two lines of simple Arabic. Do not ask him anything that the rules above let Claude decide.
5. Keep exactly one pending reminder: cancel any other one first with delete_trigger. Then arm the next one with
   send_later, in 60 minutes, with the same message.

Section 4 above, "Never, in an autopilot run", applies here unchanged.
