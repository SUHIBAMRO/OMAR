# Cluster work from Omar's laptop (local Claude session)

Why: the Windows Claude app does not yet offer Remote Control folders to cloud sessions, so the cloud session
cannot reach the laptop. A local Claude Code session on the laptop does the cluster steps instead; the cloud
session keeps the analysis, scoring and report. Omar lifted the earlier "no AI agent on the cluster" rule
(it was his own precaution, 22 Dec 2026); the conditions below stay.

## One-time setup (Omar, on the laptop)

1. SSH key (done 22 Dec): `ssh-keygen -t ed25519`, all questions answered with Enter.
2. Copy the key to the cluster (needs the cluster password once, typed on the laptop keyboard):

       type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh gole3157@cslogin.tu-ilmenau.de "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"

3. Test (must print the host name WITHOUT asking for a password):

       ssh gole3157@cslogin.tu-ilmenau.de hostname

4. Claude Desktop: Code tab, new LOCAL session in the folder `omar_cluter`; paste the message below.

## Message for the local session (paste as it is)

```
You operate the TU Ilmenau HPC cluster for Omar from this Windows laptop with:  ssh gole3157@cslogin.tu-ilmenau.de  (key login, no password).
Project on the cluster: ~/OMAR_z/Practical_Examples. Guides on GitHub (branch claude/claude-code-question-d307wp, folder transfer): round_MSR.md, round_NB.md and round_V4.md, raw files at https://github.com/suhibamro/omar/raw/claude/claude-code-question-d307wp/transfer/<file>
Rules:
- Ask Omar before EVERY bsub, bkill, rm, mv or overwrite on the cluster. Read-only commands (bjobs, ls, cat, grep, tail, md5sum, quota, df, du, tar czf of results into ~) are fine without asking.
- Never print, copy or send keys or passwords.
- In LSF .out files count failures with grep -c '^FAILED' (line start), not 'FAILED'.
- Copy files with  scp -O  (the cluster needs -O).
- Reply to Omar in simple Arabic, one step at a time; English commands each on their own line.
Task 1 (round MS-R, running): run bjobs. If msR or ms3R jobs still run, report how many are RUN/PEND and stop. When none remain: run the two commands under "Checks and retrieval" in round_MSR.md, show the check lines, then  scp -O gole3157@cslogin.tu-ilmenau.de:~/round_MSR_results.tar.gz $HOME\Downloads\  and tell Omar the md5 and that he should upload the file to the cloud chat.
Task 2 (round NB, prepared, not submitted): download round_NB.tar.gz (raw link above) to Downloads; check its md5 is a2b6a9554d9ca174fa8327d227284753; scp -O it to the cluster home; run step 3a of round_NB.md (quota -s; df -h ~; du -sh ~/OMAR_z) and show Omar the result. If at least 150 GB are free, ask Omar for a yes, then run the one-line command of step 3b exactly as written and show the "Job <...> is submitted" lines.
Task 3 (round V4, prepared, not submitted): download round_V4.tar.gz (raw link above), check md5 004e792e100d1eaed14ea6cb9aa0bb57, scp -O it to the cluster home; after Omar's yes run the one-line command of step 3 in round_V4.md and show the "Job <...> is submitted" lines.
Task 4 (later, when asked): the "Checks" and "Retrieval" commands of round_NB.md / round_V4.md, then scp the results tar.gz to Downloads.
```

## What comes back to the cloud session

The results archives (`round_MSR_results.tar.gz`, later `round_NB_results.tar.gz`) uploaded in the cloud chat,
plus the job numbers of the submissions (recorded in PROJECT_STATUS.md).
