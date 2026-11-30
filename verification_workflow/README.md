# Autonomous verification workflow: the two working files

This folder holds ONLY the autonomous-verification-agent work (from 16 November 2026).
The earlier paper (CAS manuscript, neural-operator surrogates) is separate and is not tracked here.

| File | What it is | How it is kept |
| --- | --- | --- |
| `MASTER_RECORD.pdf` | Every detail of this work. Exported from the Claude Doc https://claude.ai/artifact/TxqNDDeH6KfLnrUxxZvStX | Updated FIRST after every new result; re-exported here |
| `Autonomous_Verification_Workflow_Update.pdf` | The short update sent to Professor Rabczuk. Exported from the Claude Doc https://claude.ai/artifact/C3FWCqKa1SQSCF5pMjTYps (clean rewrite of 29 Nov; the earlier draft was SHzG8eeXHEGBzcfPusnqPi); every number checked by `report27_claims.py` in CI | Updated in place from the master; when Omar sends it, a dated copy goes to `sent/` |
| `Update_email_DRAFT.txt` | The email for the NEXT update (created when the next update is ready) | Omar sends it himself; nothing is sent from the workspace |

Archive: everything older stays in `advisor_feedback/` (sent reports of 18 and 26 November,
Professor Rabczuk's replies of 19 and 27 November, unsent versions and drafts, notes, papers),
because scripts and CI read those paths. Section 12 of the master record lists them.

Sent so far (dated copies in `sent/`): update of 27-29 November with its email, sent 30 November 2026.
Replies are kept verbatim in `correspondence/` (from 30 November on; older ones in `advisor_feedback/`).
