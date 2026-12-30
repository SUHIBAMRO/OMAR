# Work queue

The autopilot (AUTOPILOT.md) takes the first free `[auto]` item. The tags mean:

- `[auto]`: Claude can do it alone.
- `[Omar]`: needs Omar (cluster, uploads, decisions, emails).

Done items move to the end with their commit.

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
   CPU-noise fix (whole-node jobs, `bsub -x`, as a proposal), and acceptance criteria written before any data.
   Blocked by: the LS pilot results (item 6).
6. `[Omar]` **LS pilot results.** After about 08:00 cluster time on 31 Dec:
   - on the cluster: `bash ~/go.sh ls`, then `cp ~/ls_latest.tar.gz ~/0_download/`;
   - download the file in the portal and attach it in the chat.

   Then `[auto]`:
   - `round_ls score` and `round_figures ls`;
   - the paper `\pending{large-scale study}`, the report, the email draft and an LS section on the dashboard.
7. `[auto]` **LS section on the dashboard.** Comes from the scored LS results, with checks in `dashboard_data.py`.
   Blocked by: item 6.

## Needs Omar

- Data repository and licence for the paper's data and code.
- The author list.
- When to send the email to Professor Rabczuk (draft ready; waiting for the LS results).
- Try the "In words" mode of the Ask the agent app once, and say how Claude's answer read.

## Done

- 30 Dec: interfaces (dashboard, app, chat). Commits cbf33a99, 751036cb, 1ac28adb, f104f94c.
- 30 Dec: review team agents in `.claude/agents/`. Commit 08c7540d.
