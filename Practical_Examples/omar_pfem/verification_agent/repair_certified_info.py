"""One-off repair (29 Nov 2026) of stored runs after the note_certified fix in autonomous.py.

The stored certified_info kept the FIRST state's limit and U. For every quantity that the run's
latest state verifies, the record is replaced by that state's values; the old record is kept
under "earlier_record". A quantity retained under the decision of 27 Nov (latest state does not
verify it) keeps its record and limitation. The latest state is the graded one if the last
experiment refined graded meshes, else the uniform one. Verdicts do not change.

    python -m omar_pfem.verification_agent.repair_certified_info
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GRADED = {"graded_meshes", "finer_graded_level"}


def latest_state(run):
    acts = [e.get("action") for e in run.get("experiments", []) if "k" in e]
    if acts and acts[-1] in GRADED and run.get("graded"):
        return run["graded"]
    return run.get("verdicts") or {}


def repair(run):
    changed = []
    st = latest_state(run)
    for q, e in (run.get("certified_info") or {}).items():
        r = st.get(q) or {}
        if r.get("final") != "CERTIFIED" or r.get("limit") is None or r.get("U") is None:
            continue
        lim, u = r["limit"], r["U"]
        if e.get("limit") == lim and e.get("U") == u:
            continue
        old = {k: e.get(k) for k in ("limit", "U", "U_abs", "finest", "limitation")}
        e.clear()
        e.update({"U": u, "U_rel": u, "U_abs": abs(u * lim), "limit": lim, "finest": r.get("finest"),
                  "earlier_record": old, "repaired": "29 Nov 2026: record follows the latest state"})
        changed.append(q)
    return changed


def main():
    root = os.path.join(HERE, "autonomous_runs")
    log = {}
    for g in sorted(os.listdir(root)):
        f = os.path.join(root, g, "run.json")
        if not os.path.exists(f):
            continue
        run = json.load(open(f))
        ch = repair(run)
        if ch:
            json.dump(run, open(f, "w"), indent=1, default=str)
            log[g] = ch
            print(g, ch)
    json.dump(log, open(os.path.join(HERE, "repair_certified_info_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
