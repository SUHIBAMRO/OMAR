"""Record a person's confirmation of an assumed input of a finished run (2 Dec 2026).

The sensitivity step (stage A) asks a person to confirm an assumed input when it changes the
results by more than their numerical uncertainty. This module records the answer in run.json:
a step of kind "human intervention" (actor person, status confirmed) and an entry in
`person_confirmations`; the open request is marked resolved. Nothing is recomputed: the run
already used the assumed value, so a confirmation leaves the results unchanged. The request
still counts as a human intervention of the run.

    python -m omar_pfem.verification_agent.confirm_input <run> <param> "<statement>" [--by NAME]
"""
import argparse
import datetime
import json
import os

from omar_pfem.verification_agent.autonomous import RUNS, step_kind


def confirm(run_name, param, statement, by="Omar Amro", date=None):
    f = os.path.join(RUNS, run_name, "run.json")
    run = json.load(open(f))
    date = date or datetime.date.today().isoformat()
    open_req = [i for i, s in enumerate(run["steps"]) if s.get("status") == "needs_person"
                and f"assumed {param}" in s.get("detail", "") and not s.get("resolved")]
    if not open_req:
        raise ValueError(f"{run_name}: no open request to confirm {param}")
    for i in open_req:
        run["steps"][i]["resolved"] = {"by": by, "date": date, "answer": "confirmed"}
    value = run.get("description", {})
    detail = f"{by} confirmed the assumed input {param}: {statement} (recorded {date})"
    run["steps"].append({"stage": "A", "actor": "person", "status": "confirmed",
                         "kind": step_kind("A", "person", "confirmed"), "detail": detail,
                         "confirms_steps": open_req})
    run.setdefault("person_confirmations", []).append(
        {"param": param, "statement": statement, "by": by, "date": date,
         "assumed_inputs": value.get("assumed")})
    json.dump(run, open(f, "w"), indent=1, default=str)
    return detail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("param")
    ap.add_argument("statement")
    ap.add_argument("--by", default="Omar Amro")
    a = ap.parse_args()
    print(confirm(a.run, a.param, a.statement, a.by))
