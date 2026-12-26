"""Scoring of round LP (lp_preregistration.json) from lp_runs/*.json.

    python -m omar_pfem.verification_agent.round_lp score            -> lp_score.json (needs all 918 + 20 classes)
    python -m omar_pfem.verification_agent.round_lp_score interim    -> lp_interim.json (descriptive, no verdicts)
"""
import json
import os
import sys

from omar_pfem.verification_agent import round_lp as RL

HERE = RL.HERE


def _load(which):
    out = {}
    for c in RL.classes(which):
        f = os.path.join(RL.OUT, f"{c}.json")
        if os.path.exists(f):
            out[c] = json.load(open(f))
    return out


def both_meshes(run):
    """True if at least one point loses stability (unstable or collapse) at both levels of a candidate."""
    for r in run.get("rows", []):
        n = r["level"]
        a, b = r.get(f"L{n}", {}).get("status"), r.get(f"L{2 * n}", {}).get("status")
        if a in ("unstable", "collapse") and b in ("unstable", "collapse"):
            return True
    return False


def describe(ex, co):
    import collections
    d = {"excluded_done": len(ex), "control_done": len(co),
         "excluded": {k: dict(v) for k, v in _table(ex).items()}, "control": {k: dict(v) for k, v in _table(co).items()}}
    lim = [r for r in ex.values() if r["outcome"] == "limited"]
    d["limited_both_meshes"] = sum(both_meshes(r) for r in lim)
    d["limited_finest_only"] = len(lim) - d["limited_both_meshes"]
    kinds = collections.Counter(k for r in lim for k in r.get("failure_kinds", []))
    d["failure_kinds"] = dict(kinds)
    d["timeouts"] = {"excluded": sum(r["outcome"] == "timeout" for r in ex.values()),
                     "control": sum(r["outcome"] == "timeout" for r in co.values())}
    return d


def _table(runs):
    import collections
    t = collections.defaultdict(collections.Counter)
    for r in runs.values():
        t[r["reason_nb"]][r["outcome"]] += 1
    return t


def interim():
    ex, co = _load("excluded"), _load("control")
    d = describe(ex, co)
    d["note"] = "INTERIM: descriptive only, not all classes have run; no verdicts."
    json.dump(d, open(os.path.join(HERE, "lp_interim.json"), "w"), indent=1)
    print(json.dumps(d, indent=1))
    return d


def score():
    pre = json.load(open(os.path.join(HERE, "lp_preregistration.json")))
    ex, co = _load("excluded"), _load("control")
    complete = len(ex) == RL.EXPECTED["excluded"] and len(co) == RL.EXPECTED["control"]
    d = describe(ex, co)
    solver = [r for r in ex.values() if r["reason_nb"] in ("J<=0", "newton")]
    noref = [r for r in ex.values() if r["reason_nb"] == "no_reference"]
    lp1 = []
    for c, r in co.items():
        nb = json.load(open(os.path.join(HERE, "no_runs", c, "pilot.json")))
        same = r["outcome"] == "recovered" and r["reference"] == nb["reference"]
        if same:
            mine = next(t for t in r["tried"] if t["mesh"] == r["reference"]["mesh"] and t["level"] == r["reference"]["level"])
            theirs = next(t for t in nb["tried"] if t["mesh"] == nb["reference"]["mesh"] and t["level"] == nb["reference"]["level"])
            same = abs(mine["worst"] - theirs["worst"]) <= 0.01 * theirs["worst"]
        lp1.append(same)
    checks = {"LP1": all(lp1) and len(lp1) == RL.EXPECTED["control"],
              "LP2": not any(r["outcome"] == "limited" for r in co.values()),
              "LP3": sum(r["outcome"] == "recovered" for r in solver) >= 0.4 * len(solver),
              "LP4": sum(r["outcome"] == "limited" and both_meshes(r) for r in solver) >= 0.5 * len(solver),
              "LP5": sum(r["outcome"] == "recovered" for r in noref) <= 0.1 * len(noref)}
    H = {}
    for k, v in pre["hypotheses"].items():
        verdict = ("TRUE" if checks[k] else "FALSE") if complete else "INCONCLUSIVE"
        H[k] = {"statement": v["statement"], "verdict": verdict, "prediction": v["prediction"], "p": v["p"],
                "prediction_confirmed": verdict != "INCONCLUSIVE" and (verdict == "TRUE") == v["prediction"]}
    d.update({"preregistration_frozen": pre["frozen_utc"], "complete": complete, "hypotheses": H,
              "control_same_reference": sum(lp1), "solver_failures": len(solver),
              "solver_recovered": sum(r["outcome"] == "recovered" for r in solver), "no_reference_classes": len(noref),
              "no_reference_recovered": sum(r["outcome"] == "recovered" for r in noref)})
    json.dump(d, open(os.path.join(HERE, "lp_score.json"), "w"), indent=1)
    print(json.dumps({k: (v["verdict"], v["prediction_confirmed"]) for k, v in H.items()}))
    return d


if __name__ == "__main__":
    interim() if (len(sys.argv) > 1 and sys.argv[1] == "interim") else score()
