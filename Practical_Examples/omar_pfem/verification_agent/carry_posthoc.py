"""Carry named papers through the autonomous run with the frozen carry rule of round 10 (30 Nov 2026).

POST HOC with respect to the search rounds: the papers were seen in round 11 (a 3D round) as
feasible 2D cases and are run here on request, outside any pre-registered round. The run itself
is unchanged: autonomous.run with the feasible case of the stored assessment as hint, budget
20 minutes, at most 4 experiments; duplicates are detected with problem_key as in round 10.

    python -m omar_pfem.verification_agent.carry_posthoc OA_W7117569490 OA_W2763229881
"""
import datetime
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def stored_assessment(cid):
    for f in sorted(glob.glob(os.path.join(HERE, "benchmark_search_runs", "round*.json")), reverse=True):
        for c in json.load(open(f)).get("candidates", []):
            if c["id"] == cid and c["assessment"].get("feasible_cases"):
                return c, os.path.basename(f)
    raise KeyError(f"{cid}: no stored feasible assessment")


def carry(ids, backend_name="claude-cli", log=print):
    from omar_pfem.verification_agent import autonomous, llm_roles
    from omar_pfem.verification_agent.benchmark_search import existing_problem_keys, problem_key
    made, orig = [], llm_roles.make_backend

    def capture(*a, **k):
        b = orig(*a, **k)
        made.append(b)
        return b
    llm_roles.make_backend = capture
    cost = lambda: sum(getattr(b, "cost_usd", 0.0) for b in made)
    stamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    rec = {"kind": "post hoc carry (on request; outside the pre-registered rounds)",
           "rule": "frozen carry rule of round 10", "started": stamp, "carried": []}
    try:
        for cid in ids:
            c, src = stored_assessment(cid)
            pdf = os.path.join(HERE, "literature_search_runs", "papers", f"{cid}.pdf")
            case = c["assessment"]["feasible_cases"][0]
            before = existing_problem_keys()
            c0 = cost()
            res = autonomous.run(pdf=pdf, hint=case, backend_name=backend_name, budget_minutes=20.0,
                                 max_experiments=4,
                                 chosen_by=f"post hoc carry on request (seen in {src})")
            rf = os.path.join(HERE, "autonomous_runs", cid, "run.json")
            run = json.load(open(rf)) if os.path.exists(rf) else {}
            refused = next((s["detail"] for s in run.get("steps", []) if s["status"] == "unsupported"),
                           None)
            key = problem_key(run.get("description"))
            dup = before.get(key) if key else None
            final = res.get("final") or run.get("final") or {}
            ent = {"id": cid, "title": c["title"], "doi": c.get("doi"), "seen_in": src, "case": case,
                   "final": final, "refused": refused, "duplicate_of": dup,
                   "new_problem": bool(key and not dup), "verified": bool(final.get("certified")),
                   "human_interventions": len(run.get("human_points", [])),
                   "llm_cost_usd": cost() - c0}
            rec["carried"].append(ent)
            log(f"[carry] {cid}: final {final} refused {refused} duplicate_of {dup} "
                f"cost USD {ent['llm_cost_usd']:.2f}")
    finally:
        llm_roles.make_backend = orig
        rec["llm_cost_usd"] = cost()
        out = os.path.join(HERE, "benchmark_search_runs", f"posthoc_carry_{stamp}.json")
        json.dump(rec, open(out, "w"), indent=1, default=str)
        log(f"[carry] wrote {out}; LLM cost USD {cost():.2f}")
    return rec


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    carry(sys.argv[1:])
