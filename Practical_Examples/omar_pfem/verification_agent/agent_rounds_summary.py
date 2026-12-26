"""The numbers of the agent-improvement rounds of 26 Dec 2026 (CB, CF, CE, ST, ST post hoc, QA, LP), read from their
score files, so that every number quoted in a report, an email or a chat message comes from the data and not from
memory. Missing files are reported as pending.

    python -m omar_pfem.verification_agent.agent_rounds_summary            -> prints, and writes agent_rounds_summary.json
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _j(name):
    f = os.path.join(HERE, name)
    return json.load(open(f)) if os.path.exists(f) else None


def _verdicts(d):
    H = d["hypotheses"]
    conf = sum(bool(v.get("prediction_confirmed")) for v in H.values())
    return {"verdicts": {k: v["verdict"] for k, v in H.items()}, "confirmed": f"{conf} of {len(H)}"}


def collect():
    out = {}
    d = _j("cb_score.json")
    if d:
        s = d["scores"]
        out["CB"] = {**_verdicts(d), "n_scored": d["n_scored"],
                     "brier": {k: round(v["brier"], 4) for k, v in s.items()},
                     "log_loss": {k: round(v["log_loss"], 4) for k, v in s.items()}}
    d = _j("cf_score.json")
    if d:
        S = d["summary"]
        out["CF"] = {**_verdicts(d),
                     "acc_miss_all": {k: round(v["all"]["acc_miss"], 4) for k, v in S.items()},
                     "over_conservative_of_feasible": {k: round(v["all"]["over_conservative_of_feasible"], 4) for k, v in S.items()},
                     "n_decisions": S["improved"]["all"]["n"]}
        r = _j("cf_result.json")
        if r:
            R = r["rows"]
            out["CF"]["miss_all_nb_definition"] = {   # accuracy miss + '>8' although feasible, over all decisions
                k: round(sum(x[k + "_acc_miss"] or x[k + "_over"] for x in R) / len(R), 4) for k in S}
    d = _j("ce_score.json")
    if d:
        s = d["summary"]
        out["CE"] = {**_verdicts(d), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}}
    for tag, name in (("ST", "st_score.json"), ("ST_exact_post_hoc", "st_score_exact.json")):
        d = _j(name)
        if d:
            s = d["summary"]
            out[tag] = {**_verdicts(d), "n_classes": s["n_classes"], "n_scorable": s["n_scorable"],
                        "stress1_pick_meets": s["stress1_pick_meets"], "n_stress1": s["n_stress1"],
                        "acc_miss_all": round(s["acc_miss_all"], 4), "time_within_2": round(s["time_within_2"], 4),
                        "stress1_oracle_le48": s["stress1_oracle_le48"]}
    d = _j("qa_score.json")
    if d:
        out["QA"] = {**_verdicts(d), "complete": d.get("complete")}
    d = _j("qa_consequences.json")
    if d:
        ml = d["matched_levels_transolver_film_l2h1_seed0"]
        out["QA_consequences"] = {
            "stress_level_changes": {c: (v["stress_L2"]["level_old"], v["stress_L2"]["level_exact"])
                                     for c, v in ml.items() if v["stress_L2"]["level_old"] != v["stress_L2"]["level_exact"]},
            "breakeven_rows_changed": f"{len(d['breakeven_changes'])} of {d['breakeven_rows_checked']}",
            "level2_claim_all_models_worse": d["level2_claim"]["worse_all"], "level2_models": d["level2_claim"]["models"]}
    d = _j("lp_score.json") or _j("lp_interim.json")
    out["LP"] = d if d else "pending: cluster bundle transfer/round_LP.tar.gz awaits Omar's OK"
    for k in ("CB", "CF", "CE", "ST", "ST_exact_post_hoc", "QA"):
        out.setdefault(k, "pending")
    return out


if __name__ == "__main__":
    o = collect()
    json.dump(o, open(os.path.join(HERE, "agent_rounds_summary.json"), "w"), indent=1)
    for k, v in o.items():
        print(f"== {k}")
        print(json.dumps(v, indent=1) if not isinstance(v, str) else v)
