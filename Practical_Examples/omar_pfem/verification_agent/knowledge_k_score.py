"""Scoring of round K (knowledge_k_preregistration.json).

    python -m omar_pfem.verification_agent.knowledge_k_score     (after knowledge build and
                                                                   experiment_m2(first_new=157, last=1156,
                                                                   out_name="knowledge_experiment_k.json"))
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST, LAST = 157, 1156


def score():
    pre = json.load(open(os.path.join(HERE, "knowledge_k_preregistration.json")))["hypotheses_and_predictions"]
    names = [f"X{k:03d}_generated" for k in range(FIRST, LAST + 1)]
    status = {}
    for c in names:
        pf = os.path.join(HERE, "no_runs", c, "pilot.json")
        if not os.path.exists(pf):
            status[c] = "no data"
        elif json.load(open(pf)).get("reference") is None:
            status[c] = "no verified reference"
        elif not os.path.exists(os.path.join(HERE, "no_runs", c, "qoi_fem_coarse.json")):
            status[c] = "unfinished"
        else:
            status[c] = "complete"
    n = {s: sum(v == s for v in status.values()) for s in ("complete", "no verified reference", "unfinished", "no data")}
    out = {"counts": n, "hypotheses": {}}
    decided = n["complete"] + n["no verified reference"]
    out["hypotheses"]["K1_reliability"] = {
        "fraction": n["complete"] / max(decided, 1), "decided": decided,
        "verdict": "INCONCLUSIVE" if decided < len(names) else ("TRUE" if n["complete"] / decided >= 0.75 else "FALSE")}
    ef = os.path.join(HERE, "knowledge_experiment_k.json")
    if os.path.exists(ef) and n["complete"] >= 500:
        E = json.load(open(ef))
        g, f, o = (E[k]["all"]["miss_rate"] for k in ("improved_growing", "improved_frozen", "original_growing"))
        pos = sorted({r["position"] for r in E["rows"]})
        q = max(len(pos) // 4, 1)
        first, last = set(pos[:q]), set(pos[-q:])
        m1 = float(np.mean([r["improved_growing_miss"] for r in E["rows"] if r["position"] in first]))
        m4 = float(np.mean([r["improved_growing_miss"] for r in E["rows"] if r["position"] in last]))
        out["hypotheses"]["K2_misses"] = {"value": g, "verdict": "TRUE" if g <= 0.10 else "FALSE"}
        out["hypotheses"]["K3_learning"] = {"first_quarter": m1, "last_quarter": m4, "verdict": "TRUE" if m4 <= m1 else "FALSE"}
        out["hypotheses"]["K4_growing_vs_frozen"] = {"growing": g, "frozen": f, "verdict": "TRUE" if g <= f else "FALSE"}
        out["hypotheses"]["K5_original"] = {"value": o, "verdict": "TRUE" if o >= 0.5 else "FALSE"}
        out["agents"] = {k: E[k]["all"] for k in ("improved_growing", "original_growing", "improved_frozen", "default") if k in E}
    else:
        for h in ("K2_misses", "K3_learning", "K4_growing_vs_frozen", "K5_original"):
            out["hypotheses"][h] = {"verdict": "INCONCLUSIVE", "reason": "fewer than 500 complete classes or no experiment file"}
    for h, v in out["hypotheses"].items():
        p = pre[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    json.dump(out, open(os.path.join(HERE, "knowledge_k_score.json"), "w"), indent=1)
    for h, v in out["hypotheses"].items():
        print(h, v)
    return out


if __name__ == "__main__":
    score()
