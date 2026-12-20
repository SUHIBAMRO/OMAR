"""Scoring of round MA (knowledge_ma_preregistration.json).

    python -m omar_pfem.verification_agent.knowledge_ma_score          (after knowledge build and
                                                                         experiment_m2(first_new=117, last=156,
                                                                         out_name="knowledge_experiment_ma.json"))
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST, LAST = 117, 156


def score():
    specs = {s["name"]: s for s in json.load(open(os.path.join(HERE, "generated_classes.json")))}
    names = [f"X{k:03d}_generated" for k in range(FIRST, LAST + 1)]
    pre = json.load(open(os.path.join(HERE, "knowledge_ma_preregistration.json")))["hypotheses_and_predictions"]
    out = {"classes": len(names), "hypotheses": {}}
    status = {}
    for c in names:
        pf = os.path.join(HERE, "no_runs", c, "pilot.json")
        if not os.path.exists(pf):
            status[c] = "no data"
            continue
        pil = json.load(open(pf))
        if pil.get("reference") is None:
            status[c] = pil.get("error", "refinement criterion not met")
        elif not os.path.exists(os.path.join(HERE, "no_runs", c, "qoi_fem_coarse.json")):
            status[c] = "unfinished"
        else:
            status[c] = "complete"
    out["status"] = status
    decided = [c for c in names if status[c] not in ("no data", "unfinished")]
    verified = [c for c in decided if status[c] == "complete"]
    frac = len(verified) / max(len(decided), 1)
    out["hypotheses"]["MA1_reliability"] = {
        "verified": len(verified), "decided": len(decided), "fraction": frac,
        "verdict": "INCONCLUSIVE" if len(decided) < len(names) else ("TRUE" if frac >= 0.75 else "FALSE")}
    ef = os.path.join(HERE, "knowledge_experiment_ma.json")
    if os.path.exists(ef) and len(verified) >= 20:
        E = json.load(open(ef))
        g, o = E["improved_growing"]["all"], E["original_growing"]["all"]
        out["hypotheses"]["MA2_transfer"] = {"value": g["miss_rate"], "verdict": "TRUE" if g["miss_rate"] <= 0.25 else "FALSE"}
        out["hypotheses"]["MA3_transfer_close"] = {"value": g["miss_rate"], "verdict": "TRUE" if g["miss_rate"] <= 0.175 else "FALSE"}
        out["hypotheses"]["MA4_original"] = {"value": o["miss_rate"], "verdict": "TRUE" if o["miss_rate"] >= 0.5 else "FALSE"}
        out["agents"] = {k: E[k]["all"] for k in ("improved_growing", "original_growing", "improved_frozen", "default") if k in E}
    else:
        for h in ("MA2_transfer", "MA3_transfer_close", "MA4_original"):
            out["hypotheses"][h] = {"verdict": "INCONCLUSIVE", "reason": "fewer than 20 complete classes or no experiment file"}
    eff = {}
    for c in verified:
        f = os.path.join(HERE, "no_runs", c, "material_effect.json")
        if os.path.exists(f):
            v = [r["rel_l2_displacement_difference"] for r in json.load(open(f))["rows"]
                 if r["rel_l2_displacement_difference"] is not None]
            if v:
                eff[c] = {"mean": float(np.mean(v)), "load": specs[c]["load"], "material": specs[c]["material"]}
    ten = [e["mean"] for e in eff.values() if e["load"] == "tension"]
    out["material_effect"] = eff
    out["hypotheses"]["MA5_material_matters"] = {
        "tension_classes": len(ten), "median": float(np.median(ten)) if ten else None,
        "verdict": "INCONCLUSIVE" if len(ten) < 10 else ("TRUE" if np.median(ten) >= 0.01 else "FALSE")}
    out["exploratory"] = {
        "shear_median": float(np.median([e["mean"] for e in eff.values() if e["load"] == "shear"]))
        if any(e["load"] == "shear" for e in eff.values()) else None,
        "by_material_tension_median": {m: float(np.median([e["mean"] for e in eff.values()
                                                           if e["load"] == "tension" and e["material"] == m]))
                                       for m in ("mooney_rivlin", "arruda_boyce")
                                       if any(e["load"] == "tension" and e["material"] == m for e in eff.values())}}
    for h, v in out["hypotheses"].items():
        p = pre[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] == "INCONCLUSIVE" else (v["verdict"] == ("TRUE" if p else "FALSE"))
    json.dump(out, open(os.path.join(HERE, "knowledge_ma_score.json"), "w"), indent=1)
    for h, v in out["hypotheses"].items():
        print(h, v["verdict"], {k: v[k] for k in v if k not in ("verdict",)})
    return out


if __name__ == "__main__":
    score()
