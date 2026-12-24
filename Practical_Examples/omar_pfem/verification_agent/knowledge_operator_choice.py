"""Exploratory, post hoc (written after the round-NG results were seen; reconstructed 24 Dec 2026 for the number
audit because the first computation was not stored): choose the architecture and predict Transolver-FiLM's error
(H1 loss, seed-averaged) for the 24 round-NG classes from the three nearest hand-made classes in the memory's
feature space, and compare with a prediction by the median over all hand-made classes.

    python -m omar_pfem.verification_agent.knowledge_operator_choice
"""
import json
import math
import os
import warnings

import numpy as np

from omar_pfem.verification_agent import knowledge as K

HERE = os.path.dirname(os.path.abspath(__file__))


def run():
    warnings.filterwarnings("ignore")
    recs = K.load()
    hand = list(K.CLASSES)
    ng = json.load(open(os.path.join(HERE, "ng_score.json")))
    ops = [r for r in recs if r["kind"] == "operator" and r["class"] in hand and r["arch"] == "transolver_film"
           and r["loss"] == "l2h1"]
    fv = {c: K._fv(c, recs) for c in hand}
    sd = np.std(np.array(list(fv.values())), 0) + 1e-9
    err = lambda c, q: float(np.mean([r["errors_mean"][q] for r in ops if r["class"] == c]))
    out = {"note": __doc__.split("\n\n")[0], "classes": len(ng["usable"])}
    for q in ("rel_H1", "rel_L2"):
        med = float(np.median([err(c, q) for c in hand]))
        rows = []
        for c in ng["usable"]:
            x = K.fvec(K.features(c))
            near = sorted(hand, key=lambda h: np.linalg.norm((fv[h] - x) / sd))[:3]
            pred = math.exp(np.mean([math.log(err(h, q)) for h in near]))
            act = ng["per_class"][c]["operators"]["transolver_film"]["qoi"][q]["op_error"]
            rows.append({"class": c, "near": near, "pred": pred, "median_pred": med, "actual": act})
        w2 = lambda p, a: p / a <= 2 and a / p <= 2
        rat = [r["pred"] / r["actual"] for r in rows]
        out[q] = {"within_2x_nearest": sum(w2(r["pred"], r["actual"]) for r in rows),
                  "within_2x_median": sum(w2(r["median_pred"], r["actual"]) for r in rows),
                  "gmean_pred_over_actual": math.exp(float(np.mean(np.log(rat)))),
                  "median_pred_over_actual": float(np.median(rat)), "rows": rows}
    json.dump(out, open(os.path.join(HERE, "knowledge_operator_choice.json"), "w"), indent=1)
    for q in ("rel_H1", "rel_L2"):
        o = out[q]
        print(q, f"nearest within 2x {o['within_2x_nearest']}/24, median within 2x {o['within_2x_median']}/24, "
                 f"gmean pred/actual {o['gmean_pred_over_actual']:.2f}")
    return out


if __name__ == "__main__":
    run()
