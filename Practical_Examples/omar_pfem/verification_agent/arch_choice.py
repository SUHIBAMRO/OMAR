"""Architecture choice and error prediction for unseen classes from the memory (gap item 6, 21 Dec 2026).

Professor Rabczuk, 30 Nov: neural operators should be "investigated and selected for different problem classes".
Rounds Z/Z2 report the best architecture per hand-made class, but the agent had no rule to CHOOSE an architecture,
and to predict its error, for a class it has not trained on. This module is that rule, tested on the 24 generated
classes of round NG.

EXPLORATORY, NOT PRE-REGISTERED: written after the round-NG results had been seen (on those, Transolver-FiLM had
the lower H1 error on 24 of 24 classes). The choice itself is therefore no test; the error prediction is the part
of interest (deciding between FEM and an operator before training one needs it).

Rule: the k = 3 nearest hand-made classes in the memory's feature space (knowledge.features / fvec: holes, corner
exponents, aspect, symmetry, bending); predicted log error of an architecture = mean of their log errors (l2h1
finals, both seeds); choice = the architecture with the lower predicted H1 error. Baseline: the median over all
eight hand-made classes.

    python -m omar_pfem.verification_agent.arch_choice        # -> arch_choice.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHS = ("deeponet", "transolver_film")
Z_CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
             "G_nh_stepped_plate", "H_nh_beam_hole")
K_NN = 3


def errors(cls):
    out = {}
    for a in ARCHS:
        R = [json.load(open(os.path.join(HERE, "no_zoo_runs", "final", cls, f"{a}_l2h1_seed{s}.json"))) for s in (0, 1)]
        out[a] = {q: float(np.mean([r[f"mean_rel_{q}"] for r in R])) for q in ("L2", "H1")}
    return out


def run():
    from omar_pfem.verification_agent import knowledge as K
    memF = {c: K.fvec(K.features(c)) for c in Z_CLASSES}
    memE = {c: errors(c) for c in Z_CLASSES}
    F = np.array(list(memF.values()))
    sd = F.std(0) + 1e-9
    test = json.load(open(os.path.join(HERE, "ng_preregistration.json")))["classes"]
    rows = []
    for c in test:
        f = K.fvec(K.features(c))
        d = np.linalg.norm((F - f) / sd, axis=1)
        nn = [Z_CLASSES[i] for i in np.argsort(d)[:K_NN]]
        act = errors(c)
        pred = {a: {q: float(np.exp(np.mean([np.log(memE[n][a][q]) for n in nn]))) for q in ("L2", "H1")} for a in ARCHS}
        base = {a: {q: float(np.median([memE[n][a][q] for n in Z_CLASSES])) for q in ("L2", "H1")} for a in ARCHS}
        choice = min(ARCHS, key=lambda a: pred[a]["H1"])
        best = min(ARCHS, key=lambda a: act[a]["H1"])
        rows.append({"class": c, "neighbours": nn, "predicted": pred, "baseline": base, "actual": act,
                     "choice": choice, "best": best})
    out = {"note": "exploratory, written after the round-NG results were seen (see docstring)", "k": K_NN, "rows": rows}
    S = {}
    for a in ARCHS:
        for q in ("L2", "H1"):
            lr = np.array([np.log10(r["predicted"][a][q] / r["actual"][a][q]) for r in rows])
            lb = np.array([np.log10(r["baseline"][a][q] / r["actual"][a][q]) for r in rows])
            S[f"{a}_{q}"] = {"median_log10_pred_over_actual": float(np.median(lr)), "mean_abs_log10": float(np.mean(np.abs(lr))),
                             "within_factor_2": float(np.mean(np.abs(lr) <= np.log10(2))),
                             "baseline_mean_abs_log10": float(np.mean(np.abs(lb))),
                             "baseline_within_factor_2": float(np.mean(np.abs(lb) <= np.log10(2)))}
    S["choice_correct"] = float(np.mean([r["choice"] == r["best"] for r in rows]))
    out["summary"] = S
    json.dump(out, open(os.path.join(HERE, "arch_choice.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    print(json.dumps(run()["summary"], indent=1))
