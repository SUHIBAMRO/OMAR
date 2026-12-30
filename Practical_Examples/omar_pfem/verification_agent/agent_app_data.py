"""Data of the interactive agent app (30 Dec 2026): the agent's memory of round NB, exported for the browser, and the
reference decisions that prove the browser code (agent_app/agent_core.js) decides exactly as knowledge.py does.

  memory.json      every class held in round NB's memory (5,000): its feature vector (knowledge.fvec), its mean errors
                   at levels 2, 3, 4, 6, 8 for the four QoIs and its mean number of unknowns; the calibration (bias,
                   spread) of knowledge.calibration over all held classes per QoI; round NB's stored decisions
                   (knowledge_experiment_nb.json: the improved growing agent's pick and the oracle) per new class
  reference.json   decisions of knowledge.py for (a) every held class predicted from the others (its own record
                   excluded from the neighbours, calibration over all held classes) and (b) random new problems
                   (knowledge.choose_level_v2 with nothing excluded), used by agent_app/test_core.js
  corner_table.json  smallest singular exponent of a corner by interior angle, edge conditions and Poisson's ratio
                   (corners_ext, plane strain, the rule of geometry2d.corners), looked up by the app's chat mode

    python -m omar_pfem.verification_agent.agent_app_data build  KB.jsonl   (KB from round_cf build, rebuilt locally)
    python -m omar_pfem.verification_agent.agent_app_data corners
"""
import json
import math
import os
import random
import sys

import numpy as np

from omar_pfem.verification_agent import knowledge as K

HERE = K.HERE
OUT = os.path.join(HERE, "agent_app")
QOIS = ("rel_L2", "rel_H1", "energy", "stress_L2")
TARGETS = (1e-2, 3e-3, 1e-3)
LEVELS = (2, 3, 4, 6, 8)
CODE = {2: "2", 3: "3", 4: "4", 6: "6", 8: "8", ">8": "x", None: "-"}


def _pick(p, bias, spread, target):
    """knowledge.choose_level_v2 after the calibration, line for line."""
    safety = math.exp(min(max(spread, 0.0), math.log(3.0)))
    for n in sorted(p):
        if p[n] * math.exp(bias) * safety <= target:
            return n
    return ">8"


def _pred(fem_by_class, near, qoi):
    """knowledge._predict after the neighbour search, line for line (values in record order)."""
    out = {}
    for n in LEVELS:
        v = [fem_by_class[c][n]["errors_mean"][qoi] for c in near if n in fem_by_class[c]]
        if v:
            out[n] = math.exp(np.mean(np.log(np.maximum(v, 1e-30))))
    return out


def build(kb):
    fem = [r for r in (json.loads(l) for l in open(kb)) if r["kind"] == "fem"]
    order = []                                                   # classes in record order
    by = {}
    for r in fem:
        if r["class"] not in by:
            order.append(r["class"]); by[r["class"]] = {}
        by[r["class"]][r["level"]] = r
    assert len(order) == 5000, len(order)
    allc = sorted(order)
    cal = {q: K.calibration(fem, q, allc, set()) for q in QOIS}
    E = json.load(open(os.path.join(HERE, "knowledge_experiment_nb.json")))
    dec = {}
    for r in E["rows"]:
        d = dec.setdefault(r["class"], {})
        d[(r["qoi"], r["target"])] = (CODE[r["improved_growing"]], CODE[r["oracle"]])
    nbdec = {c: "".join(d[(q, t)][0] for q in QOIS for t in TARGETS) + "|" + "".join(d[(q, t)][1] for q in QOIS for t in TARGETS)
             for c, d in dec.items()}
    classes = []
    for c in order:
        f = by[c][min(by[c])]["features"]
        classes.append({"name": c, "fv": [float(x) for x in K.fvec(f)], "n_params": f["n_params"],
                        "lev": {str(n): [by[c][n]["errors_mean"][q] for q in QOIS] + [round(by[c][n]["n_dof"])]
                                for n in LEVELS if n in by[c]}})
    mem = {"made": "agent_app_data.py from the round NB memory (rebuilt with round_cf build; it reproduces the stored "
                   "round NB decisions)", "qois": list(QOIS), "targets": list(TARGETS), "levels": list(LEVELS),
           "calibration": {q: {"bias": cal[q][0], "spread": cal[q][1]} for q in QOIS},
           "classes": classes, "nb_decisions": nbdec,
           "nb_decision_order": [f"{q}@{t}" for q in QOIS for t in TARGETS]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(mem, open(os.path.join(OUT, "memory.json"), "w"), separators=(",", ":"))
    print("memory.json", os.path.getsize(os.path.join(OUT, "memory.json")), "bytes;", len(classes), "classes;",
          len(nbdec), "classes with round NB decisions")

    # (a) every held class from the others; _nearest over 5,000 classes per call is slow, so the same search is
    # done here with the agent's formula and spot-checked against knowledge._nearest and knowledge._predict below
    F = np.array([K.fvec(by[c][min(by[c])]["features"]) for c in allc])
    for i, c in enumerate(allc):
        m = np.ones(len(allc), bool); m[i] = False
        idx = np.nonzero(m)[0]
        sd = np.std(F[idx], 0) + 1e-9
        d = np.array([float(np.linalg.norm((F[j] - F[i]) / sd)) for j in idx])
        near = [allc[j] for j in idx[np.argsort(d, kind="stable")[:3]]]
        near_rec = [x for x in order if x in near]                       # record order, as in _predict
        ref_a[c] = {"near": near, "pick": {f"{q}@{t}": _pick(_pred(by, near_rec, q), *cal[q], t) for q in QOIS for t in TARGETS}}
    # spot check against the agent's own functions (slow path) on 25 classes
    random.seed(7)
    for c in random.sample(allc, 25):
        f = by[c][min(by[c])]["features"]
        assert K._nearest([r for r in fem if r["class"] != c], f, None) == ref_a[c]["near"], c
        for q in QOIS:
            assert K._predict(fem, f, q, {c}) == _pred(by, [x for x in order if x in ref_a[c]["near"]], q), (c, q)
    # (b) random new problems, through knowledge.choose_level_v2 itself
    rng = random.Random(11)
    ref_b, cache = [], {}
    for k in range(60):
        f = {"circle_holes": rng.randint(0, 2), "polygon_holes": rng.randint(0, 2), "outer_vertices": rng.choice([4, 5, 6, 8]),
             "lambda_min": rng.choice([2.0, round(rng.uniform(0.5, 1.99), 3)]), "n_stress_singular": rng.randint(0, 3),
             "aspect": round(rng.uniform(1, 6), 3), "symmetry_bc": rng.randint(0, 1), "bending": rng.randint(0, 1)}
        near = K._nearest(fem, f, None)
        ref_b.append({"features": f, "near": near,
                      "pick": {f"{q}@{t}": K.choose_level_v2(fem, f, q, t, set(), allc, cache) for q in QOIS for t in TARGETS}})
    json.dump({"a": ref_a, "b": ref_b}, open(os.path.join(OUT, "reference.json"), "w"), default=str)
    print("reference.json:", len(ref_a), "held classes,", len(ref_b), "new problems")


CORNER_PAIRS = (("free", "free"), ("free", "clamped"), ("clamped", "clamped"), ("free", "symmetry"),
                ("clamped", "symmetry"), ("symmetry", "symmetry"))
CORNER_ANGLES = (60, 90, 120, 135, 150, 180, 210, 225, 240, 270, 300, 315, 330, 360)


def corner_table():
    """The chat mode's table: for each Poisson's ratio, pair of edge conditions and interior angle, the smallest exponent
    below 2 that is not an integer, real parts of complex pairs included (null when there is none), as geometry2d.corners
    computes lambda_min for the memory's classes."""
    from omar_pfem.verification_agent.corners_ext import complex_exponents, exponents
    rows = []
    for nu in (0.3, 0.45):
        for a, b in CORNER_PAIRS:
            for deg in CORNER_ANGLES:
                if deg == 180 and a == b:
                    continue                                   # a straight edge with one condition is no corner
                ang = math.radians(deg)
                lim = [l for l in exponents(ang, a, b, nu, plane="strain") if l < 2 - 1e-9 and abs(l - round(l)) > 1e-6]
                cpx = complex_exponents(ang, a, b, nu, "strain") if abs(ang - math.pi) > 1e-9 or a != b else []
                lim += [r for r, _ in cpx if r < 2 - 1e-9]
                rows.append({"nu": nu, "edges": [a, b], "angle_deg": deg, "lambda": round(min(lim), 4) if lim else None})
    known = {(0.3, ("free", "free"), 270): 0.5445, (0.3, ("free", "free"), 360): 0.5, (0.3, ("free", "clamped"), 90): 0.7112,
             (0.3, ("clamped", "clamped"), 270): 0.5952, (0.3, ("free", "symmetry"), 90): None}
    for (nu, e, deg), lam in known.items():                    # the values quoted on the page and in the report
        assert [r["lambda"] for r in rows if r["nu"] == nu and tuple(r["edges"]) == e and r["angle_deg"] == deg] == [lam], (e, deg)
    json.dump({"made": "corner_table in agent_app (corners_ext.exponents / complex_exponents, plane strain; the rule of "
                       "geometry2d.corners: the smallest exponent below 2 that is not an integer, real parts of complex pairs "
                       "included; null = no limiting exponent)", "rows": rows},
              open(os.path.join(OUT, "corner_table.json"), "w"))
    print("corner_table.json:", len(rows), "corners")


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(sys.argv[2])
    elif sys.argv[1:2] == ["corners"]:
        corner_table()
    else:
        sys.exit(__doc__)
