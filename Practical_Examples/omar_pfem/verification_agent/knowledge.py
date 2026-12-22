"""The agent's memory of methods (16 Dec 2026; reply of 5 Dec, point 4: "the agent should systematically
learn from these investigations. It should retain the mathematical and numerical evidence, performance
measurements, unsuccessful predictions and implementation experience, and use this knowledge to make
better decisions on previously unseen problems ... demonstrate and quantify the improvement").

knowledge_base.jsonl holds one record per piece of evidence, each with the problem features it applies to:
  fem        a discretisation level of a class: unknowns, errors of every QoI (no_qoi), seconds per
             implementation
  operator   a trained neural operator on a class: architecture, training set, every QoI error, costs
  kinn       a KINN run: setting, time to accuracy
  prediction a pre-registered hypothesis and its outcome (TRUE / FALSE), so that refuted expectations
             are kept, not only successes
  lesson     implementation experience with the evidence it rests on

Decisions on an unseen class use only records of OTHER classes (features -> nearest classes):
  choose_level(features, qoi, target)   coarsest FEM level predicted to meet a target error
  choose_operator(features, qoi)        architecture with the best record on the nearest classes

    python -m omar_pfem.verification_agent.knowledge build
    python -m omar_pfem.verification_agent.knowledge experiment
"""
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KB = os.path.join(HERE, "knowledge_base.jsonl")
CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole",
           "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
KEY = {"class_A": "A_nh_plate_hole"}

LESSONS = [   # implementation experience, each with its evidence (file or date in PROJECT_STATUS.md)
    ("torch-fem fails on P2 triangles oriented clockwise; orient counter-clockwise before the call",
     "update of 30 Nov - 5 Dec, Section 6 (classes B, C, D); gpu_fem_assessment._ccw_tria2"),
    ("TensorMesh's own nonlinear driver forms a dense autograd Jacobian; a sparse consistent tangent is needed "
     "beyond a few thousand unknowns", "gpu_fem_assessment.solve_tensormesh docstring; 1 Dec"),
    ("cuDSS analysis (ordering) is most of one solve at these sizes; reuse it across Newton iterations",
     "omar_pfem/assembled_direct_solver.py, 11 Sep; fem_fast.py"),
    ("below about 5,000 unknowns GPU assembly with a direct CPU solve beats every all-GPU option",
     "kinn_fem_result.json, 1 Dec"),
    ("torch-fem has a fixed cost of about 0.3 s per nonlinear solve, so the CPU wins on small meshes",
     "element_study_gpu_score.json, 5 Dec"),
    ("graded reference meshes are needed at rate-limiting corners (lambda < p); uniform meshes miss the "
     "1e-4 reference criterion", "dataset_platform pilots, 3-5 Dec"),
    ("peak stress at a stress-singular corner is a property of the mesh, not a quantity of interest; "
     "report it outside an exclusion disk", "no_qoi.py; verification gates of 16-17 Nov (peak FAILs)"),
    ("the relative error of a near-zero QoI is ill-conditioned; normalise by a characteristic value",
     "no_qoi.py reaction moment, 16 Dec (classes D, E)"),
    ("a nodal L2 loss over-weights refined corner regions of graded meshes; use the FE-norm loss",
     "no_zoo.py, 16 Dec"),
    # 19 Dec: when to use and when to neglect MMS (reply of 5 Dec: "know when e.g. to neglect MMS")
    ("MMS verifies the code once per formulation (element, material model, mixed or not); it found real bugs "
     "(energy norm, device mismatch, a hard-coded generalisation) and is worth that once",
     "B1 manufactured-solution family for neo-Hookean, Mooney-Rivlin, Arruda-Boyce, 6-9 Sep "
     "(point9_results/mms_richer_*); PROJECT_STATUS 2026-09-07/09"),
    ("MMS does not verify the solution of a new problem class: a smooth manufactured solution with its body force "
     "does not exercise the corner singularities that limit the accuracy; verify each class by mesh refinement "
     "against the reference criterion instead", "dataset_platform pilots, 3-5 Dec (graded meshes needed at "
     "corners with lambda < p); all 20 platform classes verified this way"),
    # 21 Dec: the minimum NO requirements (reconstruction until the group's document arrives), checked per class
    ("before an operator comparison is reported, go through the minimum NO requirements (no_requirements.py, "
     "NR1-NR14: verified reference, MMS once per formulation, coarsest adequate resolution, full and local QoIs, "
     "admissibility, matched accuracy, optimised GPU FEM, complete costs, zero-shot transfer, fairness, "
     "uncertainty, pre-registration, learning curve) and report every MISSING or NOT MET item",
     "no_requirements.md / no_requirements.json, 21 Dec (round Z: NR6 not met on 7/8 classes, inverted elements)"),
    # 21 Dec: p/hp at the re-entrant corner (pq_refine): optimal grading g = p/lam breaks down in floating point
    ("graded h-refinement with g = p/lam reaches the optimal rate N^(-p/2) for p = 1-3, but for p = 4 (g = 7.35) the "
     "smallest corner element falls below about 1e-11 of the domain and the error rises (round-off, conditioning); "
     "cap the grading at h_min >= 1e-9 L or use geometric layers, where hp converges exponentially (corr -0.997 "
     "with N^(1/3)); p on a fixed mesh gives twice the h rate (-0.49 against -0.27)",
     "pq_refine_result.json / pq_refine_score.json, 21 Dec (Q2 refuted)"),
    # 22 Dec: rounds MS/MS3
    ("with a manufactured load applied in steps from the undeformed state, the discrete hyperelastic problem can "
     "end on a different equilibrium (J > 0, error 0.6-200 against the exact field) or fail half way although the "
     "field is mild; start Newton at the full load from the exact interpolant (load path as fallback): identical "
     "results where both converge, every failed or wrong-branch sample tried converged. Without an exact field, "
     "check that the reference is the same equilibrium across refinement levels",
     "transfer/round_MSR.md, 22 Dec (MS3 exclusions up to 31/120, coarse-FEM outliers)"),
    ("skfem's inverse isoparametric mapping uses an absolute step tolerance of 1e-12: on graded P2 meshes with "
     "corner elements ~2e-4 wide at coordinates ~10 it never terminates; fall back to 1e-9 for facet quadrature",
     "round_ms._facet_basis, 22 Dec (MS_X077/X105 all samples, D/H/X085 part of the samples)"),
    ("for near-incompressible mixed formulations a manufactured displacement whose pressure is lam ln J is "
     "unbounded (Newton fails at 64 load steps); build the MMS with an independent bounded pressure, or skip it",
     "G6b of 3 Dec (refuted) and its post hoc MixedMMSBody"),
]

# formulations whose implementation was verified by a manufactured solution, with the evidence
CODE_VERIFIED = {
    ("2d", "displacement", "neo_hookean"): "B1 MMS family, 6-9 Sep 2026",
    ("2d", "displacement", "mooney_rivlin"): "B1 MMS family, 7 Sep 2026",
    ("2d", "displacement", "arruda_boyce"): "B1 MMS family, 7 Sep 2026",
    ("2d", "mixed", "neo_hookean"): "mixed2d MMS with an independent bounded pressure (mixed2d_mms.json), 3 Dec 2026",
    ("3d", "displacement", "neo_hookean"): "general3d.verify, MMS on the reference body, 3 Dec 2026",
    ("3d", "mixed", "neo_hookean"): "MixedMMSBody (bounded pressure), 3 Dec 2026",
}


def verification_plan(cls=None, dim="2d", formulation="displacement", material="neo_hookean", nu=0.3):
    """The agent's rule for when to use and when to neglect MMS (19 Dec 2026, from the evidence in LESSONS).
    Code verification by MMS once per formulation; solution verification of every class by refinement."""
    key = (dim, formulation, material)
    plan = {"class": cls, "formulation": list(key), "mms_per_class": False, "reasons": []}
    if key in CODE_VERIFIED:
        plan["code_verification"] = f"done: {CODE_VERIFIED[key]}"
        plan["reasons"].append("the formulation is already code-verified by MMS; repeating it per class adds nothing")
    else:
        plan["code_verification"] = "MMS required once for this new formulation"
        if formulation == "mixed" or nu > 0.49:
            plan["code_verification"] += ", with an independent bounded manufactured pressure"
            plan["reasons"].append("a manufactured pressure lam ln J is unbounded near incompressibility")
    if cls is not None:
        f = features(cls)
        if f["n_stress_singular"] > 0 or f["lambda_min"] < 2:
            plan["solution_verification"] = "mesh refinement with grading at the rate-limiting corners"
            plan["reasons"].append(f"{f['n_stress_singular']} stress-singular corner(s) (lambda_min "
                                   f"{f['lambda_min']:.2f}): a smooth manufactured solution would not test them")
        else:
            plan["solution_verification"] = "mesh refinement (uniform)"
            plan["reasons"].append("smooth problem: refinement against the reference criterion is sufficient")
    return plan


# ------------------------------------------------------------------ features ----------------------
def features(cls, p=None):
    """Problem features of a class (at the centre of its parameter box unless p is given)."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    C = P.CLASSES[KEY.get(cls, cls)]
    if p is None:
        p = [np.mean(C["box"][k]) for k in C["names"]]
    d = C["description"](p)
    prob = G2.make(d)
    holes = d["domain"].get("holes", [])
    lam = [min(c["rate_limiting"]) for c in prob.corners] or [2.0]
    outer = np.array(d["domain"]["outer"], float)
    ext = outer.max(0) - outer.min(0)
    t = next(bc["t"] for bc in d["bcs"] if bc["type"] == "traction")
    return {"n_params": len(C["names"]), "circle_holes": sum("circle" in h for h in holes),
            "polygon_holes": sum("circle" not in h for h in holes), "outer_vertices": len(outer),
            "lambda_min": float(min(lam)), "n_stress_singular": int(sum(l < 1 for l in lam)),
            "aspect": float(ext.max() / ext.min()), "symmetry_bc": int(any(b["type"] == "symmetry" for b in d["bcs"])),
            "bending": int(abs(t[1]) > abs(t[0]))}


def fvec(f):
    return np.array([f["circle_holes"], f["polygon_holes"], f["outer_vertices"] / 4, f["lambda_min"],
                     f["n_stress_singular"], math.log(f["aspect"]), f["symmetry_bc"], f["bending"]], float)


# ------------------------------------------------------------------ build -------------------------
def _predictions():
    """Pre-registered hypotheses and outcomes from every *_score.json (keys holding TRUE/FALSE)."""
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "*_score.json"))):
        try:
            d = json.load(open(f))
        except Exception:                                      # noqa: BLE001
            continue

        def walk(x, path):
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(v, bool) and k.lower() in ("confirmed", "verdict", "outcome", "true", "result", "pass"):
                        out.append({"kind": "prediction", "file": os.path.basename(f), "id": "/".join(path),
                                    "outcome": "TRUE" if v else "FALSE"})
                    elif isinstance(v, str) and v in ("TRUE", "FALSE"):
                        out.append({"kind": "prediction", "file": os.path.basename(f), "id": "/".join(path + [k]),
                                    "outcome": v})
                    else:
                        walk(v, path + [k])
            elif isinstance(x, list):
                for i, v in enumerate(x):
                    walk(v, path + [str(i)])
        walk(d, [])
    return out


def all_classes():
    """The eight hand-written classes, then the generated ones in the order they were drawn."""
    gen = [c["name"] for c in json.load(open(os.path.join(HERE, "generated_classes.json")))] \
        if os.path.exists(os.path.join(HERE, "generated_classes.json")) else []
    return list(CLASSES) + [c for c in gen if os.path.exists(os.path.join(HERE, "no_runs", c, "qoi_fem_coarse.json"))]


def build():
    recs = []
    for cls in all_classes():
        f = features(cls)
        q = os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")
        if os.path.exists(q):
            rows = json.load(open(q))["rows"]
            cpu = {}
            fc = os.path.join(HERE, "no_runs", cls, "fem_coarse_cpu.json")
            if os.path.exists(fc):
                for r in json.load(open(fc))["rows"]:
                    if "seconds" in r:
                        cpu.setdefault(r["n"], []).append(r["seconds"])
            for n in sorted({r["n"] for r in rows}):
                rr = [r for r in rows if r["n"] == n and not r.get("failed")]
                keys = [k for k in rr[0] if k not in ("i", "n", "n_dof", "failed")]
                recs.append({"kind": "fem", "class": cls, "features": f, "level": n,
                             "n_dof": float(np.mean([r["n_dof"] for r in rr])),
                             "errors_mean": {k: float(np.mean([r[k] for r in rr])) for k in keys},
                             "errors_max": {k: float(np.max([r[k] for r in rr])) for k in keys},
                             "seconds_cpu": float(np.mean(cpu[n])) if n in cpu else None})
        for fz in sorted(glob.glob(os.path.join(HERE, "no_zoo_runs", "final", cls, "*.json"))):
            r = json.load(open(fz))
            if r.get("diverged"):
                continue
            recs.append({"kind": "operator", "class": cls, "features": f, "arch": r["arch"], "loss": r["loss"],
                         "seed": r["seed"], "train_split": r.get("train_split", "train"),
                         "errors_mean": {k: v["mean"] for k, v in r["qoi_summary"].items()},
                         "errors_max": {k: v["max"] for k, v in r["qoi_summary"].items()},
                         "train_seconds": r["train_seconds"], "inference_seconds": r["inference_seconds_mean"]})
    recs += _predictions()
    recs += [{"kind": "lesson", "text": t, "evidence": e} for t, e in LESSONS]
    with open(KB, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(recs)} records: " + ", ".join(f"{k} {sum(r['kind'] == k for r in recs)}"
                                                    for k in ("fem", "operator", "prediction", "lesson")))
    return recs


def load():
    return [json.loads(l) for l in open(KB)]


# ------------------------------------------------------------------ decisions ---------------------
_FV = {}          # 20 Dec: feature vector per class (the features of every record of a class are identical)


def _fv(c, recs):
    if c not in _FV:
        _FV[c] = fvec(next(r["features"] for r in recs if r.get("class") == c))
    return _FV[c]


def _nearest(recs, f, exclude, k=3):
    cls = sorted({r["class"] for r in recs if r.get("class") and r["class"] != exclude})
    if not cls:
        return []
    fv = {c: _fv(c, recs) for c in cls}
    sd = np.std(np.array(list(fv.values())), 0) + 1e-9
    d = {c: float(np.linalg.norm((fv[c] - fvec(f)) / sd)) for c in cls}
    return sorted(cls, key=d.get)[:k]


def choose_level(recs, f, qoi, target, exclude, levels=(2, 3, 4, 6, 8), safety=1.0):
    """Coarsest level whose error, predicted as the geometric mean over the nearest classes of the
    error at that level, is at or below target / safety; None if no level qualifies."""
    if isinstance(exclude, str):
        exclude = {exclude}
    recs = [r for r in recs if r.get("class") not in exclude]
    near = _nearest([r for r in recs if r["kind"] == "fem"], f, None)
    if not near:
        return None
    for n in levels:
        v = [r["errors_mean"][qoi] for r in recs if r["kind"] == "fem" and r["class"] in near and r["level"] == n]
        if v and math.exp(np.mean(np.log(np.maximum(v, 1e-30)))) * safety <= target:
            return n
    return None


def choose_operator(recs, f, qoi, exclude):
    near = _nearest([r for r in recs if r["kind"] == "operator"], f, exclude)
    score = {}
    for c in near:
        rr = [r for r in recs if r["kind"] == "operator" and r["class"] == c and r["loss"] == "l2"
              and r["train_split"] == "train"]
        if not rr:
            continue
        best = min(r["errors_mean"][qoi] for r in rr)
        for a in {r["arch"] for r in rr}:
            v = np.mean([r["errors_mean"][qoi] for r in rr if r["arch"] == a])
            score.setdefault(a, []).append(v / best)
    return min(score, key=lambda a: np.mean(score[a])) if score else None


# ------------------------------------------------------------------ experiment --------------------
def experiment_sequential(targets=(1e-2, 3e-3, 1e-3), qois=("rel_L2", "rel_H1", "energy", "stress_L2")):
    """Round M (pre-registration knowledge_preregistration.json): the generated classes in the order drawn;
    for each, the FEM level for a prescribed accuracy chosen (a) with the memory of every earlier class
    (growing), (b) with the memory of the eight hand-written classes only (frozen), (c) without memory
    (level 8, the most expensive coarse level). No qualifying level -> level 8 (fallback)."""
    recs = load()
    fem = [r for r in recs if r["kind"] == "fem"]
    order = all_classes()
    gen = [c for c in order if c not in CLASSES]
    drawn = [c["name"] for c in json.load(open(os.path.join(HERE, "generated_classes.json")))]
    excluded = {}                                             # reported and left out, as registered
    for c in drawn:
        if c not in gen:
            pf = os.path.join(HERE, "no_runs", c, "pilot.json")
            excluded[c] = ("no verified reference" if os.path.exists(pf) and json.load(open(pf)).get("reference") is None
                           else "no data")
    rows = []
    for k, cls in enumerate(gen):
        mine = {r["level"]: r for r in fem if r["class"] == cls}
        f = mine[min(mine)]["features"]
        later = set(gen[k:])                                  # this class and the ones after it
        frozen_ex = set(gen)                                  # every generated class
        sec = lambda n: mine[n]["seconds_cpu"] or mine[n]["n_dof"]
        if any(mine[n]["seconds_cpu"] is None for n in mine):
            print(f"WARNING {cls}: no CPU seconds (fem_coarse_cpu.json), regret falls back to the DOF ratio")
        pos = drawn.index(cls) + 1                            # position in the order drawn (halves: 1-8, 9-16)
        for q in qois:
            for t in targets:
                ok = [n for n in sorted(mine) if mine[n]["errors_mean"][q] <= t]
                oracle = ok[0] if ok else None
                row = {"class": cls, "position": pos, "qoi": q, "target": t, "oracle": oracle}
                for name, ex in (("growing", later), ("frozen", frozen_ex), ("default", None)):
                    pick = 8 if ex is None else (choose_level(recs, f, q, t, exclude=ex) or 8)
                    row[name] = pick
                    row[name + "_miss"] = bool(mine[pick]["errors_mean"][q] > t)
                    row[name + "_regret"] = (sec(pick) / sec(oracle)) if (oracle and not row[name + "_miss"]) else None
                rows.append(row)

    def agg(sel, name):
        rr = [r for r in rows if sel(r)]
        reg = [r[name + "_regret"] for r in rr if r[name + "_regret"] is not None]
        return {"miss_rate": float(np.mean([r[name + "_miss"] for r in rr])) if rr else None,
                "mean_regret": float(np.mean(reg)) if reg else None, "n": len(rr)}
    half = len(drawn) // 2
    out = {"n_classes": len(gen), "n_decisions": len(rows), "excluded": excluded}
    for name in ("growing", "frozen", "default"):
        out[name] = {"all": agg(lambda r: True, name), "first_half": agg(lambda r: r["position"] <= half, name),
                     "second_half": agg(lambda r: r["position"] > half, name)}
    out["rows"] = rows
    json.dump(out, open(os.path.join(HERE, "knowledge_experiment_sequential.json"), "w"), indent=0)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    return out


def experiment(targets=(1e-2, 3e-3, 1e-3), qois=("rel_L2", "rel_H1", "energy", "stress_L2")):
    """FEM level for a prescribed accuracy on each class in turn, using only the OTHER classes (memory)
    against the no-memory default (the finest coarse level, 8, which always costs the most). Regret is the
    seconds of the chosen level over those of the cheapest level that meets the target; a miss is a
    chosen level whose actual mean error exceeds the target."""
    recs = load()
    fem = [r for r in recs if r["kind"] == "fem"]
    rows = []
    for cls in CLASSES:
        mine = {r["level"]: r for r in fem if r["class"] == cls}
        if not mine:
            continue
        f = mine[min(mine)]["features"]
        for q in qois:
            for t in targets:
                ok = [n for n in sorted(mine) if mine[n]["errors_mean"][q] <= t]
                oracle = ok[0] if ok else None
                pick = choose_level(recs, f, q, t, exclude=cls)
                sec = lambda n: mine[n]["seconds_cpu"] or mine[n]["n_dof"]
                rows.append({"class": cls, "qoi": q, "target": t, "oracle": oracle, "memory": pick, "default": 8,
                             "memory_miss": pick is not None and mine[pick]["errors_mean"][q] > t,
                             "default_miss": mine[8]["errors_mean"][q] > t,
                             "memory_regret": (sec(pick) / sec(oracle)) if (pick and oracle) else None,
                             "default_regret": (sec(8) / sec(oracle)) if oracle else None})
    def agg(key):
        v = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(v)) if v else None
    out = {"n_decisions": len(rows), "memory_miss_rate": float(np.mean([r["memory_miss"] for r in rows])),
           "default_miss_rate": float(np.mean([r["default_miss"] for r in rows])),
           "memory_mean_regret": agg("memory_regret"), "default_mean_regret": agg("default_regret"),
           "memory_no_choice": int(sum(r["memory"] is None for r in rows)), "rows": rows}
    json.dump(out, open(os.path.join(HERE, "knowledge_experiment.json"), "w"), indent=0)
    print({k: v for k, v in out.items() if k != "rows"})
    return out


if __name__ == "__main__":
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    {"build": build, "experiment": experiment, "sequential": experiment_sequential}[sys.argv[1]]()


# ------------------------------------------------------------------ round M2 (19 Dec) -------------
# Lessons of round M: (1) in more than half of the decisions no coarse level meets the target, and the agents
# could only answer with level 8; (2) the memory's prediction was biased low for the generated classes. The
# improved agent therefore (a) may answer '>8' (refine beyond the coarse levels) and (b) corrects its prediction
# by the error ratios (actual / predicted) it has observed on classes it already holds, with a safety factor
# from their spread. Pre-registration: knowledge_m2_preregistration.json.
def _predict(fem, f, qoi, exclude):
    near = _nearest([r for r in fem if r["class"] not in exclude], f, None)
    out = {}
    for n in (2, 3, 4, 6, 8):
        v = [r["errors_mean"][qoi] for r in fem if r["class"] in near and r["level"] == n]
        if v:
            out[n] = math.exp(np.mean(np.log(np.maximum(v, 1e-30))))
    return out


_IDX = {}


def _index(fem, qoi):
    """Arrays for the vectorised calibration (20 Dec, round K: 1000 classes): classes in sorted order, their
    feature vectors, and per class and level the error values in record order."""
    key = (id(fem), len(fem), qoi)
    if key not in _IDX:
        cls = sorted({r["class"] for r in fem if r.get("class")})
        pos = {c: i for i, c in enumerate(cls)}
        vals = [{} for _ in cls]
        last = [{} for _ in cls]
        for k, r in enumerate(fem):
            i = pos[r["class"]]
            vals[i].setdefault(r["level"], []).append((k, r["errors_mean"][qoi]))
            last[i][r["level"]] = r["errors_mean"][qoi]
        F = np.array([_fv(c, fem) for c in cls])
        _IDX.clear()
        _IDX[key] = (cls, pos, F, vals, last)
    return _IDX[key]


def calibration(fem, qoi, calib, exclude):
    """log(actual / predicted) over the levels of every calibration class, each predicted from the others.
    Vectorised form of calibration_reference (same nearest classes, same order of the terms); round M2's
    decisions were checked to be identical."""
    cls, pos, F, vals, last = _index(fem, qoi)
    excl = np.zeros(len(cls), bool)
    for c in exclude:
        if c in pos:
            excl[pos[c]] = True
    lr = []
    for c in calib:
        if c not in pos:
            continue
        i = pos[c]
        m = ~excl
        m[i] = False
        idx = np.nonzero(m)[0]
        if not len(idx):
            continue
        FS = F[idx]
        sd = np.std(FS, 0) + 1e-9
        D = (FS - F[i]) / sd
        d = np.linalg.norm(D, axis=1)
        near = idx[np.argsort(d, kind="stable")[:3]]
        for n in (2, 3, 4, 6, 8):
            v = [x for _, x in sorted(kx for j in near for kx in vals[j].get(n, []))]     # record order
            if v and n in last[i]:
                p = math.exp(np.mean(np.log(np.maximum(v, 1e-30))))
                lr.append(math.log(max(last[i][n], 1e-30) / p))
    return (float(np.median(lr)), float(np.std(lr))) if lr else (0.0, 0.0)


def calibration_reference(fem, qoi, calib, exclude):
    """log(actual / predicted) over the levels of every calibration class, each predicted from the others."""
    lr = []
    for c in calib:
        mine = {r["level"]: r for r in fem if r["class"] == c}
        if not mine:
            continue
        p = _predict(fem, mine[min(mine)]["features"], qoi, set(exclude) | {c})
        lr += [math.log(max(mine[n]["errors_mean"][qoi], 1e-30) / p[n]) for n in p if n in mine]
    return (float(np.median(lr)), float(np.std(lr))) if lr else (0.0, 0.0)


def choose_level_v2(fem, f, qoi, target, exclude, calib, cal_cache=None):
    """Coarsest level whose bias-corrected predicted error, times a safety factor, meets the target; '>8' if none."""
    key = (qoi, tuple(sorted(calib)), tuple(sorted(exclude)))
    if cal_cache is not None and key in cal_cache:
        bias, spread = cal_cache[key]
    else:
        bias, spread = calibration(fem, qoi, calib, exclude)
        if cal_cache is not None:
            cal_cache[key] = (bias, spread)
    safety = math.exp(min(max(spread, 0.0), math.log(3.0)))
    p = _predict(fem, f, qoi, exclude)
    for n in sorted(p):
        if p[n] * math.exp(bias) * safety <= target:
            return n
    return ">8"


def experiment_m2(targets=(1e-2, 3e-3, 1e-3), qois=("rel_L2", "rel_H1", "energy", "stress_L2"), first_new=17,
                  out_name="knowledge_experiment_m2.json", last=None):
    """Round M2 on the classes drawn from X<first_new> on, in the order drawn. Agents: original growing
    (round M's rule, level 8 as fallback), improved growing (memory and calibration of every class held
    before: hand-made, the generated classes of round M and the earlier new classes), improved frozen
    (calibration and memory without the new classes), default (level 8). Scoring with '>8' allowed: a
    decision misses if the chosen coarse level's mean error exceeds the target, if '>8' is answered while a
    coarse level would have met it, or if a coarse level is chosen while none meets the target."""
    recs = load()
    fem = [r for r in recs if r["kind"] == "fem"]
    drawn = [c["name"] for c in json.load(open(os.path.join(HERE, "generated_classes.json")))]
    have = {r["class"] for r in fem}
    old = [c for c in drawn[:first_new - 1] if c in have]
    new_all = drawn[first_new - 1:last]        # 20 Dec: last bounds the range (round M2 = X017-X116 as registered)
    new = [c for c in new_all if c in have]
    excluded = {}
    for c in new_all:
        if c not in new:
            pf = os.path.join(HERE, "no_runs", c, "pilot.json")
            excluded[c] = (json.load(open(pf)).get("error", "no verified reference") if os.path.exists(pf) else "no data")
    cache, rows = {}, []
    for k, cls in enumerate(new):
        mine = {r["level"]: r for r in fem if r["class"] == cls}
        f = mine[min(mine)]["features"]
        later, all_new = set(new[k:]), set(new)
        sec = lambda n: mine[n]["seconds_cpu"] or mine[n]["n_dof"]
        for q in qois:
            for t in targets:
                ok = [n for n in sorted(mine) if mine[n]["errors_mean"][q] <= t]
                oracle = ok[0] if ok else None
                row = {"class": cls, "position": drawn.index(cls) + 1, "qoi": q, "target": t, "oracle": oracle}
                picks = {"original_growing": choose_level(recs, f, q, t, exclude=later) or 8,
                         "improved_growing": choose_level_v2(fem, f, q, t, later, old + new[:k], cache),
                         "improved_frozen": choose_level_v2(fem, f, q, t, all_new, old, cache),
                         "default": 8}
                for name, pick in picks.items():
                    row[name] = pick
                    if pick == ">8":
                        miss = oracle is not None
                    else:
                        miss = bool(mine[pick]["errors_mean"][q] > t)
                    row[name + "_miss"] = miss
                    row[name + "_regret"] = (sec(pick) / sec(oracle)) if (oracle and pick != ">8" and not miss) else None
                rows.append(row)

    def agg(sel, name):
        rr = [r for r in rows if sel(r)]
        reg = [r[name + "_regret"] for r in rr if r[name + "_regret"] is not None]
        return {"miss_rate": float(np.mean([r[name + "_miss"] for r in rr])) if rr else None,
                "mean_regret": float(np.mean(reg)) if reg else None, "n": len(rr)}
    pos = sorted({r["position"] for r in rows})
    mid = pos[len(pos) // 2] if pos else 0
    out = {"n_classes": len(new), "n_decisions": len(rows), "excluded": excluded,
           "feasible": int(sum(r["oracle"] is not None for r in rows))}
    for name in ("original_growing", "improved_growing", "improved_frozen", "default"):
        out[name] = {"all": agg(lambda r: True, name), "feasible": agg(lambda r: r["oracle"] is not None, name),
                     "infeasible": agg(lambda r: r["oracle"] is None, name),
                     "first_half": agg(lambda r: r["position"] < mid, name),
                     "second_half": agg(lambda r: r["position"] >= mid, name)}
    out["rows"] = rows
    json.dump(out, open(os.path.join(HERE, out_name), "w"), indent=0)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1)[:3000])
    return out
