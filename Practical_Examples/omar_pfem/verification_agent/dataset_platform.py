"""Benchmark and dataset platform, first version (3 Dec 2026; reply of 30 Nov, step 3: "an automated
benchmark and dataset platform consisting of [many] parametrized problem classes, each with many
training and testing samples ... numerically verified reference data ... evidence and costs").

A problem class is a parameter box and a function from parameters to a geometry2d description.
For every class the platform
  1. checks the adequacy of the reference mesh on pilot samples (the extreme corners of the two
     main parameters and Latin-hypercube samples): the relative L2 difference of the quadratic
     solutions at levels n and 2n must be at most 1e-4. Candidates, cheapest first: uniform 16,
     graded 16, uniform 32, graded 32, where "graded" grades every rate-limiting corner with
     g > p / lambda (the full-grading plan of the refinement-strategy module); the first adequate one
     is used, otherwise the class is recorded as not verified;
  2. generates training and test samples (Latin hypercube, fixed seeds) at that level;
  3. writes a manifest with the class definition, the code fingerprint, the evidence of step 1 and
     the costs (CPU seconds per sample, total).

The material is compressible neo-Hookean in plane strain throughout (2D static hyperelasticity).

    python -m omar_pfem.verification_agent.dataset_platform run <class> [--train N] [--test N]
    python -m omar_pfem.verification_agent.dataset_platform list
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "no_runs")
CRITERION = 1e-4
LEVELS = (16, 32)


def _plate_hole(p):
    from omar_pfem.verification_agent import no_data as D
    return D.description(p)


def _cook(p):
    a, H, nu, F = (float(v) for v in p)
    return {"name": "class_B", "material": "neo_hookean", "E": 1.0, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [48, a], [48, a + H], [0, a]], "holes": []},
            "bcs": [{"segment": [[0, 0], [0, a]], "type": "clamped"},
                    {"segment": [[48, a], [48, a + H]], "type": "traction", "t": [0.0, F / H]}],
            "points": {"v_tip": [48, a + H / 2, "y"]}}


def _l_bracket(p):
    t1, t2, nu, ty = (float(v) for v in p)
    W = 10.0
    return {"name": "class_C", "material": "neo_hookean", "E": 50.0, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [W, 0], [W, t1], [t2, t1], [t2, W], [0, W]], "holes": []},
            "bcs": [{"segment": [[0, W], [t2, W]], "type": "clamped"},
                    {"segment": [[W, 0], [W, t1]], "type": "traction", "t": [0.0, ty]}],
            "points": {"v_tip": [W, t1 / 2, "y"]}}


def _two_holes(p):
    r1, r2, dy, tx = (float(v) for v in p)
    return {"name": "class_D", "material": "neo_hookean", "E": 50.0, "nu": 0.3, "plane": "strain",
            "domain": {"outer": [[0, 0], [20, 0], [20, 10], [0, 10]],
                       "holes": [{"circle": [6.5, 5.0 - dy, r1]}, {"circle": [13.5, 5.0 + dy, r2]}]},
            "bcs": [{"segment": [[0, 0], [0, 10]], "type": "clamped"},
                    {"segment": [[20, 0], [20, 10]], "type": "traction", "t": [tx, 0.0]}],
            "points": {"u_right_mid": [20, 5, "x"]}}


def _square_hole(p):
    import math
    s, th, nu, tx = (float(v) for v in p)
    c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
    sq = [[10 + s * (c * a - sn * b), 5 + s * (sn * a + c * b)] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return {"name": "class_E", "material": "neo_hookean", "E": 50.0, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [20, 0], [20, 10], [0, 10]], "holes": [{"polygon": sq}]},
            "bcs": [{"segment": [[0, 0], [0, 10]], "type": "clamped"},
                    {"segment": [[20, 0], [20, 10]], "type": "traction", "t": [tx, 0.0]}],
            "points": {"u_right_mid": [20, 5, "x"]}}


def _notched_bar(p):
    d, w, nu, tx = (float(v) for v in p)
    return {"name": "class_F", "material": "neo_hookean", "E": 50.0, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [20, 0], [20, 6], [10 + w, 6], [10, 6 - d], [10 - w, 6], [0, 6]], "holes": []},
            "bcs": [{"segment": [[0, 0], [0, 6]], "type": "clamped"},
                    {"segment": [[20, 0], [20, 6]], "type": "traction", "t": [tx, 0.0]}],
            "points": {"u_right_bottom": [20, 0, "x"]}}


def _stepped_plate(p):
    a, h, nu, tx = (float(v) for v in p)
    return {"name": "class_G", "material": "neo_hookean", "E": 50.0, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [20, 0], [20, 10 - h], [a, 10 - h], [a, 10], [0, 10]], "holes": []},
            "bcs": [{"segment": [[0, 0], [0, 10]], "type": "clamped"},
                    {"segment": [[20, 0], [20, 10 - h]], "type": "traction", "t": [tx, 0.0]}],
            "points": {"u_right_bottom": [20, 0, "x"]}}


def _beam_hole(p):
    xc, r, nu, ty = (float(v) for v in p)
    return {"name": "class_H", "material": "neo_hookean", "E": 50.0, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [20, 0], [20, 4], [0, 4]], "holes": [{"circle": [xc, 2.0, r]}]},
            "bcs": [{"segment": [[0, 0], [0, 4]], "type": "clamped"},
                    {"segment": [[20, 0], [20, 4]], "type": "traction", "t": [0.0, ty]}],
            "points": {"v_tip": [20, 0, "y"]}}


CLASSES = {
    "A_nh_plate_hole": {"names": ("r", "nu", "tx", "ty"),
                        "box": {"r": (0.5, 4.0), "nu": (0.2, 0.45), "tx": (0.5, 4.0), "ty": (0.0, 2.0)},
                        "description": _plate_hole, "main": ("r", "tx"),
                        "text": "quarter plate 10 x 10 with a circular hole of radius r at the corner, symmetry on the cut edges, dead tractions tx, ty"},
    "B_nh_cook": {"names": ("a", "H", "nu", "F"),
                  "box": {"a": (36.0, 52.0), "H": (8.0, 24.0), "nu": (0.2, 0.45), "F": (0.02, 0.1)},     # 3 Dec: narrowed from (0.02, 0.2) before any data: at F = 0.2 the finest graded pilot mesh (level 64) inverts elements at the loaded corner and Newton fails with 16 load steps
                  "description": _cook, "main": ("H", "F"),
                  "text": "Cook-type tapered panel: clamped edge 0 <= y <= a at x = 0, loaded edge a <= y <= a + H at x = 48, total shear force F, E = 1"},
    "C_nh_l_bracket": {"names": ("t1", "t2", "nu", "ty"),
                       "box": {"t1": (2.0, 5.0), "t2": (2.0, 5.0), "nu": (0.2, 0.45), "ty": (-0.15, -0.02)},     # 3 Dec: narrowed from (-0.4, -0.05) before any data: tip deflection up to ~2/3 of the arm length made the fine graded pilot solves restart Newton repeatedly
                       "description": _l_bracket, "main": ("t1", "ty"),
                       "text": "L-bracket 10 x 10 with arm thicknesses t1 (horizontal) and t2 (vertical), clamped at the top of the vertical arm, traction ty on the end of the horizontal arm, E = 50; re-entrant corner at (t2, t1)"},
    "D_nh_two_holes": {"names": ("r1", "r2", "dy", "tx"),
                       "box": {"r1": (0.8, 2.2), "r2": (0.8, 2.2), "dy": (-1.5, 1.5), "tx": (0.5, 3.0)},
                       "description": _two_holes, "main": ("r1", "tx"),
                       "text": "plate 20 x 10 with two interior circular holes (radii r1, r2; vertical offsets -dy, +dy from the mid-line), clamped at x = 0, traction tx at x = 20, E = 50, nu = 0.3"},
    "E_nh_square_hole": {"names": ("s", "theta", "nu", "tx"),
                         "box": {"s": (0.8, 1.6), "theta": (0.0, 45.0), "nu": (0.2, 0.45), "tx": (0.3, 1.5)},     # 3 Dec: narrowed before any data (s up to 2.0 and tx up to 3.0 needed many load steps at the finest graded pilot level)
                         "description": _square_hole, "main": ("s", "tx"),
                         "text": "plate 20 x 10 with a square hole of half-size s rotated by theta degrees at the centre, clamped at x = 0, traction tx at x = 20, E = 50; re-entrant hole corners"},
    "F_nh_notched_bar": {"names": ("d", "w", "nu", "tx"),
                         "box": {"d": (1.0, 2.5), "w": (0.5, 2.0), "nu": (0.2, 0.45), "tx": (0.3, 1.5)},     # 3 Dec: narrowed before any data, as class E
                         "description": _notched_bar, "main": ("d", "tx"),
                         "text": "bar 20 x 6 with a V-notch of depth d and half-width w at the top mid-span, clamped at x = 0, traction tx at x = 20, E = 50; re-entrant notch tip"},
    "G_nh_stepped_plate": {"names": ("a", "h", "nu", "tx"),
                           "box": {"a": (6.0, 14.0), "h": (2.0, 5.0), "nu": (0.2, 0.45), "tx": (0.3, 1.5)},
                           "description": _stepped_plate, "main": ("h", "tx"),
                           "text": "stepped plate 20 x 10, width reduced by h for x > a (step on the top edge), clamped at x = 0, traction tx at x = 20, E = 50; re-entrant corner at the step (4 Dec)"},
    "H_nh_beam_hole": {"names": ("xc", "r", "nu", "ty"),
                       "box": {"xc": (5.0, 15.0), "r": (0.5, 1.4), "nu": (0.2, 0.45), "ty": (-0.05, -0.01)},
                       "description": _beam_hole, "main": ("r", "ty"),
                       "text": "cantilever 20 x 4 with a circular hole of radius r at (xc, 2), clamped at x = 0, transverse traction ty at x = 20 (bending), E = 50 (4 Dec)"},
}
# 16 Dec: classes drawn by class_generator.py, registered from their saved specifications (also in
# spawned worker processes)
try:
    from omar_pfem.verification_agent import class_generator as _CG
    CLASSES.update(_CG.registered())
except Exception:                                   # noqa: BLE001
    pass


def sample(cls, n, seed):
    from scipy.stats import qmc
    C = CLASSES[cls]
    lo = np.array([C["box"][k][0] for k in C["names"]])
    hi = np.array([C["box"][k][1] for k in C["names"]])
    return lo + qmc.LatinHypercube(d=len(lo), seed=seed).random(n) * (hi - lo)


CANDIDATES = (("uniform", 16), ("graded", 16), ("uniform", 32), ("graded", 32))


def grading_plan(prob, degree=2):
    """Full grading: every corner with lambda < p, g > p / lambda (refinement_strategy.plans)."""
    from omar_pfem.verification_agent.remedy import plan_grading
    plan = {"x": {}, "y": {}}
    for c in prob.corners:
        if c["rate_limiting"] and min(c["rate_limiting"]) < degree:
            g = plan_grading(min(c["rate_limiting"]), degree)["g"]
            plan["x"][c["x"]] = max(plan["x"].get(c["x"], 0), g)
            plan["y"][c["y"]] = max(plan["y"].get(c["y"], 0), g)
    return plan if (plan["x"] or plan["y"]) else None


def solve(cls, p, n, mesh="uniform"):
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    prob = G2.make(CLASSES[cls]["description"](p))
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    lev = GA.level(prob, n, grading_plan(prob) if mesh == "graded" else None,
                   straight=straight and mesh == "graded")
    err = None
    for steps in STEPS:
        try:
            t0 = time.perf_counter()
            u, _ = GA.solve_skfem_pardiso(prob, lev, nsteps=steps)
            sec = time.perf_counter() - t0
            if not np.all(np.isfinite(u)):
                raise RuntimeError("non-finite solution")
            return {"level": lev, "u": u, "seconds": sec, "load_steps": steps,
                    "qois": {k: float(v) for k, v in GA.qois(prob, lev, u).items()}}
        except Exception as e:                       # noqa: PERF203
            err = e
    raise RuntimeError(f"no convergence with {STEPS[-1]} load steps: {err}")


# 3 Dec: 32 and 64 added after one class-E training sample failed with 16 (a sample that converges
# with fewer steps is unchanged, so data generated before are unaffected)
STEPS = (4, 8, 16, 32, 64)


def fingerprint():
    h = hashlib.sha256()
    for f in ("dataset_platform.py", "remedy.py", "geometry2d.py", "gpu_fem_assessment.py", "pipeline2d.py",
              "pipeline2d_nh.py", "no_data.py", "kinn.py", "materials2d.py"):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()


import multiprocessing as _mp

WORKERS = 3      # spawned workers (forked ones deadlock in the threaded sparse solvers)


def _pilot_one(args):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_data as D
    cls, p, n, mesh = args
    a, b = solve(cls, p, n, mesh), solve(cls, p, 2 * n, mesh)
    x, e, ub = D.nodal(b)
    return {"params": dict(zip(CLASSES[cls]["names"], map(float, p))), "mesh": mesh, "level": n,
            "rel_L2_vs_2n": D.rel_l2(x, e, D.on_nodes(a, x), ub), "seconds": a["seconds"]}


def _gen_one(args):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_data as D
    cls, p, n, mesh = args
    try:
        s = solve(cls, p, n, mesh)
    except RuntimeError as ex:                     # 3 Dec: recorded and excluded, see run()
        return None, str(ex)[:200]
    x, e, u = D.nodal(s)
    return x, e.astype(np.int32), u, s["seconds"], s["load_steps"], s["qois"]


def pilot(cls, log=print):
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import no_data as D
    C = CLASSES[cls]
    mid = {k: float(np.mean(C["box"][k])) for k in C["names"]}
    pts = []
    m1, m2 = C["main"]
    for a in C["box"][m1]:
        for b in C["box"][m2]:
            q = dict(mid, **{m1: a, m2: b})
            pts.append([q[k] for k in C["names"]])
    pts += [list(x) for x in sample(cls, 6, 7)]
    singular = grading_plan(G2.make(C["description"](pts[0]))) is not None
    res = {"criterion": CRITERION, "rows": [], "tried": []}
    for mesh, n in CANDIDATES:
        if mesh == "graded" and not singular:
            continue
        worst, rows = 0.0, []
        # 3 Dec: the first sample alone (a failing candidate stops at once), the others in parallel
        first = _pilot_one((cls, pts[0], n, mesh))
        results = [first]
        if first["rel_L2_vs_2n"] <= CRITERION and len(pts) > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=WORKERS, mp_context=_mp.get_context("spawn")) as ex:
                results += list(ex.map(_pilot_one, [(cls, p, n, mesh) for p in pts[1:]]))
        for r in results:
            worst = max(worst, r["rel_L2_vs_2n"])
            rows.append(r)
            log(f"{cls} pilot {mesh} n={n}: {r['params']} L2 {n}/{2 * n} {r['rel_L2_vs_2n']:.2e}")
        res["rows"] += rows
        res["tried"].append({"mesh": mesh, "level": n, "worst": worst, "adequate": worst <= CRITERION,
                             "samples": len(rows)})
        if worst <= CRITERION:
            res["reference"] = {"mesh": mesh, "level": n}
            break
    res.setdefault("reference", None)
    return res


def run(cls, n_train=100, n_test=25, log=print):
    from omar_pfem.verification_agent import no_data as D
    out = os.path.join(ROOT, cls)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    pf = os.path.join(out, "pilot.json")
    reused = os.path.exists(pf) and json.load(open(pf)).get("reference") is not None
    if reused:                                   # 3 Dec: resume after an interrupted generation
        pil = json.load(open(pf))
        log(f"{cls}: pilot reused from {pf}: reference {pil['reference']}")
    else:
        pil = pilot(cls, log)
        json.dump(pil, open(pf, "w"), indent=1)
    man = {"class": cls, "definition": {k: v for k, v in CLASSES[cls].items() if k != "description"},
           "material": "compressible neo-Hookean, plane strain", "element": "P2 (quadratic triangles)",
           "solver": "scikit-fem + PARDISO, Newton, 4 load steps (8, 16, 32, 64 if needed)",
           "code_fingerprint": fingerprint(), "evidence": {"criterion": CRITERION,
                                                          "reference": pil["reference"],
                                                          "candidates_tried": pil["tried"]},
           "pilot_seconds": time.time() - t0, "pilot_reused": reused, "splits": {}}
    if pil["reference"] is None:
        man["status"] = "not verified with uniform or graded meshes at levels 16 and 32: no data generated"
        json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=float)
        log(f"{cls}: {man['status']}")
        return man
    for split, n, seed in (("test", n_test, 1), ("train", n_train, 0)):
        P = sample(cls, n, seed)
        f_split = os.path.join(out, f"{split}.npz")
        if os.path.exists(f_split):                # resume: a completed split is kept
            z = np.load(f_split)
            if len(z["params"]) == n and np.allclose(z["params"], P):     # (exclusions: regenerate)
                man["splits"][split] = {"n": n, "seed": seed, "cpu_seconds_total": float(z["seconds"].sum()),
                                        "cpu_seconds_per_sample": float(z["seconds"].mean()),
                                        "load_steps_max": int(z["load_steps"].max()), "reused": True}
                log(f"{cls} {split}: reused {f_split}")
                continue
        arr, secs, steps, q = {}, [], [], {}
        from concurrent.futures import ProcessPoolExecutor
        args = [(cls, p, pil["reference"]["level"], pil["reference"]["mesh"]) for p in P]
        failed, kept = [], []
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=_mp.get_context("spawn")) as ex:     # 3 Dec: parallel; each sample timed in its process
            for j, res in enumerate(ex.map(_gen_one, args)):
                if res[0] is None:
                    # 3 Dec rule (after class E sample 70 failed with 64 load steps, before any training on
                    # E): a sample whose reference solve fails is excluded and listed in the manifest
                    failed.append({"index": j, "params": dict(zip(CLASSES[cls]["names"], map(float, P[j]))),
                                   "error": res[1]})
                    log(f"{cls} {split} sample {j} EXCLUDED: {res[1]}")
                    continue
                x, e, u, sec, st, qq = res
                i = len(kept)
                kept.append(j)
                arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = x, e, u
                secs.append(sec)
                steps.append(st)
                for k, v in qq.items():
                    q.setdefault(k, []).append(v)
                if i % 25 == 0:
                    log(f"{cls} {split} {i}/{n}: {sec:.2f} s, {len(x)} nodes")
        np.savez_compressed(os.path.join(out, f"{split}.npz"), params=P[kept], seconds=np.array(secs),
                            load_steps=np.array(steps), level=pil["reference"]["level"],
                            mesh=pil["reference"]["mesh"],
                            **{k: np.array(v) for k, v in q.items()}, **arr)
        man["splits"][split] = {"n": len(kept), "n_requested": n, "excluded": failed, "seed": seed,
                                "cpu_seconds_total": float(sum(secs)),
                                "cpu_seconds_per_sample": float(np.mean(secs)),
                                "load_steps_max": int(max(steps))}
    man["status"] = "generated"
    man["wall_seconds"] = time.time() - t0
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=float)
    log(f"{cls}: generated; reference {pil['reference']}; {man['splits']}")
    return man


def listing():
    for cls, C in CLASSES.items():
        f = os.path.join(ROOT, cls, "manifest.json")
        st = json.load(open(f))["status"] if os.path.exists(f) else (
            "generated (no_data.py, class A)" if cls.startswith("A_") else "not generated")
        print(f"{cls:18s} {st:40s} {C['text']}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls", nargs="?")
    ap.add_argument("--train", type=int, default=100)
    ap.add_argument("--test", type=int, default=25)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.cls, a.train, a.test)
    else:
        listing()
