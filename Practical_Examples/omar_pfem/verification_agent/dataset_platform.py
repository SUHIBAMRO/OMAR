"""Benchmark and dataset platform, first version (3 Dec 2026; reply of 30 Nov, step 3: "an automated
benchmark and dataset platform consisting of [many] parametrized problem classes, each with many
training and testing samples ... numerically verified reference data ... evidence and costs").

A problem class is a parameter box and a function from parameters to a geometry2d description.
For every class the platform
  1. checks the adequacy of the reference level on pilot samples (the extreme corners of the two
     main parameters and Latin-hypercube samples): the relative L2 difference of the quadratic
     solutions at levels n and 2n must be at most 1e-4; the first adequate level of 16, 32 is used,
     otherwise the class is recorded as not verified at these levels;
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


CLASSES = {
    "A_nh_plate_hole": {"names": ("r", "nu", "tx", "ty"),
                        "box": {"r": (0.5, 4.0), "nu": (0.2, 0.45), "tx": (0.5, 4.0), "ty": (0.0, 2.0)},
                        "description": _plate_hole, "main": ("r", "tx"),
                        "text": "quarter plate 10 x 10 with a circular hole of radius r at the corner, symmetry on the cut edges, dead tractions tx, ty"},
    "B_nh_cook": {"names": ("a", "H", "nu", "F"),
                  "box": {"a": (36.0, 52.0), "H": (8.0, 24.0), "nu": (0.2, 0.45), "F": (0.02, 0.2)},
                  "description": _cook, "main": ("H", "F"),
                  "text": "Cook-type tapered panel: clamped edge 0 <= y <= a at x = 0, loaded edge a <= y <= a + H at x = 48, total shear force F, E = 1"},
    "C_nh_l_bracket": {"names": ("t1", "t2", "nu", "ty"),
                       "box": {"t1": (2.0, 5.0), "t2": (2.0, 5.0), "nu": (0.2, 0.45), "ty": (-0.4, -0.05)},
                       "description": _l_bracket, "main": ("t1", "ty"),
                       "text": "L-bracket 10 x 10 with arm thicknesses t1 (horizontal) and t2 (vertical), clamped at the top of the vertical arm, traction ty on the end of the horizontal arm, E = 50; re-entrant corner at (t2, t1)"},
}


def sample(cls, n, seed):
    from scipy.stats import qmc
    C = CLASSES[cls]
    lo = np.array([C["box"][k][0] for k in C["names"]])
    hi = np.array([C["box"][k][1] for k in C["names"]])
    return lo + qmc.LatinHypercube(d=len(lo), seed=seed).random(n) * (hi - lo)


def solve(cls, p, n):
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    prob = G2.make(CLASSES[cls]["description"](p))
    lev = GA.level(prob, n)
    err = None
    for steps in (4, 8, 16):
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
    raise RuntimeError(f"no convergence with 16 load steps: {err}")


def fingerprint():
    h = hashlib.sha256()
    for f in ("dataset_platform.py", "geometry2d.py", "gpu_fem_assessment.py", "pipeline2d.py",
              "pipeline2d_nh.py", "no_data.py", "kinn.py"):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()


def pilot(cls, log=print):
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
    res = {"criterion": CRITERION, "rows": []}
    for n in LEVELS:
        worst, rows = 0.0, []
        for p in pts:
            a, b = solve(cls, p, n), solve(cls, p, 2 * n)
            x, e, ub = D.nodal(b)
            d = D.rel_l2(x, e, D.on_nodes(a, x), ub)
            worst = max(worst, d)
            rows.append({"params": dict(zip(C["names"], map(float, p))), "level": n,
                         "rel_L2_vs_2n": d, "seconds": a["seconds"]})
            log(f"{cls} pilot n={n}: {rows[-1]['params']} L2 {n}/{2 * n} {d:.2e}")
        res["rows"] += rows
        res[f"worst_{n}_vs_{2 * n}"] = worst
        if worst <= CRITERION:
            res["reference_level"] = n
            break
    res.setdefault("reference_level", None)
    return res


def run(cls, n_train=100, n_test=25, log=print):
    from omar_pfem.verification_agent import no_data as D
    out = os.path.join(ROOT, cls)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    pil = pilot(cls, log)
    json.dump(pil, open(os.path.join(out, "pilot.json"), "w"), indent=1)
    man = {"class": cls, "definition": {k: v for k, v in CLASSES[cls].items() if k != "description"},
           "material": "compressible neo-Hookean, plane strain", "element": "P2 (quadratic triangles)",
           "solver": "scikit-fem + PARDISO, Newton, 4 load steps (8, 16 if needed)",
           "code_fingerprint": fingerprint(), "evidence": {"criterion": CRITERION,
                                                          "reference_level": pil["reference_level"],
                                                          **{k: v for k, v in pil.items() if k.startswith("worst")}},
           "pilot_seconds": time.time() - t0, "splits": {}}
    n_ref = pil["reference_level"]
    if n_ref is None:
        man["status"] = "not verified at levels 16 and 32: no data generated"
        json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=float)
        log(f"{cls}: {man['status']}")
        return man
    for split, n, seed in (("test", n_test, 1), ("train", n_train, 0)):
        P = sample(cls, n, seed)
        arr, secs, steps, q = {}, [], [], {}
        for i, p in enumerate(P):
            s = solve(cls, p, n_ref)
            x, e, u = D.nodal(s)
            arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = x, e.astype(np.int32), u
            secs.append(s["seconds"])
            steps.append(s["load_steps"])
            for k, v in s["qois"].items():
                q.setdefault(k, []).append(v)
            if i % 25 == 0:
                log(f"{cls} {split} {i}/{n}: {s['seconds']:.2f} s, {len(x)} nodes")
        np.savez_compressed(os.path.join(out, f"{split}.npz"), params=P, seconds=np.array(secs),
                            load_steps=np.array(steps), level=n_ref,
                            **{k: np.array(v) for k, v in q.items()}, **arr)
        man["splits"][split] = {"n": n, "seed": seed, "cpu_seconds_total": float(sum(secs)),
                                "cpu_seconds_per_sample": float(np.mean(secs)),
                                "load_steps_max": int(max(steps))}
    man["status"] = "generated"
    man["wall_seconds"] = time.time() - t0
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, default=float)
    log(f"{cls}: generated; reference level {n_ref}; {man['splits']}")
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
