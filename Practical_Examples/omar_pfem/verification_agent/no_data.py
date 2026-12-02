"""Numerically verified reference data for the neural-operator assessment (2 Dec 2026; step 2 of
Professor Rabczuk's reply of 30 Nov; pre-registration no_assessment_preregistration.json).

Problem class A: 2D static compressible neo-Hookean, plane strain, quarter plate 10 x 10 with a
circular hole of radius r at the origin, symmetry on x = 0 and y = 0, dead tractions tx (x = 10)
and ty (y = 10), E = 50; parameters (r, nu, tx, ty) from a Latin hypercube.

    python -m omar_pfem.verification_agent.no_data pilot        adequacy of the reference level
    python -m omar_pfem.verification_agent.no_data generate     train (400) and test (100) samples
    python -m omar_pfem.verification_agent.no_data fem          FEM at coarse levels on the test set

Every sample stores the P2 nodes, the P2 connectivity, the nodal displacements, the point values
and the solve time; the error norm is the L2 norm with the P2 mass matrix (straight triangles).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "no_runs", "class_A")
PRE = os.path.join(HERE, "no_assessment_preregistration.json")
BOX = {"r": (0.5, 4.0), "nu": (0.2, 0.45), "tx": (0.5, 4.0), "ty": (0.0, 2.0)}
NAMES = ("r", "nu", "tx", "ty")
N_TRAIN, N_TEST = 400, 100
REF_LEVEL = 16
COARSE = (2, 3, 4, 6, 8)
L = 10.0
E = 50.0

# P2 mass matrix of a straight triangle (vertices 0, 1, 2; edge nodes (0,1), (1,2), (2,0)) / area
_M6 = np.array([[6, -1, -1, 0, -4, 0], [-1, 6, -1, 0, 0, -4], [-1, -1, 6, -4, 0, 0],
                [0, 0, -4, 32, 16, 16], [-4, 0, 0, 16, 32, 16], [0, -4, 0, 16, 16, 32]]) / 180.0


def sample(n, seed):
    from scipy.stats import qmc
    x = qmc.LatinHypercube(d=4, seed=seed).random(n)
    lo = np.array([BOX[k][0] for k in NAMES])
    hi = np.array([BOX[k][1] for k in NAMES])
    return lo + x * (hi - lo)


def description(p):
    r, nu, tx, ty = (float(v) for v in p)
    return {"name": "class_A", "material": "neo_hookean", "E": E, "nu": nu, "plane": "strain",
            "domain": {"outer": [[0, 0], [L, 0], [L, L], [0, L]], "holes": [{"circle": [0, 0, r]}]},
            "bcs": [{"segment": [[r, 0], [L, 0]], "type": "symmetry"},
                    {"segment": [[0, r], [0, L]], "type": "symmetry"},
                    {"segment": [[L, 0], [L, L]], "type": "traction", "t": [tx, 0.0]},
                    {"segment": [[0, L], [L, L]], "type": "traction", "t": [0.0, ty]}],
            "points": {"u_right": [L, 0, "x"], "v_hole_top": [0, r, "y"]}}


def make(p):
    from omar_pfem.verification_agent import geometry2d as G2
    return G2.make(description(p))


def solve(p, n):
    """P2 solve at level n; more load steps if Newton fails."""
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    prob = make(p)
    lev = GA.level(prob, n)
    err = None
    for steps in (4, 8, 16):
        try:
            t0 = time.perf_counter()
            u, meta = GA.solve_skfem_pardiso(prob, lev, nsteps=steps)
            sec = time.perf_counter() - t0
            if not np.all(np.isfinite(u)):
                raise RuntimeError("non-finite solution")
            q = GA.qois(prob, lev, u)
            return {"prob": prob, "level": lev, "u": u, "seconds": sec, "load_steps": steps,
                    "qois": {k: float(v) for k, v in q.items()}}
        except Exception as e:                       # noqa: PERF203
            err = e
    raise RuntimeError(f"no convergence with 16 load steps: {err}")


def nodal(sol):
    lev = sol["level"]
    return lev["nodes"].copy(), lev["elements"].copy(), sol["u"][lev["vmap"]]


def mass_norm2(nodes, elems, f):
    """sum_e f_e^T M_e f_e for a vector field f (Nn, 2) on straight P2 triangles."""
    v = nodes[elems[:, :3]]
    area = 0.5 * np.abs((v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1])
                        - (v[:, 2, 0] - v[:, 0, 0]) * (v[:, 1, 1] - v[:, 0, 1]))
    fe = f[elems]                                     # (ne, 6, 2)
    return float(np.einsum("e,eic,ij,ejc->", area, fe, _M6, fe))


def rel_l2(nodes, elems, f, ref):
    return float(np.sqrt(mass_norm2(nodes, elems, f - ref) / mass_norm2(nodes, elems, ref)))


def on_nodes(sol, xy):
    """A FEM solution evaluated at the points xy (P2 interpolation)."""
    from omar_pfem.verification_agent import kinn as K
    return K._probe_vec(sol["level"]["bv"], sol["u"], xy)


def pilot(log=print):
    """Adequacy of the reference level on 10 samples (the 4 corners of (r, tx), 6 LHS samples)."""
    mid = [np.mean(BOX["nu"]), np.mean(BOX["ty"])]
    pts = [[r, mid[0], tx, mid[1]] for r in BOX["r"] for tx in BOX["tx"]] + list(sample(6, 7))
    rows = []
    for p in pts:
        s = {n: solve(p, n) for n in (8, 16, 32)}
        x32, e32, u32 = nodal(s[32])
        d = {n: rel_l2(x32, e32, on_nodes(s[n], x32), u32) for n in (8, 16)}
        rows.append({"params": dict(zip(NAMES, map(float, p))), "rel_L2_vs_32": d,
                     "qoi_rel_16_vs_32": {k: abs(s[16]["qois"][k] - s[32]["qois"][k]) / abs(s[32]["qois"][k])
                                          for k in ("u_right", "v_hole_top", "strain_energy")
                                          if k in s[32]["qois"] and s[32]["qois"][k]},
                     "seconds": {n: s[n]["seconds"] for n in s},
                     "load_steps": {n: s[n]["load_steps"] for n in s}})
        log(f"pilot {rows[-1]['params']}: L2 8/32 {d[8]:.2e}, 16/32 {d[16]:.2e}, "
            f"{s[16]['seconds']:.2f} s at 16")
    worst = max(r["rel_L2_vs_32"][16] for r in rows)
    res = {"rows": rows, "worst_16_vs_32": worst, "criterion": 1e-4,
           "reference_level": REF_LEVEL if worst <= 1e-4 else 32}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "pilot.json"), "w"), indent=1)
    log(f"worst L2 difference of levels 16 and 32: {worst:.2e}; reference level {res['reference_level']}")
    return res


def generate(log=print):
    pil = json.load(open(os.path.join(OUT, "pilot.json")))
    n_ref = pil["reference_level"]
    for split, n, seed in (("test", N_TEST, 1), ("train", N_TRAIN, 0)):
        P = sample(n, seed)
        f = os.path.join(OUT, f"{split}.npz")
        if os.path.exists(f):
            log(f"{split}: exists")
            continue
        data = {"params": P, "nodes": [], "elements": [], "u": [], "seconds": [], "load_steps": [],
                "u_right": [], "v_hole_top": [], "strain_energy": []}
        for i, p in enumerate(P):
            s = solve(p, n_ref)
            x, e, u = nodal(s)
            data["nodes"].append(x.astype(np.float64))
            data["elements"].append(e.astype(np.int32))
            data["u"].append(u)
            data["seconds"].append(s["seconds"])
            data["load_steps"].append(s["load_steps"])
            for k in ("u_right", "v_hole_top", "strain_energy"):
                data[k].append(s["qois"].get(k, np.nan))
            if i % 20 == 0:
                log(f"{split} {i}/{n}: {s['seconds']:.2f} s, {len(x)} nodes, steps {s['load_steps']}")
        np.savez_compressed(
            f, params=P, seconds=np.array(data["seconds"]), load_steps=np.array(data["load_steps"]),
            u_right=np.array(data["u_right"]), v_hole_top=np.array(data["v_hole_top"]),
            strain_energy=np.array(data["strain_energy"]), level=n_ref,
            **{f"nodes_{i}": a for i, a in enumerate(data["nodes"])},
            **{f"elements_{i}": a for i, a in enumerate(data["elements"])},
            **{f"u_{i}": a for i, a in enumerate(data["u"])})
        log(f"wrote {f}")


def load(split):
    z = np.load(os.path.join(OUT, f"{split}.npz"))
    n = len(z["params"])
    return {"params": z["params"], "seconds": z["seconds"], "u_right": z["u_right"],
            "v_hole_top": z["v_hole_top"], "level": int(z["level"]),
            "nodes": [z[f"nodes_{i}"] for i in range(n)],
            "elements": [z[f"elements_{i}"] for i in range(n)],
            "u": [z[f"u_{i}"] for i in range(n)]}


def fem_coarse(log=print):
    """FEM on the test samples at the coarse levels (CPU): error in the reference norm, time."""
    T = load("test")
    rows = []
    for i, p in enumerate(T["params"]):
        x, e, u = T["nodes"][i], T["elements"][i], T["u"][i]
        for n in COARSE:
            s = solve(p, n)
            rows.append({"i": i, "n": n, "n_dof": int(s["level"]["n_dof"]), "seconds": s["seconds"],
                         "rel_L2": rel_l2(x, e, on_nodes(s, x), u),
                         "u_right": abs(s["qois"]["u_right"] - T["u_right"][i]) / abs(T["u_right"][i]),
                         "v_hole_top": abs(s["qois"]["v_hole_top"] - T["v_hole_top"][i]) / abs(T["v_hole_top"][i])})
        if i % 10 == 0:
            log(f"fem test {i}: " + ", ".join(f"n={r['n']} {r['rel_L2']:.1e} {r['seconds']:.2f}s"
                                              for r in rows[-len(COARSE):]))
    json.dump({"device": "cpu", "solver": "scikit-fem + PARDISO", "rows": rows},
              open(os.path.join(OUT, "fem_coarse_cpu.json"), "w"), indent=1)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    {"pilot": pilot, "generate": generate, "fem": fem_coarse}[sys.argv[1]]()
