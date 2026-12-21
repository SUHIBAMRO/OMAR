"""h-, p- and hp-refinement at the re-entrant corner of the exact L-shape benchmark (21 Dec 2026).

Professor Rabczuk, 27 Nov: "A particularly interesting test would be a re-entrant-corner problem comparing uniform
and graded h-refinement and, if feasible, p- or hp-refinement". Uniform and graded h-refinement were done (lshape,
lshape_exact); p and hp were not. This module adds them on the same problem with the EXACT singular solution
(lshape_exact: Williams corner field, lam_1 = 0.5445, lam_2 = 0.9085, exact displacement on the outer edges,
traction-free corner edges; plane strain, E = 1000, nu = 0.3, linear elasticity, triangles P1-P4).

Strategies (error in the energy norm against the exact field, relative to sqrt(2 U_exact), against the number of
unknowns N):
  h-uniform      P1-P4 on uniform meshes, n = 2 ... 64 per unit square;
  h-graded       P1-P4 on meshes graded toward the corner with g = p / lam_1 (the a-priori optimal grading);
  p-uniform      fixed uniform mesh (n = 2), p = 1 ... 4;
  hp-geometric   geometric mesh with ratio sigma = 0.15 and L = p + 1 layers toward the corner, p = 1 ... 4.
The theoretical predictions are registered in pq_refine_preregistration.json before the run.

    python -m omar_pfem.verification_agent.pq_refine          # -> pq_refine_result.json
"""
import json
import math
import os
import time

import numpy as np
import skfem as fem
from skfem.helpers import ddot, sym_grad, trace

from omar_pfem.verification_agent import lshape_exact as X

HERE = os.path.dirname(os.path.abspath(__file__))
E, NU, MU, LAM = X.E, X.NU, X.MU, X.LAM
ELEMS = {1: fem.ElementTriP1, 2: fem.ElementTriP2, 3: fem.ElementTriP3, 4: fem.ElementTriP4}
U_EXACT = json.load(open(os.path.join(HERE, "lshape_exact_values.json")))["strain_energy"]
LAM1 = 0.5445


def coords_graded(n, g):
    s = np.linspace(0.0, 1.0, n + 1)
    return np.concatenate([1.0 - (1.0 - s) ** g, (1.0 + s ** g)[1:]])


def coords_geometric(L, sigma=0.15):
    t = np.array([0.0] + [1.0 - sigma ** k for k in range(1, L)] + [1.0])
    return np.concatenate([t, (2.0 - t[::-1])[1:]])


def mesh_from(x):
    """Triangulated L-shape on the tensor coordinates x (both directions), the square [1,2]^2 removed."""
    N = len(x)
    n = (N - 1) // 2
    Xg, Yg = np.meshgrid(x, x, indexing="ij")
    idx = lambda i, j: i * N + j                                    # noqa: E731
    t = []
    for i in range(2 * n):
        for j in range(2 * n):
            if i >= n and j >= n:
                continue
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            # diagonal through the node nearest the corner (1, 1), so no element straddles it badly
            t += [[a, b, c], [a, c, d]] if (i < n) == (j < n) else [[a, b, d], [b, c, d]]
    t = np.array(t).T
    used = np.unique(t)
    remap = -np.ones(N * N, int)
    remap[used] = np.arange(len(used))
    return fem.MeshTri(np.array([Xg.ravel()[used], Yg.ravel()[used]]), remap[t])


@fem.BilinearForm
def stiffness(u, v, w):
    eu, ev = sym_grad(u), sym_grad(v)
    return 2 * MU * ddot(eu, ev) + LAM * trace(eu) * trace(ev)


def solve(msh, p):
    import pypardiso
    t0 = time.time()
    el = fem.ElementVector(ELEMS[p]())
    b = fem.Basis(msh, el, intorder=min(2 * p + 8, 19))
    K = fem.asm(stiffness, b)
    outer = msh.facets_satisfying(lambda x: np.isclose(x[0], 0) | np.isclose(x[0], 2) | np.isclose(x[1], 0)
                                  | np.isclose(x[1], 2), boundaries_only=True)
    D = b.get_dofs(outer)
    u = np.zeros(b.N)
    # exact Dirichlet data by projection onto the boundary trace space (exact for p-degree data, optimal otherwise)
    fb = fem.FacetBasis(msh, el, facets=outer, intorder=min(2 * p + 8, 19))
    ue = fb.project(lambda x: np.array(X.displacement(x[0], x[1])))
    Dall = D.all()
    u[Dall] = ue[Dall]
    u = fem.solve(*fem.condense(K, np.zeros(b.N), x=u, D=Dall), solver=lambda A, r: pypardiso.spsolve(A.tocsr(), r))
    Uf = b.interpolate(u)
    xq = b.global_coordinates().value
    sxx, syy, sxy, _ = X.stress(xq[0], xq[1])
    g = Uf.grad
    exx, eyy, exy = g[0, 0], g[1, 1], 0.5 * (g[0, 1] + g[1, 0])
    tr = exx + eyy
    hxx, hyy, hxy = 2 * MU * exx + LAM * tr, 2 * MU * eyy + LAM * tr, 2 * MU * exy
    # energy norm of the error: (s_h - s) : C^-1 : (s_h - s), plane strain compliance
    dxx, dyy, dxy = hxx - sxx, hyy - syy, hxy - sxy
    cxx = ((1 - NU ** 2) * dxx - NU * (1 + NU) * dyy) / E
    cyy = ((1 - NU ** 2) * dyy - NU * (1 + NU) * dxx) / E
    cxy = (1 + NU) * dxy / E
    err2 = float(((dxx * cxx + dyy * cyy + 2 * dxy * cxy) * b.dx).sum())
    Uh = 0.5 * float(u @ (K @ u))
    return {"p": p, "n_dof": int(b.N - Dall.size), "n_elem": int(msh.t.shape[1]),
            "energy_error_rel": math.sqrt(max(err2, 0.0) / (2 * U_EXACT)),
            "strain_energy_rel_error": abs(Uh - U_EXACT) / U_EXACT, "seconds": time.time() - t0}


def slope(rows, last=3):
    r = rows[-last:]
    N = np.log([x["n_dof"] for x in r])
    e = np.log([x["energy_error_rel"] for x in r])
    return float(np.polyfit(N, e, 1)[0])


def run(log=print):
    out = {"lam_1": LAM1, "strategies": {}}
    S = out["strategies"]
    for p in (1, 2, 3, 4):
        ns = [n for n in (2, 4, 8, 16, 32, 64) if (2 * n * p) ** 2 * 3 < 2.5e6]
        S[f"h-uniform P{p}"] = [solve(mesh_from(coords_graded(n, 1.0)), p) | {"n": n} for n in ns]
        g = p / LAM1
        S[f"h-graded P{p} (g={g:.2f})"] = [solve(mesh_from(coords_graded(n, g)), p) | {"n": n, "g": g} for n in ns]
        log(f"P{p} done: uniform slope {slope(S[f'h-uniform P{p}']):.3f}, graded slope "
            f"{slope(S[f'h-graded P{p} (g={g:.2f})']):.3f}")
    S["p-uniform (n=2)"] = [solve(mesh_from(coords_graded(2, 1.0)), p) | {"n": 2} for p in (1, 2, 3, 4)]
    S["hp-geometric (sigma=0.15, L=p+1)"] = [solve(mesh_from(coords_geometric(p + 1)), p) | {"L": p + 1}
                                            for p in (1, 2, 3, 4)]
    out["slopes"] = {k: slope(v) for k, v in S.items() if not k.startswith(("p-", "hp-"))}
    out["slopes"]["p-uniform (n=2)"] = slope(S["p-uniform (n=2)"], last=3)
    hp = S["hp-geometric (sigma=0.15, L=p+1)"]
    # exponential convergence: log e linear in N^(1/3)
    x3 = np.array([r["n_dof"] for r in hp]) ** (1 / 3)
    out["hp_exponential_fit"] = {"b": float(-np.polyfit(x3, np.log([r["energy_error_rel"] for r in hp]), 1)[0]),
                                 "log_e_vs_N13_corr": float(np.corrcoef(x3, np.log([r["energy_error_rel"] for r in hp]))[0, 1])}
    json.dump(out, open(os.path.join(HERE, "pq_refine_result.json"), "w"), indent=1, default=float)
    return out


def score():
    pre = json.load(open(os.path.join(HERE, "pq_refine_preregistration.json")))
    R = json.load(open(os.path.join(HERE, "pq_refine_result.json")))
    S, sl = R["strategies"], R["slopes"]
    res = {}
    uni = [sl[f"h-uniform P{p}"] for p in (1, 2, 3, 4)]
    res["Q1"] = all(abs(s + LAM1 / 2) <= 0.1 for s in uni)
    gr = {p: next(v for k, v in sl.items() if k.startswith(f"h-graded P{p}")) for p in (1, 2, 3, 4)}
    res["Q2"] = all(abs(gr[p] + p / 2) <= 0.15 * p / 2 + 0.05 for p in (1, 2, 3, 4))
    res["Q3"] = abs(sl["p-uniform (n=2)"] + LAM1) <= 0.15
    hp = S["hp-geometric (sigma=0.15, L=p+1)"][-1]
    best_other = min(r["energy_error_rel"] for k, v in S.items() if not k.startswith("hp-") for r in v
                     if r["n_dof"] <= hp["n_dof"])
    res["Q4"] = hp["energy_error_rel"] < best_other
    out = {"frozen": pre["frozen"], "slopes": sl, "hp": R["hp_exponential_fit"],
           "hypotheses": {k: {"statement": pre["hypotheses_and_predictions"][k]["statement"],
                              "predicted": pre["hypotheses_and_predictions"][k]["prediction"],
                              "verdict": "TRUE" if v else "FALSE"} for k, v in res.items()}}
    json.dump(out, open(os.path.join(HERE, "pq_refine_score.json"), "w"), indent=1, default=float)
    for k, v in out["hypotheses"].items():
        print(k, v["verdict"], "(predicted", "TRUE)" if v["predicted"] else "FALSE)", v["statement"][:90])
    return out


if __name__ == "__main__":
    import sys
    import warnings
    warnings.filterwarnings("ignore")
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        score()
    else:
        o = run()
        print(json.dumps(o["slopes"], indent=1), o["hp_exponential_fit"])
        score()
